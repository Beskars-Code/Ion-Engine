//! Pre-allocated device activation workspace sized for up to `max_tokens` per forward pass.

use ion_hal::{DiscreteVramArena, MemoryBackend, Region};
use ion_model::{FfnSpec, MixerSpec, ModelConfig};

use crate::error::Result;
use crate::plan::KvPrecision;

const ALIGN: usize = 256;
pub const QSA_DECODE_SPLITS: usize = 16;
pub const QSA_INDEX_CHUNK: usize = 32;
pub const QSA_STAGE_ROWS: usize = 16;
pub const LM_ARGMAX_BLOCKS: usize = 128;

/// Reusable VRAM staging buffer for coalescing selected sparse KV blocks from
/// `DEVICEMAP` pinned host RAM before FlashDecoding / sparse attention.
pub struct QsaKvStage {
    arena: DiscreteVramArena,
    pub k: Region,
    pub v: Region,
    pub k_scales: Option<Region>,
    pub v_scales: Option<Region>,
    pub hash_key: Region,
    pub hash_val: Region,
    pub unique_blocks: Region,
    pub sel_blocks: Region,
    pub stage_count: Region,
    pub hash_mask: u32,
    pub max_unique_blocks: u32,
}

impl QsaKvStage {
    pub fn new(config: &ModelConfig, kv_precision: KvPrecision) -> Result<Option<Self>> {
        let mut max_kv_heads = 0usize;
        let mut max_head_dim = 0usize;
        let mut max_topk = 0usize;
        let mut max_block_tokens = 1usize;
        for layer in &config.layers {
            if let MixerSpec::SparseAttention {
                kv_heads,
                head_dim,
                indexer,
                ..
            } = &layer.mixer
            {
                max_kv_heads = max_kv_heads.max(*kv_heads as usize);
                max_head_dim = max_head_dim.max(*head_dim as usize);
                max_topk = max_topk.max(indexer.max_blocks as usize + 1);
                max_block_tokens = max_block_tokens.max(indexer.block_tokens as usize);
            }
        }
        if max_kv_heads == 0 || max_head_dim == 0 || max_topk == 0 {
            return Ok(None);
        }
        let max_unique_blocks = QSA_STAGE_ROWS * max_topk;
        let hash_cap = (max_unique_blocks * 2).next_power_of_two().max(1024);
        let max_tokens = max_unique_blocks * max_block_tokens;
        let (kv_row, sc_row) =
            kv_row_and_scale_bytes(max_kv_heads as u32, max_head_dim as u32, kv_precision);
        let kv_bytes = max_tokens * kv_row as usize;
        let sc_bytes = max_tokens * sc_row as usize;
        let hash_bytes = hash_cap * 4;
        let blk_bytes = max_unique_blocks * 4;
        let block_map_bytes = ion_kernels::ops::QsaStageKvArgs::block_map_bytes(max_unique_blocks);
        let cap = 2 * kv_bytes.max(ALIGN).div_ceil(ALIGN) * ALIGN
            + if sc_bytes > 0 {
                2 * sc_bytes.max(ALIGN).div_ceil(ALIGN) * ALIGN
            } else {
                0
            }
            + 2 * hash_bytes.max(ALIGN).div_ceil(ALIGN) * ALIGN
            + (blk_bytes.max(ALIGN).div_ceil(ALIGN) + block_map_bytes.div_ceil(ALIGN)) * ALIGN
            + 8 * ALIGN;
        let mut arena = DiscreteVramArena::new(cap)?;
        let mut take =
            |bytes: usize| -> Result<Region> { Ok(arena.reserve(bytes.max(ALIGN), ALIGN)?) };
        let k = take(kv_bytes)?;
        let v = take(kv_bytes)?;
        let k_scales = if sc_bytes > 0 {
            Some(take(sc_bytes)?)
        } else {
            None
        };
        let v_scales = if sc_bytes > 0 {
            Some(take(sc_bytes)?)
        } else {
            None
        };
        let hash_key = take(hash_bytes)?;
        let hash_val = take(hash_bytes)?;
        let unique_blocks = take(block_map_bytes)?;
        let sel_blocks = take(blk_bytes)?;
        let stage_count = take(4)?;
        Ok(Some(Self {
            arena,
            k,
            v,
            k_scales,
            v_scales,
            hash_key,
            hash_val,
            unique_blocks,
            sel_blocks,
            stage_count,
            hash_mask: (hash_cap - 1) as u32,
            max_unique_blocks: max_unique_blocks as u32,
        }))
    }

    pub fn used_bytes(&self) -> usize {
        self.arena.used_bytes()
    }
}

pub fn kv_row_and_scale_bytes(
    kv_heads: u32,
    head_dim: u32,
    kv_precision: KvPrecision,
) -> (u32, u32) {
    match kv_precision {
        KvPrecision::Bf16 => (kv_heads * head_dim * 2, 0),
        KvPrecision::Fp8 => (kv_heads * head_dim, kv_heads * 4),
        KvPrecision::Nvfp4 => (
            kv_heads * head_dim.div_ceil(2),
            kv_heads * head_dim.div_ceil(16),
        ),
    }
}

struct ScratchDims {
    h: usize,
    b: usize,
    r: usize,
    vocab: usize,
    max_qkv: usize,
    max_v: usize,
    max_v_heads: usize,
    max_q_heads: usize,
    max_qsa_head_dim: usize,
    max_q: usize,
    max_kv: usize,
    max_idx_q: usize,
    max_idx_k: usize,
    max_num_blocks: usize,
    max_topk_blocks: usize,
    max_experts: usize,
    max_topk_experts: usize,
    max_expert_inter: usize,
    max_shared_inter: usize,
    ple_dim: usize,
}

impl ScratchDims {
    fn from_config(config: &ModelConfig, max_context: usize) -> Self {
        let mut d = Self {
            h: config.hidden_size as usize,
            b: config.hyper_branches as usize,
            r: config.hyper_rank as usize,
            vocab: config.vocab_size as usize,
            max_qkv: 0,
            max_v: 0,
            max_v_heads: 0,
            max_q_heads: 1,
            max_qsa_head_dim: 1,
            max_q: 0,
            max_kv: 0,
            max_idx_q: 0,
            max_idx_k: 0,
            max_num_blocks: 1,
            max_topk_blocks: 1,
            max_experts: 0,
            max_topk_experts: 1,
            max_expert_inter: 0,
            max_shared_inter: 0,
            ple_dim: config.ple.as_ref().map_or(0, |p| p.row_dim as usize),
        };
        for layer in &config.layers {
            match &layer.mixer {
                MixerSpec::GatedDeltaNet {
                    qk_heads,
                    v_heads,
                    head_dim,
                    ..
                } => {
                    let qkv = (2 * qk_heads + v_heads) as usize * *head_dim as usize;
                    d.max_qkv = d.max_qkv.max(qkv);
                    d.max_v = d.max_v.max(*v_heads as usize * *head_dim as usize);
                    d.max_v_heads = d.max_v_heads.max(*v_heads as usize);
                }
                MixerSpec::SparseAttention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    indexer,
                    ..
                } => {
                    d.max_q_heads = d.max_q_heads.max(*q_heads as usize);
                    d.max_qsa_head_dim = d.max_qsa_head_dim.max(*head_dim as usize);
                    d.max_q = d.max_q.max(*q_heads as usize * *head_dim as usize);
                    d.max_kv = d.max_kv.max(*kv_heads as usize * *head_dim as usize);
                    d.max_idx_q = d
                        .max_idx_q
                        .max(indexer.heads as usize * indexer.head_dim as usize);
                    d.max_idx_k = d.max_idx_k.max(indexer.head_dim as usize);
                    d.max_num_blocks = d
                        .max_num_blocks
                        .max(max_context.div_ceil(indexer.block_tokens.max(1) as usize));
                    d.max_topk_blocks = d.max_topk_blocks.max(indexer.max_blocks as usize);
                }
            }
            match layer.ffn {
                FfnSpec::Moe {
                    routed_experts,
                    active_experts,
                    expert_intermediate,
                    shared_intermediate,
                } => {
                    d.max_experts = d.max_experts.max(routed_experts as usize);
                    d.max_topk_experts = d.max_topk_experts.max(active_experts as usize);
                    d.max_expert_inter = d.max_expert_inter.max(expert_intermediate as usize);
                    d.max_shared_inter = d.max_shared_inter.max(shared_intermediate as usize);
                }
            }
        }
        d
    }
}

pub struct ForwardScratch {
    arena: DiscreteVramArena,
    pub max_tokens: usize,
    pub max_num_blocks: usize,

    pub token_ids: Region,
    pub decode_pos: Region,
    pub embed: Region,
    pub residual_stream: Region,
    pub x_mixed: Region,
    pub x_norm: Region,
    pub hc_hid: Region,
    pub hc_logits: Region,
    pub hc_normed: Region,
    pub hc_mix_up: Region,

    // Gated DeltaNet
    pub qkv: Region,
    pub qkv_conv: Region,
    pub z_raw: Region,
    pub ab_raw: Region,
    pub gdn_out: Region,

    // QSA
    pub q: Region,
    pub q_gate_raw: Region,
    pub q_gate: Region,
    pub k: Region,
    pub v: Region,
    pub idx_q: Region,
    pub idx_k: Region,
    pub block_scores: Region,
    pub sel_blocks: Region,
    pub sel_counts: Region,
    pub qsa_split_m: Region,
    pub qsa_split_l: Region,
    pub qsa_split_o: Region,
    pub attn_out: Region,

    // PLE + mixer output
    pub ple_gathered: Region,
    pub ple_delta: Region,
    pub ple_val: Region,
    pub ple_conv_in: Region,
    pub ple_conv_out: Region,
    pub mixer_out: Region,

    // MoE
    pub router_logits: Region,
    pub topk_ids: Region,
    pub topk_weights: Region,
    pub exp_act: Region,
    pub shared_gu: Region,
    pub shared_act: Region,
    pub shared_out: Region,
    pub shared_gate: Region,
    pub ffn_out: Region,
    pub moe_accum: Region,
    pub moe_sorted_routes: Region,
    pub moe_tile_experts: Region,
    pub moe_tile_starts: Region,
    pub moe_tile_lens: Region,
    pub moe_tile_count: Region,

    // Head + sampling
    pub final_norm: Region,
    pub logits: Region,
    pub lm_argmax_val: Region,
    pub lm_argmax_idx: Region,
    pub sample_probs: Region,
    pub sampled_token: Region,
    pub sample_seed: Region,

    // M5 speculative MTP + unified GPU PLE gather
    pub mtp_combined: Region,
    pub mtp_hidden: Region,
    pub mtp_normed: Region,
    pub mtp_stream: Region,
    pub mtp_stream_norm: Region,
    pub ple_triples: Region,
    pub tree_parents: Region,
    pub tree_meta: Region,

    // Reusable host staging buffer for PLE gathering
    pub host_ple_bf16: Vec<u8>,
    // Optional VRAM staging buffer when QSA K/V pages live in pinned host RAM
    pub qsa_kv_stage: Option<QsaKvStage>,
}

impl ForwardScratch {
    pub fn new(
        config: &ModelConfig,
        max_tokens: usize,
        max_context: usize,
        logits_rows: usize,
        stage_kv_precision: Option<KvPrecision>,
    ) -> Result<Self> {
        let t = max_tokens.max(1);
        let d = ScratchDims::from_config(config, max_context);

        let w3_workspace = config
            .w3_routed_residual_verify()
            .map_or(0, |res| ion_kernels::ops::w3_workspace_bytes(t, res));
        let sizes = [
            t * 4,                                                                  // 0: token_ids
            4,                                                                      // 1: decode_pos
            t * d.h * 2,                                                            // 2: embed
            t * d.b * d.h * 2,                                 // 3: residual_stream
            t * d.h * 2,                                       // 4: x_mixed
            t * d.h * 2,                                       // 5: x_norm
            t * d.r * 2,                                       // 6: hc_hid
            t * d.b * 2,                                       // 7: hc_logits
            t * d.max_qkv * 2,                                 // 8: qkv
            t * d.max_qkv * 2,                                 // 9: qkv_conv
            t * d.max_v * 2,                                   // 10: z_raw
            t * 2 * d.max_v_heads * 2,                         // 11: ab_raw
            t * d.max_v * 2,                                   // 12: gdn_out
            t * d.max_q * 2,                                   // 13: q
            t * d.max_kv * 2,                                  // 14: k
            t * d.max_kv * 2,                                  // 15: v
            t * d.max_idx_q * 2,                               // 16: idx_q
            t * d.max_idx_k * 2,                               // 17: idx_k
            t.min(QSA_INDEX_CHUNK) * d.max_num_blocks * 4, // 18: block_scores (sub-chunked in prefill)
            t * (d.max_topk_blocks + 1) * 4, // 19: sel_blocks (+1 for official tail group)
            t * 4,                           // 20: sel_counts
            t.min(16) * d.max_q_heads * QSA_DECODE_SPLITS * 4, // 21: qsa_split_m
            t.min(16) * d.max_q_heads * QSA_DECODE_SPLITS * 4, // 22: qsa_split_l
            t.min(16) * d.max_q_heads * QSA_DECODE_SPLITS * d.max_qsa_head_dim * 4, // 23: qsa_split_o
            t * d.max_q * 2,                                                        // 24: attn_out
            t * d.ple_dim * 2,                               // 25: ple_gathered
            t * d.h * 2,                                     // 26: ple_delta
            t * d.h * 2,                                     // 27: mixer_out
            t * d.max_experts * 2,                           // 28: router_logits
            t * d.max_topk_experts * 4,                      // 29: topk_ids
            t * d.max_topk_experts * 4,                      // 30: topk_weights
            t * d.max_topk_experts * d.max_expert_inter * 2, // 31: exp_act
            t * 2 * d.max_shared_inter * 2,                  // 32: shared_gu
            t * d.max_shared_inter * 2,                      // 33: shared_act
            t * d.h * 2,                                     // 34: shared_out
            t * 2,                                           // 35: shared_gate
            t * d.h * 2,                                     // 36: ffn_out
            t * d.h * 2,                                     // 37: final_norm
            (logits_rows.max(1) * d.vocab * 2).max(w3_workspace), // 38: logits
            16 * LM_ARGMAX_BLOCKS * 4,                       // 39: lm_argmax_val
            16 * LM_ARGMAX_BLOCKS * 4,                       // 40: lm_argmax_idx
            d.vocab * 4,                                     // 41: sample_probs
            64 * 4,                                          // 42: sampled_token (up to 64 tokens)
            2 * d.h * 2,                                     // 43: mtp_combined
            d.h * 2,                                         // 44: mtp_hidden
            d.h * 2,                                         // 45: mtp_normed
            t * 3 * 4,                                       // 46: ple_triples
            64 * 4,                                          // 47: tree_parents
            t * d.b * d.h * 2,                               // 48: hc_normed
            t * d.b * d.h * 2,                               // 49: hc_mix_up
            t * 2 * d.max_q * 2,                             // 50: q_gate_raw
            t * d.max_q * 2,                                 // 51: q_gate
            t * d.h * 2,                                     // 52: ple_val
            t * d.b * d.h * 2,                               // 53: ple_conv_in
            t * d.b * d.h * 2,                               // 54: ple_conv_out
            d.b * d.h * 2,                                   // 55: mtp_stream
            d.b * d.h * 2,                                   // 56: mtp_stream_norm
            t * d.h * 4,                // 57: moe_accum (FP32 for tiled MoE prefill)
            t * d.max_topk_experts * 4, // 58: moe_sorted_routes
            t * d.max_topk_experts * 4, // 59: moe_tile_experts
            t * d.max_topk_experts * 4, // 60: moe_tile_starts
            t * d.max_topk_experts * 4, // 61: moe_tile_lens
            4,                          // 62: moe_tile_count
            size_of::<ion_kernels::ops::TreeVerifyMeta>(), // 63: tree_meta
            8,                          // 64: sample_seed
        ];
        let capacity: usize = sizes
            .iter()
            .map(|&s| s.max(ALIGN).div_ceil(ALIGN) * ALIGN)
            .sum::<usize>()
            + 16 * ALIGN;
        let mut arena = DiscreteVramArena::new(capacity)?;
        let mut take =
            |bytes: usize| -> Result<Region> { Ok(arena.reserve(bytes.max(ALIGN), ALIGN)?) };

        Ok(Self {
            max_tokens: t,
            max_num_blocks: d.max_num_blocks,
            token_ids: take(sizes[0])?,
            decode_pos: take(sizes[1])?,
            embed: take(sizes[2])?,
            residual_stream: take(sizes[3])?,
            x_mixed: take(sizes[4])?,
            x_norm: take(sizes[5])?,
            hc_hid: take(sizes[6])?,
            hc_logits: take(sizes[7])?,
            hc_normed: take(sizes[48])?,
            hc_mix_up: take(sizes[49])?,
            qkv: take(sizes[8])?,
            qkv_conv: take(sizes[9])?,
            z_raw: take(sizes[10])?,
            ab_raw: take(sizes[11])?,
            gdn_out: take(sizes[12])?,
            q: take(sizes[13])?,
            q_gate_raw: take(sizes[50])?,
            q_gate: take(sizes[51])?,
            k: take(sizes[14])?,
            v: take(sizes[15])?,
            idx_q: take(sizes[16])?,
            idx_k: take(sizes[17])?,
            block_scores: take(sizes[18])?,
            sel_blocks: take(sizes[19])?,
            sel_counts: take(sizes[20])?,
            qsa_split_m: take(sizes[21])?,
            qsa_split_l: take(sizes[22])?,
            qsa_split_o: take(sizes[23])?,
            attn_out: take(sizes[24])?,
            ple_gathered: take(sizes[25])?,
            ple_delta: take(sizes[26])?,
            ple_val: take(sizes[52])?,
            ple_conv_in: take(sizes[53])?,
            ple_conv_out: take(sizes[54])?,
            mixer_out: take(sizes[27])?,
            router_logits: take(sizes[28])?,
            topk_ids: take(sizes[29])?,
            topk_weights: take(sizes[30])?,
            exp_act: take(sizes[31])?,
            shared_gu: take(sizes[32])?,
            shared_act: take(sizes[33])?,
            shared_out: take(sizes[34])?,
            shared_gate: take(sizes[35])?,
            ffn_out: take(sizes[36])?,
            moe_accum: take(sizes[57])?,
            moe_sorted_routes: take(sizes[58])?,
            moe_tile_experts: take(sizes[59])?,
            moe_tile_starts: take(sizes[60])?,
            moe_tile_lens: take(sizes[61])?,
            moe_tile_count: take(sizes[62])?,
            final_norm: take(sizes[37])?,
            logits: take(sizes[38])?,
            lm_argmax_val: take(sizes[39])?,
            lm_argmax_idx: take(sizes[40])?,
            sample_probs: take(sizes[41])?,
            sampled_token: take(sizes[42])?,
            sample_seed: take(sizes[64])?,
            mtp_combined: take(sizes[43])?,
            mtp_hidden: take(sizes[44])?,
            mtp_normed: take(sizes[45])?,
            mtp_stream: take(sizes[55])?,
            mtp_stream_norm: take(sizes[56])?,
            ple_triples: take(sizes[46])?,
            tree_parents: take(sizes[47])?,
            tree_meta: take(sizes[63])?,
            arena,
            host_ple_bf16: Vec::with_capacity(t * d.ple_dim * 2),
            qsa_kv_stage: match stage_kv_precision {
                Some(prec) => QsaKvStage::new(config, prec)?,
                None => None,
            },
        })
    }

    pub fn used_bytes(&self) -> usize {
        self.arena.used_bytes() + self.qsa_kv_stage.as_ref().map_or(0, QsaKvStage::used_bytes)
    }
}
