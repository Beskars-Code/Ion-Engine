use ion_hal::Region;
use ion_kernels::ops::{
    GdnConvArgs, GdnDecodeArgs, GdnRecurrenceArgs, GdnRollbackArgs, HeadNormRopeArgs, KvAppendArgs,
    KvAppendQuantArgs, QsaCompressIdxArgs, QsaFlashDecodeArgs, QsaIndexArgs,
    QsaIndexCompressedArgs, QsaIndexOfficialArgs, QsaStageKvArgs,
};
use ion_model::{FfnSpec, MixerSpec};

use super::super::scratch::{QSA_DECODE_SPLITS, kv_row_and_scale_bytes};
use super::super::weights::{LayerPleWeights, MixerWeights};
use super::Qwen4Runtime;
use super::hyperconn::{run_hyperconn_in, run_hyperconn_out};
use super::moe::run_moe_ffn;
use super::ple::run_official_ple_batch;
use super::qsa::run_qsa_mixer;

use crate::error::Result;
use crate::plan::KvPrecision;

impl Qwen4Runtime {
    pub(super) fn run_batched_decode_layer(
        &self,
        layer_idx: usize,
        slot_indices: &[usize],
        start_positions: &[usize],
        record_spec_snapshots: bool,
    ) -> Result<()> {
        let batch = slot_indices.len();
        let h = self.config.hidden_size;

        if let Some(LayerPleWeights::Official {
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            conv_kernel,
            dilation,
        }) = &self.weights.layers[layer_idx].ple
        {
            run_official_ple_batch(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.slots,
                slot_indices,
                if record_spec_snapshots {
                    self.spec_ring.as_ref()
                } else {
                    None
                },
                key_proj,
                value_proj,
                *norm_key,
                *norm_query,
                *norm_conv,
                *conv_w,
                *conv_kernel,
                *dilation,
                &self.scratch,
                &self.config,
            )?;
        }

        run_hyperconn_in(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].mixer_hc,
            &self.scratch,
            &self.config,
            batch,
        )?;
        self.capture_dflash(layer_idx, batch)?;

        match (
            &self.config.layers[layer_idx].mixer,
            &self.weights.layers[layer_idx].mixer,
        ) {
            (
                MixerSpec::GatedDeltaNet {
                    qk_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    sigmoid_gate,
                },
                MixerWeights::GatedDeltaNet(w),
            ) => {
                let qkv_dim = (2 * qk_heads + v_heads) * head_dim;
                let v_dim = v_heads * head_dim;
                let ring = self
                    .spec_ring
                    .as_ref()
                    .filter(|_| record_spec_snapshots && batch <= 8);
                let replay = ring
                    .and_then(|r| r.replay.get(layer_idx))
                    .and_then(Option::as_ref);
                // Retain the raw convolution input at its producer, avoiding a device copy.
                let raw_qkv =
                    replay.map_or(self.scratch.qkv.device_ptr(), |r| r.raw_qkv.device_ptr());
                // Batched linear projections share one weight read across all `batch` sequences!
                unsafe {
                    self.linear.forward_pair(
                        &self.stream,
                        &w.in_proj_qkv,
                        raw_qkv,
                        &w.in_proj_z,
                        self.scratch.z_raw.device_ptr(),
                        self.scratch.x_norm.device_ptr(),
                        batch,
                    )?;
                    self.linear.forward(
                        &self.stream,
                        &w.in_proj_ab,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.ab_raw.device_ptr(),
                        batch,
                    )?;
                }
                if let Some(ring) = ring {
                    let state = self.slots[slot_indices[0]].layers[layer_idx]
                        .as_ref()
                        .expect("GDN layer state");
                    let conv = GdnConvArgs {
                        qkv_in: raw_qkv,
                        conv_w: w.conv_w,
                        conv_tail: state.conv_tail.device_ptr(),
                        qkv_out: self.scratch.qkv_conv.device_ptr(),
                        tokens: batch as u32,
                        qkv_dim,
                        conv_k: *conv_kernel,
                    };
                    let recurrence = GdnRecurrenceArgs {
                        qkv_conv: self.scratch.qkv_conv.device_ptr(),
                        z_raw: self.scratch.z_raw.device_ptr(),
                        ab_raw: self.scratch.ab_raw.device_ptr(),
                        a_log: w.a_log,
                        dt_bias: w.dt_bias,
                        norm_w: w.norm,
                        rec_state: state.rec_state.device_ptr(),
                        out: self.scratch.gdn_out.device_ptr(),
                        tokens: batch as u32,
                        qk_heads: *qk_heads,
                        v_heads: *v_heads,
                        head_dim: *head_dim,
                        eps: self.config.rms_norm_eps,
                        use_sigmoid_gate: *sigmoid_gate,
                    };
                    // SAFETY: the ring is sized for every verification row, and the stream
                    // preserves these layer inputs until commit_speculative_prefix.
                    unsafe {
                        if let Some(replay) = replay {
                            self.ops.gdn_conv_readonly(&self.stream, conv)?;
                            self.ops.gdn_verify_readonly128(
                                &self.stream,
                                recurrence,
                                replay.updates.device_ptr(),
                            )?;
                        } else {
                            let index = ring.steps[0]
                                .iter()
                                .position(|backup| backup.layer_idx == layer_idx)
                                .expect("GDN layer backup");
                            let first = &ring.steps[0][index];
                            let stride = ring.steps.get(1).map_or(0, |step| {
                                step[index].rec_state.device_ptr().0
                                    - first.rec_state.device_ptr().0
                            });
                            self.ops.gdn_verify_conv(
                                &self.stream,
                                conv,
                                first.conv_tail.device_ptr(),
                                stride,
                            )?;
                            self.ops.gdn_verify_recurrence(
                                &self.stream,
                                recurrence,
                                first.rec_state.device_ptr(),
                                stride,
                            )?;
                        }
                    }
                } else {
                    for (row_idx, &slot) in slot_indices.iter().enumerate() {
                        let Some(rec) = &self.slots[slot].layers[layer_idx] else {
                            unreachable!();
                        };
                        let conv_tail = &rec.conv_tail;
                        let rec_state = &rec.rec_state;
                        let qkv_off = row_idx * qkv_dim as usize * 2;
                        let v_off = row_idx * v_dim as usize * 2;
                        let ab_off = row_idx * (2 * *v_heads as usize) * 2;
                        unsafe {
                            self.ops.gdn_conv1d_silu(
                                &self.stream,
                                GdnConvArgs {
                                    qkv_in: self.scratch.qkv.device_ptr().offset(qkv_off),
                                    conv_w: w.conv_w,
                                    conv_tail: conv_tail.device_ptr(),
                                    qkv_out: self.scratch.qkv_conv.device_ptr().offset(qkv_off),
                                    tokens: 1,
                                    qkv_dim,
                                    conv_k: *conv_kernel,
                                },
                            )?;
                            self.ops.gdn_decode_step(
                                &self.stream,
                                GdnDecodeArgs {
                                    qkv_conv: self.scratch.qkv_conv.device_ptr().offset(qkv_off),
                                    z_raw: self.scratch.z_raw.device_ptr().offset(v_off),
                                    ab_raw: self.scratch.ab_raw.device_ptr().offset(ab_off),
                                    a_log: w.a_log,
                                    dt_bias: w.dt_bias,
                                    norm_w: w.norm,
                                    rec_state: rec_state.device_ptr(),
                                    out: self.scratch.gdn_out.device_ptr().offset(v_off),
                                    qk_heads: *qk_heads,
                                    v_heads: *v_heads,
                                    head_dim: *head_dim,
                                    eps: self.config.rms_norm_eps,
                                    use_sigmoid_gate: *sigmoid_gate,
                                },
                            )?;
                            if record_spec_snapshots
                                && let Some(ring) = &self.spec_ring
                                && let Some(step_backups) = ring.steps.get(row_idx)
                                && let Some(backup) =
                                    step_backups.iter().find(|b| b.layer_idx == layer_idx)
                            {
                                self.ops.gdn_rollback(
                                    &self.stream,
                                    GdnRollbackArgs {
                                        dst_rec_state: backup.rec_state.device_ptr(),
                                        src_rec_state: rec_state.device_ptr(),
                                        rec_f32_count: backup.rec_f32_count,
                                        dst_conv_tail: backup.conv_tail.device_ptr(),
                                        src_conv_tail: conv_tail.device_ptr(),
                                        conv_bf16_count: backup.conv_bf16_count,
                                    },
                                )?;
                            }
                        }
                    }
                }
                unsafe {
                    self.linear.forward(
                        &self.stream,
                        &w.out_proj,
                        self.scratch.gdn_out.device_ptr(),
                        self.scratch.mixer_out.device_ptr(),
                        batch,
                    )?;
                }
            }
            (
                MixerSpec::SparseAttention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    rope_dim,
                    indexer,
                },
                MixerWeights::SparseAttention(w),
            ) if record_spec_snapshots => {
                let qsa_idx_tail = self.slots[slot_indices[0]].qsa_idx_tails[layer_idx]
                    .as_ref()
                    .map(Region::device_ptr);
                let all_hot = self.slots[slot_indices[0]].all_kv_hot(start_positions[0] + batch);
                run_qsa_mixer(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    w,
                    self.kv_pool.layer(layer_idx),
                    Some(self.slots[slot_indices[0]].kv_block_table.device_ptr()),
                    qsa_idx_tail,
                    self.spec_ring.as_ref().map(|ring| (ring, layer_idx)),
                    &self.scratch,
                    batch,
                    start_positions[0] as u32,
                    Some(self.scratch.decode_pos.device_ptr()),
                    true,
                    all_hot,
                    *q_heads,
                    *kv_heads,
                    *head_dim,
                    *rope_dim,
                    indexer,
                    self.config.rms_norm_eps,
                    self.config.rope_theta as f32,
                )?;
            }
            (
                MixerSpec::SparseAttention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    rope_dim,
                    indexer,
                },
                MixerWeights::SparseAttention(w),
            ) => {
                let q_dim = (q_heads * head_dim) as usize;
                let kv_dim = (kv_heads * head_dim) as usize;
                let idx_q_dim = (indexer.heads * indexer.head_dim) as usize;
                let idx_k_dim = indexer.head_dim as usize;
                let scores_stride = self.scratch.max_num_blocks as u32;
                let kv_mode = match self.kv_precision {
                    KvPrecision::Bf16 => 0u32,
                    KvPrecision::Fp8 => 1u32,
                    KvPrecision::Nvfp4 => 2u32,
                };
                // Batched Q/K/V/indexer projections share one weight read across all `batch` sequences!
                unsafe {
                    if w.has_q_gate {
                        self.linear.forward(
                            &self.stream,
                            &w.q_proj,
                            self.scratch.x_norm.device_ptr(),
                            self.scratch.q_gate_raw.device_ptr(),
                            batch,
                        )?;
                        self.ops.split_q_gate(
                            &self.stream,
                            self.scratch.q_gate_raw.device_ptr(),
                            self.scratch.q.device_ptr(),
                            self.scratch.q_gate.device_ptr(),
                            batch as u32,
                            *q_heads,
                            *head_dim,
                        )?;
                    } else {
                        self.linear.forward(
                            &self.stream,
                            &w.q_proj,
                            self.scratch.x_norm.device_ptr(),
                            self.scratch.q.device_ptr(),
                            batch,
                        )?;
                    }
                    self.linear.forward(
                        &self.stream,
                        &w.k_proj,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.k.device_ptr(),
                        batch,
                    )?;
                    self.linear.forward(
                        &self.stream,
                        &w.v_proj,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.v.device_ptr(),
                        batch,
                    )?;
                    self.linear.forward(
                        &self.stream,
                        &w.index_q_proj,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.idx_q.device_ptr(),
                        batch,
                    )?;
                    self.linear.forward(
                        &self.stream,
                        &w.index_k_proj,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.idx_k.device_ptr(),
                        batch,
                    )?;
                }
                let kv_layer = self.kv_pool.layer(layer_idx);
                let ks_ptr = kv_layer.k_scales.as_ref().map(Region::device_ptr);
                let vs_ptr = kv_layer.v_scales.as_ref().map(Region::device_ptr);
                for (row_idx, (&slot, &pos)) in
                    slot_indices.iter().zip(start_positions.iter()).enumerate()
                {
                    let block_table = Some(self.slots[slot].kv_block_table.device_ptr());
                    let start_pos = pos as u32;
                    let q_ptr = self.scratch.q.device_ptr().offset(row_idx * q_dim * 2);
                    let k_ptr = self.scratch.k.device_ptr().offset(row_idx * kv_dim * 2);
                    let v_ptr = self.scratch.v.device_ptr().offset(row_idx * kv_dim * 2);
                    let iq_ptr = self
                        .scratch
                        .idx_q
                        .device_ptr()
                        .offset(row_idx * idx_q_dim * 2);
                    let ik_ptr = self
                        .scratch
                        .idx_k
                        .device_ptr()
                        .offset(row_idx * idx_k_dim * 2);
                    let out_ptr = self
                        .scratch
                        .attn_out
                        .device_ptr()
                        .offset(row_idx * q_dim * 2);
                    let grid_blocks = (start_pos + 1)
                        .div_ceil(indexer.block_tokens)
                        .min(scores_stride)
                        .div_ceil(128)
                        .clamp(1, 256);

                    unsafe {
                        self.ops.head_rmsnorm_rope(
                            &self.stream,
                            HeadNormRopeArgs {
                                x: q_ptr,
                                weight: w.q_norm,
                                pos_ptr: None,
                                tokens: 1,
                                start_pos,
                                heads: *q_heads,
                                head_dim: *head_dim,
                                rope_dim: *rope_dim,
                                eps: self.config.rms_norm_eps,
                                rope_theta: self.config.rope_theta as f32,
                            },
                        )?;
                        self.ops.head_rmsnorm_rope(
                            &self.stream,
                            HeadNormRopeArgs {
                                x: k_ptr,
                                weight: w.k_norm,
                                pos_ptr: None,
                                tokens: 1,
                                start_pos,
                                heads: *kv_heads,
                                head_dim: *head_dim,
                                rope_dim: *rope_dim,
                                eps: self.config.rms_norm_eps,
                                rope_theta: self.config.rope_theta as f32,
                            },
                        )?;
                        if let Some(iqn) = w.idx_q_norm {
                            self.ops.head_rmsnorm_rope(
                                &self.stream,
                                HeadNormRopeArgs {
                                    x: iq_ptr,
                                    weight: iqn,
                                    pos_ptr: None,
                                    tokens: 1,
                                    start_pos,
                                    heads: indexer.heads,
                                    head_dim: indexer.head_dim,
                                    rope_dim: (*rope_dim).min(indexer.head_dim),
                                    eps: self.config.rms_norm_eps,
                                    rope_theta: self.config.rope_theta as f32,
                                },
                            )?;
                        }
                        let qsa_tail_ptr = self.slots[slot].qsa_idx_tails[layer_idx]
                            .as_ref()
                            .map(Region::device_ptr);
                        let use_compressed = kv_layer.compressed_block_size > 0
                            && w.idx_k_norm.is_some()
                            && qsa_tail_ptr.is_some();
                        let append_idx_dim = if use_compressed { 0 } else { indexer.head_dim };
                        let (cold_k, cold_v, cold_ks, cold_vs, hot_vram_tokens) =
                            kv_layer.cold_ptrs();
                        if kv_mode == 0 {
                            self.ops.kv_cache_append(
                                &self.stream,
                                KvAppendArgs {
                                    k_in: k_ptr,
                                    v_in: v_ptr,
                                    idx_k_in: ik_ptr,
                                    k_cache: kv_layer.k_cache.device_ptr(),
                                    v_cache: kv_layer.v_cache.device_ptr(),
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    cold_k_cache: cold_k,
                                    cold_v_cache: cold_v,
                                    hot_vram_tokens,
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    kv_dim: kv_dim as u32,
                                    idx_dim: append_idx_dim,
                                },
                            )?;
                        } else {
                            self.ops.kv_cache_append_quant(
                                &self.stream,
                                KvAppendQuantArgs {
                                    k_in: k_ptr,
                                    v_in: v_ptr,
                                    idx_k_in: ik_ptr,
                                    k_cache: kv_layer.k_cache.device_ptr(),
                                    v_cache: kv_layer.v_cache.device_ptr(),
                                    k_scales: ks_ptr.expect("quantized KV scales"),
                                    v_scales: vs_ptr.expect("quantized KV scales"),
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    cold_k_cache: cold_k,
                                    cold_v_cache: cold_v,
                                    cold_k_scales: cold_ks,
                                    cold_v_scales: cold_vs,
                                    hot_vram_tokens,
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    kv_heads: *kv_heads,
                                    head_dim: *head_dim,
                                    idx_dim: append_idx_dim,
                                    kv_mode,
                                },
                            )?;
                        }
                        if use_compressed {
                            let ikn = w.idx_k_norm.expect("checked above");
                            let tail_ptr = qsa_tail_ptr.expect("checked above");
                            self.ops.qsa_compress_idx_k(
                                &self.stream,
                                QsaCompressIdxArgs {
                                    idx_k_in: ik_ptr,
                                    idx_k_tail: tail_ptr,
                                    idx_k_norm: ikn,
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    idx_dim: indexer.head_dim,
                                    rope_dim: (*rope_dim).min(indexer.head_dim),
                                    block_size: indexer.block_tokens,
                                    eps: self.config.rms_norm_eps,
                                    rope_theta: self.config.rope_theta as f32,
                                },
                            )?;
                            let comp_grid = ((start_pos + 1) / indexer.block_tokens)
                                .min(scores_stride)
                                .div_ceil(4)
                                .clamp(1, 512);
                            self.ops.qsa_index_topk_compressed(
                                &self.stream,
                                QsaIndexCompressedArgs {
                                    idx_q: iq_ptr,
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    block_scores: self.scratch.block_scores.device_ptr(),
                                    selected_blocks: self.scratch.sel_blocks.device_ptr(),
                                    selected_counts: self.scratch.sel_counts.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    idx_heads: indexer.heads,
                                    idx_head_dim: indexer.head_dim,
                                    block_size: indexer.block_tokens,
                                    scores_stride,
                                    grid_blocks: comp_grid,
                                    topk_blocks: indexer.max_blocks,
                                    long_prefill: false,
                                },
                            )?;
                        } else if let Some(ikn) = w.idx_k_norm {
                            let official_grid = ((start_pos + 1) / indexer.block_tokens)
                                .min(scores_stride)
                                .clamp(1, 256);
                            self.ops.qsa_index_topk_official(
                                &self.stream,
                                QsaIndexOfficialArgs {
                                    idx_q: iq_ptr,
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    idx_k_norm: ikn,
                                    block_scores: self.scratch.block_scores.device_ptr(),
                                    selected_blocks: self.scratch.sel_blocks.device_ptr(),
                                    selected_counts: self.scratch.sel_counts.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    idx_heads: indexer.heads,
                                    idx_head_dim: indexer.head_dim,
                                    rope_dim: (*rope_dim).min(indexer.head_dim),
                                    block_size: indexer.block_tokens,
                                    scores_stride,
                                    grid_blocks: official_grid,
                                    topk_blocks: indexer.max_blocks,
                                    eps: self.config.rms_norm_eps,
                                    rope_theta: self.config.rope_theta as f32,
                                },
                            )?;
                        } else {
                            self.ops.qsa_index_topk(
                                &self.stream,
                                QsaIndexArgs {
                                    idx_q: iq_ptr,
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    idx_head_weights: w.index_head_weights,
                                    block_scores: self.scratch.block_scores.device_ptr(),
                                    selected_blocks: self.scratch.sel_blocks.device_ptr(),
                                    selected_counts: self.scratch.sel_counts.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    idx_heads: indexer.heads,
                                    idx_head_dim: indexer.head_dim,
                                    block_size: indexer.block_tokens,
                                    scores_stride,
                                    grid_blocks,
                                    topk_blocks: indexer.max_blocks,
                                },
                            )?;
                        }
                        let row_all_hot = self.slots[slot].all_kv_hot(start_pos as usize + 1);
                        let stage = self
                            .scratch
                            .qsa_kv_stage
                            .as_ref()
                            .filter(|_| kv_layer.needs_staging(row_all_hot));
                        let (k_p, v_p, ks_p, vs_p, sb_p, bt_p, stage_orig) = if let Some(stage) =
                            stage
                        {
                            let (kv_row, sc_row) =
                                kv_row_and_scale_bytes(*kv_heads, *head_dim, kv_layer.kv_precision);
                            let batch_sel_stride = if w.idx_k_norm.is_some() {
                                indexer.max_blocks + 1
                            } else {
                                indexer.max_blocks
                            };
                            self.ops.qsa_stage_sparse_kv(
                                &self.stream,
                                QsaStageKvArgs {
                                    src_k: kv_layer.k_cache.device_ptr(),
                                    src_v: kv_layer.v_cache.device_ptr(),
                                    src_k_scales: ks_ptr,
                                    src_v_scales: vs_ptr,
                                    cold_src_k: cold_k,
                                    cold_src_v: cold_v,
                                    cold_src_k_scales: cold_ks,
                                    cold_src_v_scales: cold_vs,
                                    hot_vram_tokens,
                                    dst_k: stage.k.device_ptr(),
                                    dst_v: stage.v.device_ptr(),
                                    dst_k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                                    dst_v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                                    sel_blocks: self.scratch.sel_blocks.device_ptr(),
                                    sel_counts: self.scratch.sel_counts.device_ptr(),
                                    hash_key: stage.hash_key.device_ptr(),
                                    hash_val: stage.hash_val.device_ptr(),
                                    unique_blocks: stage.unique_blocks.device_ptr(),
                                    staged_sel_blocks: stage.sel_blocks.device_ptr(),
                                    stage_count: stage.stage_count.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    start_pos,
                                    rows: 1,
                                    sel_stride: batch_sel_stride,
                                    hash_mask: stage.hash_mask,
                                    prefix_only: false,
                                    block_size: indexer.block_tokens,
                                    kv_row_bytes: kv_row,
                                    scale_row_bytes: sc_row,
                                    max_unique_blocks: batch_sel_stride
                                        .min(stage.max_unique_blocks),
                                },
                            )?;
                            (
                                stage.k.device_ptr(),
                                stage.v.device_ptr(),
                                stage.k_scales.as_ref().map(Region::device_ptr),
                                stage.v_scales.as_ref().map(Region::device_ptr),
                                stage.sel_blocks.device_ptr(),
                                None,
                                Some(stage.unique_blocks.device_ptr()),
                            )
                        } else {
                            (
                                kv_layer.k_cache.device_ptr(),
                                kv_layer.v_cache.device_ptr(),
                                ks_ptr,
                                vs_ptr,
                                self.scratch.sel_blocks.device_ptr(),
                                block_table,
                                None,
                            )
                        };
                        self.ops.qsa_flash_decode(
                            &self.stream,
                            QsaFlashDecodeArgs {
                                rows: 1,
                                selected_stride: 0,
                                q: q_ptr,
                                k_cache: k_p,
                                v_cache: v_p,
                                k_scales: ks_p,
                                v_scales: vs_p,
                                selected_blocks: sb_p,
                                selected_counts: self.scratch.sel_counts.device_ptr(),
                                partial_m: self.scratch.qsa_split_m.device_ptr(),
                                partial_l: self.scratch.qsa_split_l.device_ptr(),
                                partial_o: self.scratch.qsa_split_o.device_ptr(),
                                out: out_ptr,
                                pos_ptr: None,
                                block_table: bt_p,
                                stage_orig_blocks: stage_orig,
                                start_pos,
                                q_heads: *q_heads,
                                kv_heads: *kv_heads,
                                head_dim: *head_dim,
                                block_size: indexer.block_tokens,
                                num_splits: QSA_DECODE_SPLITS as u32,
                                kv_mode,
                            },
                        )?;
                    }
                }
                unsafe {
                    if w.has_q_gate {
                        self.ops.mul_sigmoid_inplace(
                            &self.stream,
                            self.scratch.attn_out.device_ptr(),
                            self.scratch.q_gate.device_ptr(),
                            (batch * q_dim) as u32,
                        )?;
                    }
                    self.linear.forward(
                        &self.stream,
                        &w.o_proj,
                        self.scratch.attn_out.device_ptr(),
                        self.scratch.mixer_out.device_ptr(),
                        batch,
                    )?;
                }
            }
            _ => unreachable!("mixer weights match layer spec"),
        }

        if let Some(LayerPleWeights::LegacyProj(ple_proj)) = &self.weights.layers[layer_idx].ple {
            unsafe {
                self.linear.forward(
                    &self.stream,
                    ple_proj,
                    self.scratch.ple_gathered.device_ptr(),
                    self.scratch.ple_delta.device_ptr(),
                    batch,
                )?;
                self.ops.add_inplace(
                    &self.stream,
                    self.scratch.mixer_out.device_ptr(),
                    self.scratch.ple_delta.device_ptr(),
                    (batch * h as usize) as u32,
                )?;
            }
        }

        run_hyperconn_out(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].mixer_hc,
            self.scratch.mixer_out.device_ptr(),
            &self.scratch,
            &self.config,
            batch,
        )?;
        run_hyperconn_in(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].ffn_hc,
            &self.scratch,
            &self.config,
            batch,
        )?;

        let FfnSpec::Moe {
            routed_experts,
            active_experts,
            expert_intermediate,
            shared_intermediate,
        } = self.config.layers[layer_idx].ffn;
        run_moe_ffn(
            &self.ops,
            &self.linear,
            &self.stream,
            layer_idx,
            &self.weights.layers[layer_idx].moe,
            self.expert_cache.as_ref(),
            &self.scratch,
            batch,
            h,
            routed_experts,
            active_experts,
            expert_intermediate,
            shared_intermediate,
            record_spec_snapshots,
            self.routing_policy,
        )?;

        run_hyperconn_out(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].ffn_hc,
            self.scratch.ffn_out.device_ptr(),
            &self.scratch,
            &self.config,
            batch,
        )?;
        Ok(())
    }
}
