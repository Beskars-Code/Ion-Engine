//! `Ideogram4_6Transformer` (9.3B single-stream DiT, 34 layers, `emb_dim = 4608`,
//! `num_heads = 18`, `head_dim = 256`, QK-RMSNorm, 3D interleaved MRoPE, SwiGLU MLP,
//! AdaLN scale + tanh-gate).
//!
//! Supports BF16, FP8-tensorwise, and INT8-ConvRot-256 checkpoints seamlessly via
//! [`LoadedLinear`] and [`DoubleBufferedStaging`], automatically choosing 100% VRAM
//! residency when all 34 blocks fit (FP8/INT8 on 16 GB) or hybrid VRAM + async PCIe 5.0
//! streaming when full BF16 exceeds 16 GB.

use std::path::{Path, PathBuf};

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::media::ScaledMediaWeight;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight};
use ion_kernels::ops::{
    AdalnGateAddArgs, AttentionMaskMode, DenseSdpaArgs, LayerNormArgs, RmsNormArgs, RopeTableArgs,
};
use ion_model::{Ideogram46Config, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::flux2::dit::{
    TransformerLinear, check_streamable_transformer, load_transformer_linear,
};
use crate::media::ideogram46::lora::{BlockLora, DiTLora};
use crate::media::ideogram46::workspace::allocate_workspace;
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, LoadedLinear, StagingSlot, bf16_bytes_to_f32,
    estimate_staged_bytes, f32_to_bf16_bytes, load_bf16_vec_checked,
};

/// Constant coordinate offset separating output image tokens from text/reference positions.
pub const IMAGE_POSITION_OFFSET: i32 = 65_536;
/// Token chunk size for FFN and QKV projections so 2K/4K peak scratch stays bounded.
const TOKEN_CHUNK: usize = 4096;

/// GPU-resident or hybrid VRAM + PCIe-streamed `Ideogram4_6Transformer`.
pub struct Ideogram46DiT {
    cfg: Ideogram46Config,
    weights: WeightIndex,
    lora: DiTLora,
    // Global weights (always VRAM-resident, ~580 MB in BF16).
    input_proj: LoadedLinear,
    ref_latent_proj: LoadedLinear,
    llm_cond_norm: GpuBuffer,
    llm_cond_proj: LoadedLinear,
    t_mlp_in: LoadedLinear,
    t_mlp_out: LoadedLinear,
    adaln_proj: LoadedLinear,
    // Pre-summed `[emb_dim]` BF16 indicator vectors for text, ref, and output image tokens.
    ind_txt: GpuBuffer,
    ind_ref: GpuBuffer,
    ind_img: GpuBuffer,
    final_adaln: LoadedLinear,
    final_linear: LoadedLinear,
    // Blocks `0..resident_blocks.len()` live in VRAM; remaining blocks stream over PCIe.
    resident_blocks: Vec<ResidentBlock>,
    staging: Option<DoubleBufferedStaging>,
}

struct ResidentBlock {
    attn_norm1: GpuBuffer,
    attn_norm2: GpuBuffer,
    ffn_norm1: GpuBuffer,
    ffn_norm2: GpuBuffer,
    norm_q: GpuBuffer,
    norm_k: GpuBuffer,
    adaln_mod: TransformerLinear,
    qkv: TransformerLinear,
    o_proj: TransformerLinear,
    w1: TransformerLinear,
    w2: TransformerLinear,
    w3: TransformerLinear,
}

impl ResidentBlock {
    fn as_view(&self) -> BlockView {
        BlockView {
            attn_norm1: self.attn_norm1.ptr(),
            attn_norm2: self.attn_norm2.ptr(),
            ffn_norm1: self.ffn_norm1.ptr(),
            ffn_norm2: self.ffn_norm2.ptr(),
            norm_q: self.norm_q.ptr(),
            norm_k: self.norm_k.ptr(),
            adaln_mod: self.adaln_mod.as_weight(),
            qkv: self.qkv.as_weight(),
            o_proj: self.o_proj.as_weight(),
            w1: self.w1.as_weight(),
            w2: self.w2.as_weight(),
            w3: self.w3.as_weight(),
        }
    }
}

struct StagedBlock {
    attn_norm1: DevicePtr,
    attn_norm2: DevicePtr,
    ffn_norm1: DevicePtr,
    ffn_norm2: DevicePtr,
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    adaln_mod: MediaLinearWeight,
    qkv: MediaLinearWeight,
    o_proj: MediaLinearWeight,
    w1: MediaLinearWeight,
    w2: MediaLinearWeight,
    w3: MediaLinearWeight,
}

impl StagedBlock {
    fn as_view(&self) -> BlockView {
        BlockView {
            attn_norm1: self.attn_norm1,
            attn_norm2: self.attn_norm2,
            ffn_norm1: self.ffn_norm1,
            ffn_norm2: self.ffn_norm2,
            norm_q: self.norm_q,
            norm_k: self.norm_k,
            adaln_mod: (&self.adaln_mod).into(),
            qkv: (&self.qkv).into(),
            o_proj: (&self.o_proj).into(),
            w1: (&self.w1).into(),
            w2: (&self.w2).into(),
            w3: (&self.w3).into(),
        }
    }
}

struct BlockView {
    attn_norm1: DevicePtr,
    attn_norm2: DevicePtr,
    ffn_norm1: DevicePtr,
    ffn_norm2: DevicePtr,
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    adaln_mod: ScaledMediaWeight,
    qkv: ScaledMediaWeight,
    o_proj: ScaledMediaWeight,
    w1: ScaledMediaWeight,
    w2: ScaledMediaWeight,
    w3: ScaledMediaWeight,
}

impl Ideogram46DiT {
    pub fn open(
        cfg: Ideogram46Config,
        weight_paths: &[PathBuf],
        free_vram_bytes: u64,
        lora_selection: Option<(&Path, f32)>,
    ) -> Result<Self> {
        validate_config(&cfg)?;
        let weights = WeightIndex::open_files(weight_paths)?;
        let lora = DiTLora::load(&weights, lora_selection)?;
        let dim = cfg.emb_dim;

        let input_proj = LoadedLinear::load_checked(&weights, "input_proj", dim, cfg.in_channels)?;
        let ref_latent_proj =
            LoadedLinear::load_checked(&weights, "ref_latent_proj", dim, cfg.ref_in_channels)?;
        let llm_cond_norm =
            load_bf16_vec_checked(&weights, "llm_cond_norm.weight", cfg.llm_features_dim)?;
        let llm_cond_proj =
            LoadedLinear::load_checked(&weights, "llm_cond_proj", dim, cfg.llm_features_dim)?;
        let t_mlp_in = LoadedLinear::load_checked(&weights, "t_embedding.mlp_in", dim, dim)?;
        let t_mlp_out = LoadedLinear::load_checked(&weights, "t_embedding.mlp_out", dim, dim)?;
        let adaln_proj = LoadedLinear::load_checked(&weights, "adaln_proj", cfg.adanln_dim, dim)?;
        let final_adaln = LoadedLinear::load_checked(
            &weights,
            "final_layer.adaln_modulation",
            dim,
            cfg.adanln_dim,
        )?;
        let final_linear =
            LoadedLinear::load_checked(&weights, "final_layer.linear", cfg.in_channels, dim)?;

        // Pre-sum `(embed_image_indicator[0/1] + reference_latent_indicator[0/1])` for each role.
        let (img_ind_0, img_ind_1) =
            load_indicator_pair(&weights, "embed_image_indicator.weight", dim)?;
        let (ref_ind_0, ref_ind_1) =
            load_indicator_pair(&weights, "reference_latent_indicator.weight", dim)?;
        let ind_txt = GpuBuffer::from_bytes(&sum_bf16_vecs(&img_ind_0, &ref_ind_0))?;
        let ind_ref = GpuBuffer::from_bytes(&sum_bf16_vecs(&img_ind_0, &ref_ind_1))?;
        let ind_img = GpuBuffer::from_bytes(&sum_bf16_vecs(&img_ind_1, &ref_ind_0))?;

        let global_bytes = lora.vram_bytes()
            + input_proj.vram_bytes()
            + ref_latent_proj.vram_bytes()
            + (llm_cond_norm.bytes() as u64)
            + llm_cond_proj.vram_bytes()
            + t_mlp_in.vram_bytes()
            + t_mlp_out.vram_bytes()
            + adaln_proj.vram_bytes()
            + final_adaln.vram_bytes()
            + final_linear.vram_bytes()
            + (ind_txt.bytes() + ind_ref.bytes() + ind_img.bytes()) as u64;

        let block_sizes: Vec<_> = (0..cfg.num_layers)
            .map(|idx| estimate_block_bytes(&weights, idx) as u64)
            .collect();
        let slot_bytes = block_sizes.iter().copied().max().unwrap_or(0);
        let all_blocks_bytes: u64 = block_sizes.iter().sum();

        const ACT_RESERVE_FULL: u64 = 2_400_000_000;
        const ACT_RESERVE_STREAM: u64 = 2_600_000_000;
        let resident_bytes = global_bytes + all_blocks_bytes + ACT_RESERVE_FULL;
        let fully_fits = free_vram_bytes >= resident_bytes;

        let mut resident_blocks = Vec::new();
        if fully_fits {
            for i in 0..cfg.num_layers {
                resident_blocks.push(load_resident_block(&weights, &cfg, i)?);
            }
        } else {
            check_streamable_transformer(&weights, resident_bytes, free_vram_bytes)?;
            let stage_pair = 2 * slot_bytes;
            let mut budget =
                free_vram_bytes.saturating_sub(global_bytes + stage_pair + ACT_RESERVE_STREAM);
            for (i, &block_bytes) in block_sizes.iter().enumerate() {
                if budget >= block_bytes {
                    let blk = load_resident_block(&weights, &cfg, i)?;
                    budget -= block_bytes;
                    resident_blocks.push(blk);
                } else {
                    break;
                }
            }
        }

        let staging = if resident_blocks.len() < cfg.num_layers {
            Some(DoubleBufferedStaging::new(slot_bytes as usize)?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            weights,
            lora,
            input_proj,
            ref_latent_proj,
            llm_cond_norm,
            llm_cond_proj,
            t_mlp_in,
            t_mlp_out,
            adaln_proj,
            ind_txt,
            ind_ref,
            ind_img,
            final_adaln,
            final_linear,
            resident_blocks,
            staging,
        })
    }

    pub fn config(&self) -> &Ideogram46Config {
        &self.cfg
    }

    pub fn resident_block_count(&self) -> usize {
        self.resident_blocks.len()
    }

    /// Pre-projects static text features (`[txt_len, 53248]` BF16) and optional reference
    /// latents (`[ref_len, 512]` BF16) once before the 12-step denoising loop so every step
    /// skips `llm_cond_norm` and `llm_cond_proj` (`490 MB` weight read saved per step!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_static_cond(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        txt_features_bf16: &[u8],
        txt_len: usize,
        ref_latents_bf16: &[u8],
        ref_len: usize,
    ) -> Result<GpuBuffer> {
        let dim = self.cfg.emb_dim;
        let cond_len = txt_len + ref_len;
        let cond_gpu = GpuBuffer::alloc(cond_len * dim * 2)?;

        if txt_len > 0 {
            let raw_txt = GpuBuffer::from_bytes(txt_features_bf16)?;
            let norm_txt = GpuBuffer::alloc(txt_len * self.cfg.llm_features_dim * 2)?;
            unsafe {
                ops.rmsnorm(
                    stream,
                    RmsNormArgs {
                        x: raw_txt.ptr(),
                        weight: self.llm_cond_norm.ptr(),
                        out: norm_txt.ptr(),
                        rows: txt_len as u32,
                        dim: self.cfg.llm_features_dim as u32,
                        eps: 1e-6,
                    },
                )?;
                linear.forward(
                    ops,
                    stream,
                    &self.llm_cond_proj.weight,
                    norm_txt.ptr(),
                    cond_gpu.ptr(),
                    txt_len,
                    self.lora.branches("llm_cond_proj"),
                )?;
                ops.bias_add_bf16(
                    stream,
                    cond_gpu.ptr(),
                    Some(self.ind_txt.ptr()),
                    None,
                    txt_len as u32,
                    dim as u32,
                )?;
            }
            stream.synchronize()?;
        }

        if ref_len > 0 {
            let raw_ref = GpuBuffer::from_bytes(ref_latents_bf16)?;
            let dst_ref = cond_gpu.ptr().offset(txt_len * dim * 2);
            unsafe {
                linear.forward(
                    ops,
                    stream,
                    &self.ref_latent_proj.weight,
                    raw_ref.ptr(),
                    dst_ref,
                    ref_len,
                    self.lora.branches("ref_latent_proj"),
                )?;
                ops.bias_add_bf16(
                    stream,
                    dst_ref,
                    Some(self.ind_ref.ptr()),
                    None,
                    ref_len as u32,
                    dim as u32,
                )?;
            }
            stream.synchronize()?;
        }

        Ok(cond_gpu)
    }

    pub(super) fn workspace(
        &self,
        cond_len: usize,
        num_img_tokens: usize,
        rope_cos: DevicePtr,
        rope_sin: DevicePtr,
    ) -> Result<BlockWorkspace> {
        let dim = self.cfg.emb_dim;
        let adaln_dim = self.cfg.adanln_dim;
        let total_len = cond_len + num_img_tokens;
        let row_bytes = dim * 2;
        let hidden_bytes = total_len * row_bytes;
        let chunk = total_len.min(TOKEN_CHUNK);
        let mlp_bytes = chunk * self.cfg.intermediate_size * 2;
        let (
            _storage,
            [
                h_ptr,
                norm_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                attn_ptr,
                proj_ptr,
                mod_ptr,
                qkv_chunk_ptr,
                mlp_w1_ptr,
                mlp_w3_ptr,
                t_mid,
                t_cond,
                adaln_input,
                final_c_silu,
                final_scale,
            ],
        ) = allocate_workspace([
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            4 * row_bytes,
            chunk * 3 * row_bytes,
            mlp_bytes,
            mlp_bytes,
            row_bytes,
            row_bytes,
            adaln_dim * 2,
            adaln_dim * 2,
            row_bytes,
        ])?;
        Ok(BlockWorkspace {
            _storage,
            total_len,
            num_img_tokens,
            cond_bytes: cond_len * row_bytes,
            h_ptr,
            norm_ptr,
            q_ptr,
            k_ptr,
            v_ptr,
            attn_ptr,
            proj_ptr,
            mod_ptr,
            qkv_chunk_ptr,
            mlp_w1_ptr,
            mlp_w3_ptr,
            t_mid,
            t_cond,
            adaln_input,
            final_c_silu,
            final_scale,
            rope_cos,
            rope_sin,
        })
    }

    pub(super) fn timestep_inputs(&self, times: &[f32]) -> Result<GpuBuffer> {
        let bytes = times
            .iter()
            .flat_map(|time| {
                f32_to_bf16_bytes(&ideogram_sinusoidal_embedding(1e4 * time, self.cfg.emb_dim))
            })
            .collect::<Vec<_>>();
        GpuBuffer::from_bytes(&bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &mut self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        static_cond: DevicePtr,
        img_latents: DevicePtr,
        timestep: DevicePtr,
        ws: &BlockWorkspace,
        velocity: DevicePtr,
    ) -> Result<()> {
        let dim = self.cfg.emb_dim;
        let adaln_dim = self.cfg.adanln_dim;
        let num_img_tokens = ws.num_img_tokens;
        let img_hidden = ws.h_ptr.offset(ws.cond_bytes);

        unsafe {
            linear.forward(
                ops,
                stream,
                &self.t_mlp_in.weight,
                timestep,
                ws.t_mid,
                1,
                self.lora.branches("t_embedding.mlp_in"),
            )?;
            ops.silu_bf16(stream, ws.t_mid, ws.t_mid, dim as u64)?;
            linear.forward(
                ops,
                stream,
                &self.t_mlp_out.weight,
                ws.t_mid,
                ws.t_cond,
                1,
                self.lora.branches("t_embedding.mlp_out"),
            )?;
            linear.forward(
                ops,
                stream,
                &self.adaln_proj.weight,
                ws.t_cond,
                ws.adaln_input,
                1,
                self.lora.branches("adaln_proj"),
            )?;
            ops.silu_bf16(stream, ws.adaln_input, ws.adaln_input, adaln_dim as u64)?;
            // `Ideogram4_6FinalLayer` applies `F.silu(c)` again before `adaln_modulation`.
            ops.silu_bf16(stream, ws.adaln_input, ws.final_c_silu, adaln_dim as u64)?;
            linear.forward(
                ops,
                stream,
                &self.final_adaln.weight,
                ws.final_c_silu,
                ws.final_scale,
                1,
                self.lora.branches("final_layer.adaln_modulation"),
            )?;
        }

        unsafe {
            ws.h_ptr
                .copy_from_device_async(static_cond, ws.cond_bytes, stream)?;
            linear.forward(
                ops,
                stream,
                &self.input_proj.weight,
                img_latents,
                img_hidden,
                num_img_tokens,
                self.lora.branches("input_proj"),
            )?;
            ops.bias_add_bf16(
                stream,
                img_hidden,
                Some(self.ind_img.ptr()),
                None,
                num_img_tokens as u32,
                dim as u32,
            )?;
        }

        // 3. Run resident blocks, then async PCIe-streamed tail blocks if any.
        let res_count = self.resident_blocks.len();
        for (idx, blk) in self.resident_blocks.iter().enumerate() {
            dispatch_block(
                &self.cfg,
                ops,
                linear,
                stream,
                &blk.as_view(),
                ws,
                self.lora.block("layers", idx),
            )?;
        }
        if res_count < self.cfg.num_layers {
            let staging = self
                .staging
                .as_mut()
                .expect("staging allocated for streamed blocks");
            let mut cur_blk = {
                let slot = staging.begin_pack(0)?;
                let b = stage_block(&self.weights, &self.cfg, slot, res_count)?;
                staging.commit_copy(0)?;
                b
            };
            for idx in res_count..self.cfg.num_layers {
                let step = idx - res_count;
                let cur_slot = step & 1;
                staging.begin_compute(cur_slot, stream)?;
                dispatch_block(
                    &self.cfg,
                    ops,
                    linear,
                    stream,
                    &cur_blk.as_view(),
                    ws,
                    self.lora.block("layers", idx),
                )?;
                staging.end_compute(cur_slot, stream)?;

                if idx + 1 < self.cfg.num_layers {
                    let next_slot = cur_slot ^ 1;
                    let slot = staging.begin_pack(next_slot)?;
                    let nb = stage_block(&self.weights, &self.cfg, slot, idx + 1)?;
                    staging.commit_copy(next_slot)?;
                    cur_blk = nb;
                }
            }
        }

        // 4. Final LayerNorm(no affine, eps=1e-6) * (1 + scale) -> linear on output image tokens.
        unsafe {
            ops.layernorm_adaln_bf16(
                stream,
                &LayerNormArgs {
                    x: img_hidden,
                    weight: None,
                    bias: None,
                    out: ws.norm_ptr,
                    rows: num_img_tokens as u32,
                    dim: dim as u32,
                    eps: 1e-6,
                },
                ws.final_scale,
                None,
            )?;
            linear.forward(
                ops,
                stream,
                &self.final_linear.weight,
                ws.norm_ptr,
                velocity,
                num_img_tokens,
                self.lora.branches("final_layer.linear"),
            )?;
        }
        Ok(())
    }
}

pub(super) struct BlockWorkspace {
    _storage: GpuBuffer,
    total_len: usize,
    num_img_tokens: usize,
    cond_bytes: usize,
    h_ptr: DevicePtr,
    norm_ptr: DevicePtr,
    q_ptr: DevicePtr,
    k_ptr: DevicePtr,
    v_ptr: DevicePtr,
    attn_ptr: DevicePtr,
    proj_ptr: DevicePtr,
    mod_ptr: DevicePtr,
    qkv_chunk_ptr: DevicePtr,
    mlp_w1_ptr: DevicePtr,
    mlp_w3_ptr: DevicePtr,
    t_mid: DevicePtr,
    t_cond: DevicePtr,
    adaln_input: DevicePtr,
    final_c_silu: DevicePtr,
    final_scale: DevicePtr,
    rope_cos: DevicePtr,
    rope_sin: DevicePtr,
}

fn dispatch_block(
    cfg: &Ideogram46Config,
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    blk: &BlockView,
    ws: &BlockWorkspace,
    lora: BlockLora<'_>,
) -> Result<()> {
    let dim = cfg.emb_dim;
    let inter = cfg.intermediate_size;
    let heads = cfg.num_heads as u32;
    let hd = cfg.head_dim() as u32;
    let attn_scale = 1.0 / (cfg.head_dim() as f32).sqrt();
    let mod_bytes = dim * 2;

    let scale_msa = ws.mod_ptr;
    let gate_msa = ws.mod_ptr.offset(mod_bytes);
    let scale_mlp = ws.mod_ptr.offset(2 * mod_bytes);
    let gate_mlp = ws.mod_ptr.offset(3 * mod_bytes);

    unsafe {
        // 1. Per-block AdaLN `(scale_msa, gate_msa, scale_mlp, gate_mlp)`.
        linear.forward(
            ops,
            stream,
            blk.adaln_mod,
            ws.adaln_input,
            ws.mod_ptr,
            1,
            lora.branches("adaln_modulation"),
        )?;

        // 2. Attention branch: `attention_norm1(x) * (1 + scale_msa) -> QKV -> QK-RMSNorm -> 3D MRoPE -> SDPA -> o -> attention_norm2 -> x + tanh(gate_msa) * ...`
        ops.rmsnorm_adaln_bf16(
            stream,
            RmsNormArgs {
                x: ws.h_ptr,
                weight: blk.attn_norm1,
                out: ws.norm_ptr,
                rows: ws.total_len as u32,
                dim: dim as u32,
                eps: cfg.norm_eps,
            },
            scale_msa,
        )?;

        let mut off = 0usize;
        while off < ws.total_len {
            let chunk = (ws.total_len - off).min(TOKEN_CHUNK);
            let byte_off = off * dim * 2;
            linear.forward(
                ops,
                stream,
                blk.qkv,
                ws.norm_ptr.offset(byte_off),
                ws.qkv_chunk_ptr,
                chunk,
                lora.branches("attention.qkv"),
            )?;
            ops.split_qkv_rows_bf16(
                stream,
                ws.qkv_chunk_ptr,
                ws.q_ptr.offset(byte_off),
                ws.k_ptr.offset(byte_off),
                ws.v_ptr.offset(byte_off),
                chunk as u32,
                dim as u32,
            )?;
            off += chunk;
        }

        ops.head_rmsnorm_bf16(
            stream,
            ws.q_ptr,
            Some(blk.norm_q),
            ws.total_len as u32,
            heads,
            hd,
            1e-5,
        )?;
        ops.head_rmsnorm_bf16(
            stream,
            ws.k_ptr,
            Some(blk.norm_k),
            ws.total_len as u32,
            heads,
            hd,
            1e-5,
        )?;
        ops.rope_table_bf16(
            stream,
            &RopeTableArgs {
                x: ws.q_ptr,
                cos_table: ws.rope_cos,
                sin_table: ws.rope_sin,
                tokens: ws.total_len as u32,
                heads,
                head_dim: hd,
                rot_half: hd / 2,
                interleaved: false,
            },
        )?;
        ops.rope_table_bf16(
            stream,
            &RopeTableArgs {
                x: ws.k_ptr,
                cos_table: ws.rope_cos,
                sin_table: ws.rope_sin,
                tokens: ws.total_len as u32,
                heads,
                head_dim: hd,
                rot_half: hd / 2,
                interleaved: false,
            },
        )?;
        ops.dense_sdpa_bf16(
            stream,
            &DenseSdpaArgs {
                q: ws.q_ptr,
                k: ws.k_ptr,
                v: ws.v_ptr,
                out: ws.attn_ptr,
                q_len: ws.total_len as u32,
                kv_len: ws.total_len as u32,
                q_heads: heads,
                kv_heads: heads,
                head_dim: hd,
                scale: attn_scale,
                mask: AttentionMaskMode::Bidirectional,
            },
        )?;
        linear.forward(
            ops,
            stream,
            blk.o_proj,
            ws.attn_ptr,
            ws.proj_ptr,
            ws.total_len,
            lora.branches("attention.o"),
        )?;
        ops.rmsnorm(
            stream,
            RmsNormArgs {
                x: ws.proj_ptr,
                weight: blk.attn_norm2,
                out: ws.proj_ptr,
                rows: ws.total_len as u32,
                dim: dim as u32,
                eps: cfg.norm_eps,
            },
        )?;
        ops.adaln_gate_add_bf16(
            stream,
            &AdalnGateAddArgs {
                residual: ws.h_ptr,
                sublayer: ws.proj_ptr,
                gate: gate_msa,
                mod_indices: None,
                tokens: ws.total_len as u32,
                dim: dim as u32,
                mod_stride: dim as u32,
                use_tanh: true,
            },
        )?;

        // 3. FFN branch (chunked): `ffn_norm1(x) * (1 + scale_mlp) -> w2(silu(w1) * w3) -> ffn_norm2 -> x + tanh(gate_mlp) * ...`
        ops.rmsnorm_adaln_bf16(
            stream,
            RmsNormArgs {
                x: ws.h_ptr,
                weight: blk.ffn_norm1,
                out: ws.norm_ptr,
                rows: ws.total_len as u32,
                dim: dim as u32,
                eps: cfg.norm_eps,
            },
            scale_mlp,
        )?;

        let mut off = 0usize;
        while off < ws.total_len {
            let chunk = (ws.total_len - off).min(TOKEN_CHUNK);
            let byte_off = off * dim * 2;
            let x_chunk = ws.norm_ptr.offset(byte_off);
            linear.forward_pair_shared_x(
                ops,
                stream,
                x_chunk,
                chunk,
                (blk.w1, ws.mlp_w1_ptr, lora.branches("feed_forward.w1")),
                (blk.w3, ws.mlp_w3_ptr, lora.branches("feed_forward.w3")),
            )?;
            ops.swiglu_pair_bf16(
                stream,
                ws.mlp_w1_ptr,
                ws.mlp_w3_ptr,
                ws.mlp_w1_ptr,
                (chunk * inter) as u64,
            )?;
            linear.forward(
                ops,
                stream,
                blk.w2,
                ws.mlp_w1_ptr,
                ws.proj_ptr,
                chunk,
                lora.branches("feed_forward.w2"),
            )?;
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: ws.proj_ptr,
                    weight: blk.ffn_norm2,
                    out: ws.proj_ptr,
                    rows: chunk as u32,
                    dim: dim as u32,
                    eps: cfg.norm_eps,
                },
            )?;
            ops.adaln_gate_add_bf16(
                stream,
                &AdalnGateAddArgs {
                    residual: ws.h_ptr.offset(byte_off),
                    sublayer: ws.proj_ptr,
                    gate: gate_mlp,
                    mod_indices: None,
                    tokens: chunk as u32,
                    dim: dim as u32,
                    mod_stride: dim as u32,
                    use_tanh: true,
                },
            )?;
            off += chunk;
        }
    }
    Ok(())
}

fn validate_config(cfg: &Ideogram46Config) -> Result<()> {
    if cfg.num_heads == 0 || cfg.emb_dim % cfg.num_heads != 0 {
        return Err(EngineError::InvalidWeight {
            name: "transformer/config.json".into(),
            detail: format!(
                "emb_dim {} must be divisible by num_heads {}",
                cfg.emb_dim, cfg.num_heads
            ),
        });
    }
    let hd = cfg.head_dim();
    if hd != 256 && hd != 128 && hd != 64 {
        return Err(EngineError::InvalidWeight {
            name: "transformer/config.json".into(),
            detail: format!("unsupported Ideogram-4.6 head_dim {hd} (expected 256, 128, or 64)"),
        });
    }
    Ok(())
}

fn load_indicator_pair(
    weights: &WeightIndex,
    key: &str,
    dim: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    if info.shape != [2, dim as u64] {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("expected [2, {dim}], got {:?}", info.shape),
        });
    }
    let vals = bf16_bytes_to_f32(bytes);
    Ok((vals[..dim].to_vec(), vals[dim..2 * dim].to_vec()))
}

fn sum_bf16_vecs(a: &[f32], b: &[f32]) -> Vec<u8> {
    let summed: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect();
    f32_to_bf16_bytes(&summed)
}

fn load_resident_block(
    weights: &WeightIndex,
    cfg: &Ideogram46Config,
    idx: usize,
) -> Result<ResidentBlock> {
    let dim = cfg.emb_dim;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim();
    let p = format!("layers.{idx}");
    Ok(ResidentBlock {
        attn_norm1: load_bf16_vec_checked(weights, &format!("{p}.attention_norm1.weight"), dim)?,
        attn_norm2: load_bf16_vec_checked(weights, &format!("{p}.attention_norm2.weight"), dim)?,
        ffn_norm1: load_bf16_vec_checked(weights, &format!("{p}.ffn_norm1.weight"), dim)?,
        ffn_norm2: load_bf16_vec_checked(weights, &format!("{p}.ffn_norm2.weight"), dim)?,
        norm_q: load_bf16_vec_checked(weights, &format!("{p}.attention.norm_q.weight"), hd)?,
        norm_k: load_bf16_vec_checked(weights, &format!("{p}.attention.norm_k.weight"), hd)?,
        adaln_mod: load_transformer_linear(
            weights,
            &format!("{p}.adaln_modulation"),
            4 * dim,
            cfg.adanln_dim,
        )?,
        qkv: load_transformer_linear(weights, &format!("{p}.attention.qkv"), 3 * dim, dim)?,
        o_proj: load_transformer_linear(weights, &format!("{p}.attention.o"), dim, dim)?,
        w1: load_transformer_linear(weights, &format!("{p}.feed_forward.w1"), inter, dim)?,
        w2: load_transformer_linear(weights, &format!("{p}.feed_forward.w2"), dim, inter)?,
        w3: load_transformer_linear(weights, &format!("{p}.feed_forward.w3"), inter, dim)?,
    })
}

fn estimate_block_bytes(weights: &WeightIndex, idx: usize) -> usize {
    let p = format!("layers.{idx}");
    let linears = vec![
        format!("{p}.adaln_modulation"),
        format!("{p}.attention.qkv"),
        format!("{p}.attention.o"),
        format!("{p}.feed_forward.w1"),
        format!("{p}.feed_forward.w2"),
        format!("{p}.feed_forward.w3"),
    ];
    let extras = vec![
        format!("{p}.attention_norm1.weight"),
        format!("{p}.attention_norm2.weight"),
        format!("{p}.ffn_norm1.weight"),
        format!("{p}.ffn_norm2.weight"),
        format!("{p}.attention.norm_q.weight"),
        format!("{p}.attention.norm_k.weight"),
    ];
    estimate_staged_bytes(weights, &linears, &extras)
}

fn stage_block(
    weights: &WeightIndex,
    cfg: &Ideogram46Config,
    slot: &mut StagingSlot,
    idx: usize,
) -> Result<StagedBlock> {
    let dim = cfg.emb_dim;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim();
    let p = format!("layers.{idx}");
    Ok(StagedBlock {
        attn_norm1: slot.stage_bf16_vec_checked(
            weights,
            &format!("{p}.attention_norm1.weight"),
            dim,
        )?,
        attn_norm2: slot.stage_bf16_vec_checked(
            weights,
            &format!("{p}.attention_norm2.weight"),
            dim,
        )?,
        ffn_norm1: slot.stage_bf16_vec_checked(weights, &format!("{p}.ffn_norm1.weight"), dim)?,
        ffn_norm2: slot.stage_bf16_vec_checked(weights, &format!("{p}.ffn_norm2.weight"), dim)?,
        norm_q: slot.stage_bf16_vec_checked(
            weights,
            &format!("{p}.attention.norm_q.weight"),
            hd,
        )?,
        norm_k: slot.stage_bf16_vec_checked(
            weights,
            &format!("{p}.attention.norm_k.weight"),
            hd,
        )?,
        adaln_mod: slot.stage_linear_checked(
            weights,
            &format!("{p}.adaln_modulation"),
            4 * dim,
            cfg.adanln_dim,
        )?,
        qkv: slot.stage_linear_checked(weights, &format!("{p}.attention.qkv"), 3 * dim, dim)?,
        o_proj: slot.stage_linear_checked(weights, &format!("{p}.attention.o"), dim, dim)?,
        w1: slot.stage_linear_checked(weights, &format!("{p}.feed_forward.w1"), inter, dim)?,
        w2: slot.stage_linear_checked(weights, &format!("{p}.feed_forward.w2"), dim, inter)?,
        w3: slot.stage_linear_checked(weights, &format!("{p}.feed_forward.w3"), inter, dim)?,
    })
}

/// Exact sinusoidal timestep embedding matching `modeling_ideogram4_6._sinusoidal_embedding`:
/// `freq[i] = exp(-ln(1e4) * i / (half - 1))`, layout `[sin; cos]`.
fn ideogram_sinusoidal_embedding(scaled_t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let log_scale = (1e4f64).ln();
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-log_scale * (i as f64) / denom).exp();
        let arg = (scaled_t as f64) * freq;
        out[i] = arg.sin() as f32;
        out[half + i] = arg.cos() as f32;
    }
    out
}

/// Builds 3D interleaved MRoPE `(cos, sin)` tables `[total_tokens, head_dim / 2]` matching
/// `Ideogram4_6MRoPE` + `Ideogram4_6Pipeline._build_inputs` in FP64 (required because output
/// image positions start at `65536`).
pub fn build_ideogram46_mrope_tables(
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
    txt_len: usize,
    ref_grids: &[(usize, usize)],
    out_grid: (usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let ref_tokens: usize = ref_grids.iter().map(|&(h, w)| h * w).sum();
    let out_tokens = out_grid.0 * out_grid.1;
    let mut pos: Vec<[i32; 3]> = Vec::with_capacity(txt_len + ref_tokens + out_tokens);

    // 1. Text tokens: `(i, i, i)` for `i in 0..txt_len`.
    for i in 0..txt_len {
        let p = i as i32;
        pos.push([p, p, p]);
    }

    // 2. Reference tokens anchored at `txt_len`, reproducing Qwen3-VL vision_start offsets.
    if !ref_grids.is_empty() {
        let mut raw_refs: Vec<[i32; 3]> = Vec::with_capacity(ref_tokens);
        let mut next_start = 0i32;
        for &(rh, rw) in ref_grids {
            let offset = next_start + 1;
            for y in 0..rh {
                for x in 0..rw {
                    raw_refs.push([offset, offset + y as i32, offset + x as i32]);
                }
            }
            next_start = offset + (rh.max(rw) as i32);
        }
        let min_coord = raw_refs
            .iter()
            .flat_map(|c| c.iter().copied())
            .min()
            .unwrap_or(0);
        let shift = (txt_len as i32) - min_coord;
        for [t, h, w] in raw_refs {
            pos.push([t + shift, h + shift, w + shift]);
        }
    }

    // 3. Output image tokens: `(65536, 65536 + y, 65536 + x)`.
    for y in 0..out_grid.0 {
        for x in 0..out_grid.1 {
            pos.push([
                IMAGE_POSITION_OFFSET,
                IMAGE_POSITION_OFFSET + y as i32,
                IMAGE_POSITION_OFFSET + x as i32,
            ]);
        }
    }

    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();

    // Axis assignment per half-dim index matching `Ideogram4_6MRoPE.forward`:
    // H occupies `1, 4, 7, ... < mrope_section[1] * 3`; W occupies `2, 5, 8, ... < mrope_section[2] * 3`;
    // all remaining indices use T (axis 0).
    let h_limit = (mrope_section[1] * 3).min(half);
    let w_limit = (mrope_section[2] * 3).min(half);
    let axis_map: Vec<usize> = (0..half)
        .map(|i| {
            if i < h_limit && i % 3 == 1 {
                1
            } else if i < w_limit && i % 3 == 2 {
                2
            } else {
                0
            }
        })
        .collect();

    let mut cos = vec![0.0f32; pos.len() * half];
    let mut sin = vec![0.0f32; pos.len() * half];
    for (ti, p3) in pos.iter().enumerate() {
        let base = ti * half;
        for i in 0..half {
            let angle = (p3[axis_map[i]] as f64) * inv_freq[i];
            cos[base + i] = angle.cos() as f32;
            sin[base + i] = angle.sin() as f32;
        }
    }
    (cos, sin)
}
