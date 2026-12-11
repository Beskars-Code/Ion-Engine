//! `Ideogram4_6Transformer` (9.3B single-stream DiT, 34 layers, `emb_dim = 4608`,
//! `num_heads = 18`, `head_dim = 256`, QK-RMSNorm, 3D interleaved MRoPE, SwiGLU MLP,
//! AdaLN scale + tanh-gate).
//!
//! Supports BF16, FP8-tensorwise, and INT8-ConvRot-256 checkpoints seamlessly via
//! [`LoadedLinear`] and [`DoubleBufferedStaging`], automatically choosing 100% VRAM
//! residency when all 34 blocks fit (FP8/INT8 on 16 GB) or hybrid VRAM + async PCIe 5.0
//! streaming when full BF16 exceeds 16 GB.

use std::path::PathBuf;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight};
use ion_kernels::ops::{
    AdalnGateAddArgs, AdalnModulateArgs, AttentionMaskMode, DenseSdpaArgs, LayerNormArgs,
    RmsNormArgs, RopeTableArgs,
};
use ion_model::{Ideogram46Config, WeightIndex};

use crate::error::{EngineError, Result};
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
    adaln_mod: LoadedLinear,
    qkv: LoadedLinear,
    o_proj: LoadedLinear,
    w1: LoadedLinear,
    w2: LoadedLinear,
    w3: LoadedLinear,
}

impl ResidentBlock {
    fn as_view(&self) -> BlockView<'_> {
        BlockView {
            attn_norm1: self.attn_norm1.ptr(),
            attn_norm2: self.attn_norm2.ptr(),
            ffn_norm1: self.ffn_norm1.ptr(),
            ffn_norm2: self.ffn_norm2.ptr(),
            norm_q: self.norm_q.ptr(),
            norm_k: self.norm_k.ptr(),
            adaln_mod: &self.adaln_mod.weight,
            qkv: &self.qkv.weight,
            o_proj: &self.o_proj.weight,
            w1: &self.w1.weight,
            w2: &self.w2.weight,
            w3: &self.w3.weight,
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
    fn as_view(&self) -> BlockView<'_> {
        BlockView {
            attn_norm1: self.attn_norm1,
            attn_norm2: self.attn_norm2,
            ffn_norm1: self.ffn_norm1,
            ffn_norm2: self.ffn_norm2,
            norm_q: self.norm_q,
            norm_k: self.norm_k,
            adaln_mod: &self.adaln_mod,
            qkv: &self.qkv,
            o_proj: &self.o_proj,
            w1: &self.w1,
            w2: &self.w2,
            w3: &self.w3,
        }
    }
}

struct BlockView<'a> {
    attn_norm1: DevicePtr,
    attn_norm2: DevicePtr,
    ffn_norm1: DevicePtr,
    ffn_norm2: DevicePtr,
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    adaln_mod: &'a MediaLinearWeight,
    qkv: &'a MediaLinearWeight,
    o_proj: &'a MediaLinearWeight,
    w1: &'a MediaLinearWeight,
    w2: &'a MediaLinearWeight,
    w3: &'a MediaLinearWeight,
}

impl Ideogram46DiT {
    pub fn open(
        cfg: Ideogram46Config,
        weight_paths: &[PathBuf],
        free_vram_bytes: u64,
    ) -> Result<Self> {
        validate_config(&cfg)?;
        let weights = WeightIndex::open_files(weight_paths)?;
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

        let global_bytes = input_proj.vram_bytes()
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
        let fully_fits = free_vram_bytes > global_bytes + all_blocks_bytes + ACT_RESERVE_FULL;

        let mut resident_blocks = Vec::new();
        if fully_fits {
            for i in 0..cfg.num_layers {
                resident_blocks.push(load_resident_block(&weights, &cfg, i)?);
            }
        } else {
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
                    &[],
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
                    &[],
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

    /// Runs one CFG-free velocity prediction step for `t in (0, 1)`, returning
    /// `[num_img_tokens, 128]` F32 velocity.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        static_cond_gpu: &GpuBuffer,
        cond_len: usize,
        img_latents_bf16: &[u8],
        num_img_tokens: usize,
        t: f32,
        rope_cos_gpu: DevicePtr,
        rope_sin_gpu: DevicePtr,
    ) -> Result<Vec<f32>> {
        let dim = self.cfg.emb_dim;
        let inter = self.cfg.intermediate_size;
        let adaln_dim = self.cfg.adanln_dim;
        let total_len = cond_len + num_img_tokens;
        let cond_bytes = cond_len * dim * 2;

        // 1. Scalar timestep embedding (`scaled = 1e4 * t`, `[sin; cos]`, `half - 1` freq).
        let t_sin = ideogram_sinusoidal_embedding(1e4 * t, dim);
        let t_sin_gpu = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&t_sin))?;
        let t_mid = GpuBuffer::alloc(dim * 2)?;
        let t_cond = GpuBuffer::alloc(dim * 2)?;
        let adaln_input = GpuBuffer::alloc(adaln_dim * 2)?;
        let final_c_silu = GpuBuffer::alloc(adaln_dim * 2)?;
        let final_scale = GpuBuffer::alloc(dim * 2)?;

        unsafe {
            linear.forward(
                ops,
                stream,
                &self.t_mlp_in.weight,
                t_sin_gpu.ptr(),
                t_mid.ptr(),
                1,
                &[],
            )?;
            ops.silu_bf16(stream, t_mid.ptr(), t_mid.ptr(), dim as u64)?;
            linear.forward(
                ops,
                stream,
                &self.t_mlp_out.weight,
                t_mid.ptr(),
                t_cond.ptr(),
                1,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &self.adaln_proj.weight,
                t_cond.ptr(),
                adaln_input.ptr(),
                1,
                &[],
            )?;
            ops.silu_bf16(
                stream,
                adaln_input.ptr(),
                adaln_input.ptr(),
                adaln_dim as u64,
            )?;
            // `Ideogram4_6FinalLayer` applies `F.silu(c)` again before `adaln_modulation`.
            ops.silu_bf16(
                stream,
                adaln_input.ptr(),
                final_c_silu.ptr(),
                adaln_dim as u64,
            )?;
            linear.forward(
                ops,
                stream,
                &self.final_adaln.weight,
                final_c_silu.ptr(),
                final_scale.ptr(),
                1,
                &[],
            )?;
        }

        // 2. Pack `[static_cond, input_proj(z) + ind_img]` into contiguous `h [total_len, dim]`.
        let h_buf = GpuBuffer::alloc(total_len * dim * 2)?;
        if cond_bytes > 0 {
            let cond_host = static_cond_gpu.read_to_vec(cond_bytes)?;
            h_buf.write_from_host_on_stream(stream, &cond_host)?;
        }
        {
            let z_gpu = GpuBuffer::from_bytes(img_latents_bf16)?;
            let img_dst = h_buf.ptr().offset(cond_bytes);
            unsafe {
                linear.forward(
                    ops,
                    stream,
                    &self.input_proj.weight,
                    z_gpu.ptr(),
                    img_dst,
                    num_img_tokens,
                    &[],
                )?;
                ops.bias_add_bf16(
                    stream,
                    img_dst,
                    Some(self.ind_img.ptr()),
                    None,
                    num_img_tokens as u32,
                    dim as u32,
                )?;
            }
            stream.synchronize()?;
        }

        // Shared activation buffers reused across all 34 blocks.
        let norm_buf = GpuBuffer::alloc(total_len * dim * 2)?;
        let q_buf = GpuBuffer::alloc(total_len * dim * 2)?;
        let k_buf = GpuBuffer::alloc(total_len * dim * 2)?;
        let v_buf = GpuBuffer::alloc(total_len * dim * 2)?;
        let attn_buf = GpuBuffer::alloc(total_len * dim * 2)?;
        let proj_buf = GpuBuffer::alloc(total_len * dim * 2)?;
        let mod_buf = GpuBuffer::alloc(4 * dim * 2)?;

        let chunk_max = total_len.min(TOKEN_CHUNK);
        let qkv_chunk_buf = GpuBuffer::alloc(chunk_max * 3 * dim * 2)?;
        let mlp_w1_buf = GpuBuffer::alloc(chunk_max * inter * 2)?;
        let mlp_w3_buf = GpuBuffer::alloc(chunk_max * inter * 2)?;

        let ws = BlockWorkspace {
            total_len,
            h_ptr: h_buf.ptr(),
            norm_ptr: norm_buf.ptr(),
            q_ptr: q_buf.ptr(),
            k_ptr: k_buf.ptr(),
            v_ptr: v_buf.ptr(),
            attn_ptr: attn_buf.ptr(),
            proj_ptr: proj_buf.ptr(),
            mod_ptr: mod_buf.ptr(),
            qkv_chunk_ptr: qkv_chunk_buf.ptr(),
            mlp_w1_ptr: mlp_w1_buf.ptr(),
            mlp_w3_ptr: mlp_w3_buf.ptr(),
            adaln_input: adaln_input.ptr(),
            rope_cos: rope_cos_gpu,
            rope_sin: rope_sin_gpu,
        };

        // 3. Run resident blocks, then async PCIe-streamed tail blocks if any.
        let res_count = self.resident_blocks.len();
        for blk in &self.resident_blocks {
            dispatch_block(&self.cfg, ops, linear, stream, &blk.as_view(), &ws)?;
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
                dispatch_block(&self.cfg, ops, linear, stream, &cur_blk.as_view(), &ws)?;
                staging.end_compute(cur_slot, stream)?;

                if idx + 1 < self.cfg.num_layers {
                    let next_slot = cur_slot ^ 1;
                    let slot = staging.begin_pack(next_slot)?;
                    let nb = stage_block(&self.weights, &self.cfg, slot, idx + 1)?;
                    staging.commit_copy(next_slot)?;
                    cur_blk = nb;
                }
            }
            staging.finish(stream)?;
        }

        // 4. Final LayerNorm(no affine, eps=1e-6) * (1 + scale) -> linear on output image tokens.
        let out_gpu = GpuBuffer::alloc(num_img_tokens * self.cfg.in_channels * 2)?;
        let img_hidden = h_buf.ptr().offset(cond_bytes);
        unsafe {
            ops.layernorm_bf16(
                stream,
                &LayerNormArgs {
                    x: img_hidden,
                    weight: None,
                    bias: None,
                    out: norm_buf.ptr(),
                    rows: num_img_tokens as u32,
                    dim: dim as u32,
                    eps: 1e-6,
                },
            )?;
            ops.adaln_modulate_bf16(
                stream,
                &AdalnModulateArgs {
                    x_norm: norm_buf.ptr(),
                    scale: final_scale.ptr(),
                    shift: None,
                    mod_indices: None,
                    out: norm_buf.ptr(),
                    tokens: num_img_tokens as u32,
                    dim: dim as u32,
                    mod_stride: dim as u32,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &self.final_linear.weight,
                norm_buf.ptr(),
                out_gpu.ptr(),
                num_img_tokens,
                &[],
            )?;
        }
        stream.synchronize()?;
        let out_raw = out_gpu.read_to_vec(num_img_tokens * self.cfg.in_channels * 2)?;
        Ok(bf16_bytes_to_f32(&out_raw))
    }
}

struct BlockWorkspace {
    total_len: usize,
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
    adaln_input: DevicePtr,
    rope_cos: DevicePtr,
    rope_sin: DevicePtr,
}

fn dispatch_block(
    cfg: &Ideogram46Config,
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    blk: &BlockView<'_>,
    ws: &BlockWorkspace,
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
            &[],
        )?;

        // 2. Attention branch: `attention_norm1(x) * (1 + scale_msa) -> QKV -> QK-RMSNorm -> 3D MRoPE -> SDPA -> o -> attention_norm2 -> x + tanh(gate_msa) * ...`
        ops.rmsnorm(
            stream,
            RmsNormArgs {
                x: ws.h_ptr,
                weight: blk.attn_norm1,
                out: ws.norm_ptr,
                rows: ws.total_len as u32,
                dim: dim as u32,
                eps: cfg.norm_eps,
            },
        )?;
        ops.adaln_modulate_bf16(
            stream,
            &AdalnModulateArgs {
                x_norm: ws.norm_ptr,
                scale: scale_msa,
                shift: None,
                mod_indices: None,
                out: ws.norm_ptr,
                tokens: ws.total_len as u32,
                dim: dim as u32,
                mod_stride: dim as u32,
            },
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
                &[],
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
            &[],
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
        ops.rmsnorm(
            stream,
            RmsNormArgs {
                x: ws.h_ptr,
                weight: blk.ffn_norm1,
                out: ws.norm_ptr,
                rows: ws.total_len as u32,
                dim: dim as u32,
                eps: cfg.norm_eps,
            },
        )?;
        ops.adaln_modulate_bf16(
            stream,
            &AdalnModulateArgs {
                x_norm: ws.norm_ptr,
                scale: scale_mlp,
                shift: None,
                mod_indices: None,
                out: ws.norm_ptr,
                tokens: ws.total_len as u32,
                dim: dim as u32,
                mod_stride: dim as u32,
            },
        )?;

        let mut off = 0usize;
        while off < ws.total_len {
            let chunk = (ws.total_len - off).min(TOKEN_CHUNK);
            let byte_off = off * dim * 2;
            let x_chunk = ws.norm_ptr.offset(byte_off);
            linear.forward(ops, stream, blk.w1, x_chunk, ws.mlp_w1_ptr, chunk, &[])?;
            linear.forward(ops, stream, blk.w3, x_chunk, ws.mlp_w3_ptr, chunk, &[])?;
            ops.swiglu_pair_bf16(
                stream,
                ws.mlp_w1_ptr,
                ws.mlp_w3_ptr,
                ws.mlp_w1_ptr,
                (chunk * inter) as u64,
            )?;
            linear.forward(ops, stream, blk.w2, ws.mlp_w1_ptr, ws.proj_ptr, chunk, &[])?;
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
        adaln_mod: LoadedLinear::load_checked(
            weights,
            &format!("{p}.adaln_modulation"),
            4 * dim,
            cfg.adanln_dim,
        )?,
        qkv: LoadedLinear::load_checked(weights, &format!("{p}.attention.qkv"), 3 * dim, dim)?,
        o_proj: LoadedLinear::load_checked(weights, &format!("{p}.attention.o"), dim, dim)?,
        w1: LoadedLinear::load_checked(weights, &format!("{p}.feed_forward.w1"), inter, dim)?,
        w2: LoadedLinear::load_checked(weights, &format!("{p}.feed_forward.w2"), dim, inter)?,
        w3: LoadedLinear::load_checked(weights, &format!("{p}.feed_forward.w3"), inter, dim)?,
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
