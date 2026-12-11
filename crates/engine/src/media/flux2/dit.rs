//! `Flux2Transformer2DModel` (MMDiT backbone for `FLUX.2-klein-4B` and `FLUX.2-klein-9B`).
//!
//! Architecture:
//! - Shared `Flux2Modulation` projections (`double_stream_modulation_{img,txt}`, `single_stream_modulation`)
//! - `num_layers` (8 on 9B, 5 on 4B) dual-stream blocks with joint 4D RoPE SDPA + SwiGLU FFN
//! - `num_single_layers` (24 on 9B, 20 on 4B) parallel single-stream blocks with zero-copy
//!   `to_qkv_mlp_proj` row slicing and fused `[attn, mlp] -> to_out`
//! - `AdaLayerNormContinuous` (`norm_out`, `[scale, shift]`) + `proj_out`
//!
//! Memory strategy on 16 GB GPUs:
//! - If all blocks fit in free VRAM with activation headroom (e.g. 4B or quantized 9B), loads
//!   100% GPU-resident with zero PCIe staging.
//! - Otherwise (e.g. 18.16 GB BF16 9B on 16 GB RTX 5080), pins as many blocks as fit in VRAM
//!   and overlaps PCIe 5.0 HtoD transfers for the remaining tail blocks via [`DoubleBufferedStaging`].

use std::path::PathBuf;

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight, MediaWeightEncoding};
use ion_kernels::ops::{
    AdalnGateAddArgs, AdalnModulateArgs, AttentionMaskMode, DenseSdpaArgs, LayerNormArgs,
    RopeTableArgs,
};
use ion_model::{Flux2TransformerConfig, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, LoadedLinear, StagingSlot, bf16_bytes_to_f32,
    estimate_staged_bytes, f32_to_bf16_bytes, load_bf16_vec_checked,
};

/// Chunk size for token-wise MLP / `to_out` passes so 2K and 4K activations stay bounded.
const MLP_TOKEN_CHUNK: usize = 4096;

/// GPU-resident or hybrid VRAM + PCIe-streamed `Flux2Transformer2DModel`.
pub struct Flux2DiT {
    cfg: Flux2TransformerConfig,
    weights: WeightIndex,
    // Global weights (always resident in VRAM, ~0.71 GB on 9B BF16).
    x_embedder: LoadedLinear,
    context_embedder: LoadedLinear,
    time_lin1: LoadedLinear,
    time_lin2: LoadedLinear,
    guidance_lin1: Option<LoadedLinear>,
    guidance_lin2: Option<LoadedLinear>,
    mod_img: LoadedLinear,
    mod_txt: LoadedLinear,
    mod_single: LoadedLinear,
    norm_out_linear: LoadedLinear,
    proj_out: LoadedLinear,
    // Blocks `0..resident_double.len()` live in VRAM; remaining double blocks stream via PCIe.
    resident_double: Vec<ResidentDoubleBlock>,
    // Blocks `0..resident_single.len()` live in VRAM; remaining single blocks stream via PCIe.
    resident_single: Vec<ResidentSingleBlock>,
    // Reusable async staging slots when any block is streamed.
    staging: Option<DoubleBufferedStaging>,
}

struct ResidentDoubleBlock {
    norm_q: GpuBuffer,
    norm_k: GpuBuffer,
    norm_added_q: GpuBuffer,
    norm_added_k: GpuBuffer,
    to_q: LoadedLinear,
    to_k: LoadedLinear,
    to_v: LoadedLinear,
    to_out: LoadedLinear,
    add_q: LoadedLinear,
    add_k: LoadedLinear,
    add_v: LoadedLinear,
    to_add_out: LoadedLinear,
    ff_in: LoadedLinear,
    ff_out: LoadedLinear,
    ff_ctx_in: LoadedLinear,
    ff_ctx_out: LoadedLinear,
}

impl ResidentDoubleBlock {
    fn as_view(&self) -> DoubleBlockView<'_> {
        DoubleBlockView {
            norm_q: self.norm_q.ptr(),
            norm_k: self.norm_k.ptr(),
            norm_added_q: self.norm_added_q.ptr(),
            norm_added_k: self.norm_added_k.ptr(),
            to_q: &self.to_q.weight,
            to_k: &self.to_k.weight,
            to_v: &self.to_v.weight,
            to_out: &self.to_out.weight,
            add_q: &self.add_q.weight,
            add_k: &self.add_k.weight,
            add_v: &self.add_v.weight,
            to_add_out: &self.to_add_out.weight,
            ff_in: &self.ff_in.weight,
            ff_out: &self.ff_out.weight,
            ff_ctx_in: &self.ff_ctx_in.weight,
            ff_ctx_out: &self.ff_ctx_out.weight,
        }
    }
}

struct StagedDoubleBlock {
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    norm_added_q: DevicePtr,
    norm_added_k: DevicePtr,
    to_q: MediaLinearWeight,
    to_k: MediaLinearWeight,
    to_v: MediaLinearWeight,
    to_out: MediaLinearWeight,
    add_q: MediaLinearWeight,
    add_k: MediaLinearWeight,
    add_v: MediaLinearWeight,
    to_add_out: MediaLinearWeight,
    ff_in: MediaLinearWeight,
    ff_out: MediaLinearWeight,
    ff_ctx_in: MediaLinearWeight,
    ff_ctx_out: MediaLinearWeight,
}

impl StagedDoubleBlock {
    fn as_view(&self) -> DoubleBlockView<'_> {
        DoubleBlockView {
            norm_q: self.norm_q,
            norm_k: self.norm_k,
            norm_added_q: self.norm_added_q,
            norm_added_k: self.norm_added_k,
            to_q: &self.to_q,
            to_k: &self.to_k,
            to_v: &self.to_v,
            to_out: &self.to_out,
            add_q: &self.add_q,
            add_k: &self.add_k,
            add_v: &self.add_v,
            to_add_out: &self.to_add_out,
            ff_in: &self.ff_in,
            ff_out: &self.ff_out,
            ff_ctx_in: &self.ff_ctx_in,
            ff_ctx_out: &self.ff_ctx_out,
        }
    }
}

struct DoubleBlockView<'a> {
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    norm_added_q: DevicePtr,
    norm_added_k: DevicePtr,
    to_q: &'a MediaLinearWeight,
    to_k: &'a MediaLinearWeight,
    to_v: &'a MediaLinearWeight,
    to_out: &'a MediaLinearWeight,
    add_q: &'a MediaLinearWeight,
    add_k: &'a MediaLinearWeight,
    add_v: &'a MediaLinearWeight,
    to_add_out: &'a MediaLinearWeight,
    ff_in: &'a MediaLinearWeight,
    ff_out: &'a MediaLinearWeight,
    ff_ctx_in: &'a MediaLinearWeight,
    ff_ctx_out: &'a MediaLinearWeight,
}

struct ResidentSingleBlock {
    norm_q: GpuBuffer,
    norm_k: GpuBuffer,
    to_qkv_mlp_proj: LoadedLinear,
    to_out: LoadedLinear,
}

impl ResidentSingleBlock {
    fn as_view(&self) -> SingleBlockView<'_> {
        SingleBlockView {
            norm_q: self.norm_q.ptr(),
            norm_k: self.norm_k.ptr(),
            to_qkv_mlp_proj: &self.to_qkv_mlp_proj.weight,
            to_out: &self.to_out.weight,
        }
    }
}

struct StagedSingleBlock {
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    to_qkv_mlp_proj: MediaLinearWeight,
    to_out: MediaLinearWeight,
}

impl StagedSingleBlock {
    fn as_view(&self) -> SingleBlockView<'_> {
        SingleBlockView {
            norm_q: self.norm_q,
            norm_k: self.norm_k,
            to_qkv_mlp_proj: &self.to_qkv_mlp_proj,
            to_out: &self.to_out,
        }
    }
}

struct SingleBlockView<'a> {
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    to_qkv_mlp_proj: &'a MediaLinearWeight,
    to_out: &'a MediaLinearWeight,
}

impl Flux2DiT {
    pub fn open(
        cfg: Flux2TransformerConfig,
        weight_paths: &[PathBuf],
        free_vram_bytes: u64,
    ) -> Result<Self> {
        validate_config(&cfg)?;
        let weights = WeightIndex::open_files(weight_paths)?;
        let inner = cfg.inner_dim();
        let mlp_h = cfg.mlp_hidden_dim();
        let out_ch = cfg.effective_out_channels();

        // Load global projections (~0.71 GB on 9B BF16).
        let x_embedder =
            LoadedLinear::load_checked(&weights, "x_embedder", inner, cfg.in_channels)?;
        let context_embedder = LoadedLinear::load_checked(
            &weights,
            "context_embedder",
            inner,
            cfg.joint_attention_dim,
        )?;
        let time_lin1 = LoadedLinear::load_checked(
            &weights,
            "time_guidance_embed.timestep_embedder.linear_1",
            inner,
            cfg.timestep_guidance_channels,
        )?;
        let time_lin2 = LoadedLinear::load_checked(
            &weights,
            "time_guidance_embed.timestep_embedder.linear_2",
            inner,
            inner,
        )?;
        let (guidance_lin1, guidance_lin2) = if cfg.guidance_embeds {
            (
                Some(LoadedLinear::load_checked(
                    &weights,
                    "time_guidance_embed.guidance_embedder.linear_1",
                    inner,
                    cfg.timestep_guidance_channels,
                )?),
                Some(LoadedLinear::load_checked(
                    &weights,
                    "time_guidance_embed.guidance_embedder.linear_2",
                    inner,
                    inner,
                )?),
            )
        } else {
            (None, None)
        };
        let mod_img = LoadedLinear::load_checked(
            &weights,
            "double_stream_modulation_img.linear",
            6 * inner,
            inner,
        )?;
        let mod_txt = LoadedLinear::load_checked(
            &weights,
            "double_stream_modulation_txt.linear",
            6 * inner,
            inner,
        )?;
        let mod_single = LoadedLinear::load_checked(
            &weights,
            "single_stream_modulation.linear",
            3 * inner,
            inner,
        )?;
        let norm_out_linear =
            LoadedLinear::load_checked(&weights, "norm_out.linear", 2 * inner, inner)?;
        let proj_out = LoadedLinear::load_checked(&weights, "proj_out", out_ch, inner)?;

        let global_bytes = x_embedder.vram_bytes()
            + context_embedder.vram_bytes()
            + time_lin1.vram_bytes()
            + time_lin2.vram_bytes()
            + guidance_lin1.as_ref().map_or(0, LoadedLinear::vram_bytes)
            + guidance_lin2.as_ref().map_or(0, LoadedLinear::vram_bytes)
            + mod_img.vram_bytes()
            + mod_txt.vram_bytes()
            + mod_single.vram_bytes()
            + norm_out_linear.vram_bytes()
            + proj_out.vram_bytes();

        // Estimate exact block byte sizes to decide full-resident vs hybrid VRAM+PCIe streaming.
        let double_block_bytes: Vec<_> = (0..cfg.num_layers)
            .map(|idx| estimate_double_block_bytes(&weights, idx) as u64)
            .collect();
        let single_block_bytes: Vec<_> = (0..cfg.num_single_layers)
            .map(|idx| estimate_single_block_bytes(&weights, idx) as u64)
            .collect();
        let double_slot_bytes = double_block_bytes.iter().copied().max().unwrap_or(0);
        let single_slot_bytes = single_block_bytes.iter().copied().max().unwrap_or(0);
        let all_double_bytes: u64 = double_block_bytes.iter().sum();
        let all_blocks_bytes = all_double_bytes + single_block_bytes.iter().sum::<u64>();

        // Leave >= 2.6 GiB for activations, SageAttention scratch, and CUDA context when fully
        // resident; if streaming is needed, also reserve space for the 2 async staging slots.
        const ACT_RESERVE_FULL: u64 = 2_600_000_000;
        let fully_fits = free_vram_bytes > global_bytes + all_blocks_bytes + ACT_RESERVE_FULL;

        let mut resident_double = Vec::new();
        let mut resident_single = Vec::new();

        if fully_fits {
            for i in 0..cfg.num_layers {
                resident_double.push(load_resident_double_block(&weights, &cfg, i)?);
            }
            for i in 0..cfg.num_single_layers {
                resident_single.push(load_resident_single_block(&weights, &cfg, i)?);
            }
        } else {
            // Check whether all double blocks fit so staging only needs single-block slots (~920 MB
            // instead of ~1.85 GB), maximizing the number of resident blocks on 16 GB GPUs.
            let single_stage_pair = 2 * single_slot_bytes;
            let double_stage_pair = 2 * double_slot_bytes.max(single_slot_bytes);
            const ACT_RESERVE_STREAM: u64 = 2_700_000_000;

            let can_pin_all_double = free_vram_bytes
                > global_bytes + all_double_bytes + single_stage_pair + ACT_RESERVE_STREAM;
            let stage_reserve = if can_pin_all_double {
                single_stage_pair
            } else {
                double_stage_pair
            };
            let mut budget =
                free_vram_bytes.saturating_sub(global_bytes + stage_reserve + ACT_RESERVE_STREAM);

            for (i, &block_bytes) in double_block_bytes.iter().enumerate() {
                if budget >= block_bytes {
                    let blk = load_resident_double_block(&weights, &cfg, i)?;
                    budget -= block_bytes;
                    resident_double.push(blk);
                } else {
                    break;
                }
            }
            if resident_double.len() == cfg.num_layers {
                for (i, &block_bytes) in single_block_bytes.iter().enumerate() {
                    if budget >= block_bytes {
                        let blk = load_resident_single_block(&weights, &cfg, i)?;
                        budget -= block_bytes;
                        resident_single.push(blk);
                    } else {
                        break;
                    }
                }
            }
        }

        let need_stream_double = resident_double.len() < cfg.num_layers;
        let need_stream_single = resident_single.len() < cfg.num_single_layers;
        let staging = if need_stream_double || need_stream_single {
            let slot_cap = if need_stream_double {
                double_slot_bytes.max(single_slot_bytes) as usize
            } else {
                single_slot_bytes as usize
            };
            Some(DoubleBufferedStaging::new(slot_cap)?)
        } else {
            None
        };

        let _ = mlp_h;
        Ok(Self {
            cfg,
            weights,
            x_embedder,
            context_embedder,
            time_lin1,
            time_lin2,
            guidance_lin1,
            guidance_lin2,
            mod_img,
            mod_txt,
            mod_single,
            norm_out_linear,
            proj_out,
            resident_double,
            resident_single,
            staging,
        })
    }

    pub fn config(&self) -> &Flux2TransformerConfig {
        &self.cfg
    }

    pub fn resident_counts(&self) -> (usize, usize) {
        (self.resident_double.len(), self.resident_single.len())
    }

    /// Runs one velocity prediction step for packed image latents `[target_tokens + ref_tokens, 128]`
    /// and text embeddings `[txt_len, joint_attention_dim]`, returning `[target_tokens, out_channels]` F32.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img_latents_bf16: &[u8],
        img_len: usize,
        target_tokens: usize,
        txt_embeds_bf16: &[u8],
        txt_len: usize,
        timestep_1000: f32,
        guidance_scale: f32,
        rope_cos_gpu: DevicePtr,
        rope_sin_gpu: DevicePtr,
    ) -> Result<Vec<f32>> {
        let inner = self.cfg.inner_dim();
        let mlp_h = self.cfg.mlp_hidden_dim();
        let out_ch = self.cfg.effective_out_channels();
        let total_len = txt_len + img_len;
        let txt_bytes = txt_len * inner * 2;
        let mod_stride = inner * 2;

        // 1. Timestep (+ optional guidance) embedding -> shared modulation vectors.
        let t_sin = sinusoidal_timestep_embed(timestep_1000, self.cfg.timestep_guidance_channels);
        let t_sin_gpu = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&t_sin))?;
        let t_mid = GpuBuffer::alloc(inner * 2)?;
        let temb = GpuBuffer::alloc(inner * 2)?;
        let temb_silu = GpuBuffer::alloc(inner * 2)?;

        let mod_img_buf = GpuBuffer::alloc(6 * inner * 2)?;
        let mod_txt_buf = GpuBuffer::alloc(6 * inner * 2)?;
        let mod_single_buf = GpuBuffer::alloc(3 * inner * 2)?;
        let mod_out_buf = GpuBuffer::alloc(2 * inner * 2)?;

        unsafe {
            linear.forward(
                ops,
                stream,
                &self.time_lin1.weight,
                t_sin_gpu.ptr(),
                t_mid.ptr(),
                1,
                &[],
            )?;
            ops.silu_bf16(stream, t_mid.ptr(), t_mid.ptr(), inner as u64)?;
            linear.forward(
                ops,
                stream,
                &self.time_lin2.weight,
                t_mid.ptr(),
                temb.ptr(),
                1,
                &[],
            )?;

            if let (Some(g1), Some(g2)) = (&self.guidance_lin1, &self.guidance_lin2) {
                let g_sin = sinusoidal_timestep_embed(
                    guidance_scale * 1000.0,
                    self.cfg.timestep_guidance_channels,
                );
                let g_sin_gpu = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&g_sin))?;
                let g_out = GpuBuffer::alloc(inner * 2)?;
                linear.forward(
                    ops,
                    stream,
                    &g1.weight,
                    g_sin_gpu.ptr(),
                    t_mid.ptr(),
                    1,
                    &[],
                )?;
                ops.silu_bf16(stream, t_mid.ptr(), t_mid.ptr(), inner as u64)?;
                linear.forward(ops, stream, &g2.weight, t_mid.ptr(), g_out.ptr(), 1, &[])?;
                ops.add_inplace(stream, temb.ptr(), g_out.ptr(), inner as u32)?;
                stream.synchronize()?;
            }

            ops.silu_bf16(stream, temb.ptr(), temb_silu.ptr(), inner as u64)?;
            linear.forward(
                ops,
                stream,
                &self.mod_img.weight,
                temb_silu.ptr(),
                mod_img_buf.ptr(),
                1,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &self.mod_txt.weight,
                temb_silu.ptr(),
                mod_txt_buf.ptr(),
                1,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &self.mod_single.weight,
                temb_silu.ptr(),
                mod_single_buf.ptr(),
                1,
                &[],
            )?;
            linear.forward(
                ops,
                stream,
                &self.norm_out_linear.weight,
                temb_silu.ptr(),
                mod_out_buf.ptr(),
                1,
                &[],
            )?;
        }

        // Unpack modulation pointers:
        // - Flux2Modulation: `(shift, scale, gate)` per set
        // - AdaLayerNormContinuous (`norm_out`): `(scale, shift)`
        let img_shift1 = mod_img_buf.ptr();
        let img_scale1 = mod_img_buf.ptr().offset(mod_stride);
        let img_gate1 = mod_img_buf.ptr().offset(2 * mod_stride);
        let img_shift2 = mod_img_buf.ptr().offset(3 * mod_stride);
        let img_scale2 = mod_img_buf.ptr().offset(4 * mod_stride);
        let img_gate2 = mod_img_buf.ptr().offset(5 * mod_stride);

        let txt_shift1 = mod_txt_buf.ptr();
        let txt_scale1 = mod_txt_buf.ptr().offset(mod_stride);
        let txt_gate1 = mod_txt_buf.ptr().offset(2 * mod_stride);
        let txt_shift2 = mod_txt_buf.ptr().offset(3 * mod_stride);
        let txt_scale2 = mod_txt_buf.ptr().offset(4 * mod_stride);
        let txt_gate2 = mod_txt_buf.ptr().offset(5 * mod_stride);

        let single_shift = mod_single_buf.ptr();
        let single_scale = mod_single_buf.ptr().offset(mod_stride);
        let single_gate = mod_single_buf.ptr().offset(2 * mod_stride);

        let out_scale = mod_out_buf.ptr();
        let out_shift = mod_out_buf.ptr().offset(mod_stride);

        // 2. Embed text directly into `joint[0..txt_len]` and image into `joint[txt_len..total_len]`
        //    so transitioning from double-stream to single-stream requires zero copy.
        let joint = GpuBuffer::alloc(total_len * inner * 2)?;
        let txt_ptr = joint.ptr();
        let img_ptr = joint.ptr().offset(txt_bytes);
        {
            let x_in = GpuBuffer::from_bytes(img_latents_bf16)?;
            let c_in = GpuBuffer::from_bytes(txt_embeds_bf16)?;
            unsafe {
                linear.forward(
                    ops,
                    stream,
                    &self.context_embedder.weight,
                    c_in.ptr(),
                    txt_ptr,
                    txt_len,
                    &[],
                )?;
                linear.forward(
                    ops,
                    stream,
                    &self.x_embedder.weight,
                    x_in.ptr(),
                    img_ptr,
                    img_len,
                    &[],
                )?;
            }
            stream.synchronize()?;
        }

        // Shared activation buffers reused across all 32 blocks.
        let norm_joint = GpuBuffer::alloc(total_len * inner * 2)?;
        let q_joint = GpuBuffer::alloc(total_len * inner * 2)?;
        let k_joint = GpuBuffer::alloc(total_len * inner * 2)?;
        let v_joint = GpuBuffer::alloc(total_len * inner * 2)?;
        let attn_joint = GpuBuffer::alloc(total_len * inner * 2)?;
        let proj_buf = GpuBuffer::alloc(total_len * inner * 2)?;

        let chunk_max = total_len.min(MLP_TOKEN_CHUNK);
        let mlp_gu_buf = GpuBuffer::alloc(chunk_max * (2 * mlp_h) * 2)?;
        let mlp_act_buf = GpuBuffer::alloc(chunk_max * mlp_h * 2)?;
        let cat_buf = GpuBuffer::alloc(chunk_max * (inner + mlp_h) * 2)?;

        let ws = ForwardWorkspace {
            txt_len,
            img_len,
            total_len,
            txt_ptr,
            img_ptr,
            norm_joint: norm_joint.ptr(),
            q_joint: q_joint.ptr(),
            k_joint: k_joint.ptr(),
            v_joint: v_joint.ptr(),
            attn_joint: attn_joint.ptr(),
            proj_buf: proj_buf.ptr(),
            mlp_gu_buf: mlp_gu_buf.ptr(),
            mlp_act_buf: mlp_act_buf.ptr(),
            cat_buf: cat_buf.ptr(),
            rope_cos: rope_cos_gpu,
            rope_sin: rope_sin_gpu,
        };
        let d_mods = DoubleMods {
            img_shift1,
            img_scale1,
            img_gate1,
            img_shift2,
            img_scale2,
            img_gate2,
            txt_shift1,
            txt_scale1,
            txt_gate1,
            txt_shift2,
            txt_scale2,
            txt_gate2,
        };

        // 3. Double-stream blocks (resident first, then async PCIe-streamed tail if any).
        let res_d_count = self.resident_double.len();
        for blk in &self.resident_double {
            dispatch_double_block(&self.cfg, ops, linear, stream, &blk.as_view(), &ws, &d_mods)?;
        }
        if res_d_count < self.cfg.num_layers {
            let staging = self
                .staging
                .as_mut()
                .expect("staging allocated for streamed blocks");
            let mut cur_blk = {
                let slot = staging.begin_pack(0)?;
                let b = stage_double_block(&self.weights, &self.cfg, slot, res_d_count)?;
                staging.commit_copy(0)?;
                b
            };
            for idx in res_d_count..self.cfg.num_layers {
                let step = idx - res_d_count;
                let cur_slot = step & 1;
                staging.begin_compute(cur_slot, stream)?;
                dispatch_double_block(
                    &self.cfg,
                    ops,
                    linear,
                    stream,
                    &cur_blk.as_view(),
                    &ws,
                    &d_mods,
                )?;
                staging.end_compute(cur_slot, stream)?;

                if idx + 1 < self.cfg.num_layers {
                    let next_slot = cur_slot ^ 1;
                    let slot = staging.begin_pack(next_slot)?;
                    let nb = stage_double_block(&self.weights, &self.cfg, slot, idx + 1)?;
                    staging.commit_copy(next_slot)?;
                    cur_blk = nb;
                }
            }
            staging.finish(stream)?;
        }

        // 4. Single-stream blocks (resident first, then async PCIe-streamed tail if any).
        let res_s_count = self.resident_single.len();
        for blk in &self.resident_single {
            dispatch_single_block(
                &self.cfg,
                ops,
                linear,
                stream,
                &blk.as_view(),
                &ws,
                single_shift,
                single_scale,
                single_gate,
            )?;
        }
        if res_s_count < self.cfg.num_single_layers {
            let staging = self
                .staging
                .as_mut()
                .expect("staging allocated for streamed blocks");
            let mut cur_blk = {
                let slot = staging.begin_pack(0)?;
                let b = stage_single_block(&self.weights, &self.cfg, slot, res_s_count)?;
                staging.commit_copy(0)?;
                b
            };
            for idx in res_s_count..self.cfg.num_single_layers {
                let step = idx - res_s_count;
                let cur_slot = step & 1;
                staging.begin_compute(cur_slot, stream)?;
                dispatch_single_block(
                    &self.cfg,
                    ops,
                    linear,
                    stream,
                    &cur_blk.as_view(),
                    &ws,
                    single_shift,
                    single_scale,
                    single_gate,
                )?;
                staging.end_compute(cur_slot, stream)?;

                if idx + 1 < self.cfg.num_single_layers {
                    let next_slot = cur_slot ^ 1;
                    let slot = staging.begin_pack(next_slot)?;
                    let nb = stage_single_block(&self.weights, &self.cfg, slot, idx + 1)?;
                    staging.commit_copy(next_slot)?;
                    cur_blk = nb;
                }
            }
            staging.finish(stream)?;
        }

        // 5. Final AdaLayerNormContinuous (`scale, shift`) + `proj_out` on target tokens only.
        let out_gpu = GpuBuffer::alloc(target_tokens * out_ch * 2)?;
        unsafe {
            ops.layernorm_bf16(
                stream,
                &LayerNormArgs {
                    x: img_ptr,
                    weight: None,
                    bias: None,
                    out: norm_joint.ptr(),
                    rows: target_tokens as u32,
                    dim: inner as u32,
                    eps: self.cfg.eps,
                },
            )?;
            ops.adaln_modulate_bf16(
                stream,
                &AdalnModulateArgs {
                    x_norm: norm_joint.ptr(),
                    scale: out_scale,
                    shift: Some(out_shift),
                    mod_indices: None,
                    out: norm_joint.ptr(),
                    tokens: target_tokens as u32,
                    dim: inner as u32,
                    mod_stride: inner as u32,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &self.proj_out.weight,
                norm_joint.ptr(),
                out_gpu.ptr(),
                target_tokens,
                &[],
            )?;
        }
        stream.synchronize()?;
        let out_raw = out_gpu.read_to_vec(target_tokens * out_ch * 2)?;
        Ok(bf16_bytes_to_f32(&out_raw))
    }
}

struct ForwardWorkspace {
    txt_len: usize,
    img_len: usize,
    total_len: usize,
    txt_ptr: DevicePtr,
    img_ptr: DevicePtr,
    norm_joint: DevicePtr,
    q_joint: DevicePtr,
    k_joint: DevicePtr,
    v_joint: DevicePtr,
    attn_joint: DevicePtr,
    proj_buf: DevicePtr,
    mlp_gu_buf: DevicePtr,
    mlp_act_buf: DevicePtr,
    cat_buf: DevicePtr,
    rope_cos: DevicePtr,
    rope_sin: DevicePtr,
}

struct DoubleMods {
    img_shift1: DevicePtr,
    img_scale1: DevicePtr,
    img_gate1: DevicePtr,
    img_shift2: DevicePtr,
    img_scale2: DevicePtr,
    img_gate2: DevicePtr,
    txt_shift1: DevicePtr,
    txt_scale1: DevicePtr,
    txt_gate1: DevicePtr,
    txt_shift2: DevicePtr,
    txt_scale2: DevicePtr,
    txt_gate2: DevicePtr,
}

#[allow(clippy::too_many_arguments)]
fn dispatch_double_block(
    cfg: &Flux2TransformerConfig,
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    blk: &DoubleBlockView<'_>,
    ws: &ForwardWorkspace,
    mods: &DoubleMods,
) -> Result<()> {
    let inner = cfg.inner_dim();
    let mlp_h = cfg.mlp_hidden_dim();
    let heads = cfg.num_attention_heads as u32;
    let hd = cfg.attention_head_dim as u32;
    let scale = 1.0 / (cfg.attention_head_dim as f32).sqrt();
    let txt_bytes = ws.txt_len * inner * 2;
    let norm_txt = ws.norm_joint;
    let norm_img = ws.norm_joint.offset(txt_bytes);
    let q_img = ws.q_joint.offset(txt_bytes);
    let k_img = ws.k_joint.offset(txt_bytes);
    let v_img = ws.v_joint.offset(txt_bytes);
    let attn_img = ws.attn_joint.offset(txt_bytes);

    unsafe {
        // 1. Attention modulation + QKV + QK-RMSNorm for text (`0..txt_len`) and image (`txt_len..`).
        ops.layernorm_bf16(
            stream,
            &LayerNormArgs {
                x: ws.txt_ptr,
                weight: None,
                bias: None,
                out: norm_txt,
                rows: ws.txt_len as u32,
                dim: inner as u32,
                eps: cfg.eps,
            },
        )?;
        ops.adaln_modulate_bf16(
            stream,
            &AdalnModulateArgs {
                x_norm: norm_txt,
                scale: mods.txt_scale1,
                shift: Some(mods.txt_shift1),
                mod_indices: None,
                out: norm_txt,
                tokens: ws.txt_len as u32,
                dim: inner as u32,
                mod_stride: inner as u32,
            },
        )?;
        linear.forward(
            ops,
            stream,
            blk.add_q,
            norm_txt,
            ws.q_joint,
            ws.txt_len,
            &[],
        )?;
        linear.forward(
            ops,
            stream,
            blk.add_k,
            norm_txt,
            ws.k_joint,
            ws.txt_len,
            &[],
        )?;
        linear.forward(
            ops,
            stream,
            blk.add_v,
            norm_txt,
            ws.v_joint,
            ws.txt_len,
            &[],
        )?;
        ops.head_rmsnorm_bf16(
            stream,
            ws.q_joint,
            Some(blk.norm_added_q),
            ws.txt_len as u32,
            heads,
            hd,
            cfg.eps,
        )?;
        ops.head_rmsnorm_bf16(
            stream,
            ws.k_joint,
            Some(blk.norm_added_k),
            ws.txt_len as u32,
            heads,
            hd,
            cfg.eps,
        )?;

        ops.layernorm_bf16(
            stream,
            &LayerNormArgs {
                x: ws.img_ptr,
                weight: None,
                bias: None,
                out: norm_img,
                rows: ws.img_len as u32,
                dim: inner as u32,
                eps: cfg.eps,
            },
        )?;
        ops.adaln_modulate_bf16(
            stream,
            &AdalnModulateArgs {
                x_norm: norm_img,
                scale: mods.img_scale1,
                shift: Some(mods.img_shift1),
                mod_indices: None,
                out: norm_img,
                tokens: ws.img_len as u32,
                dim: inner as u32,
                mod_stride: inner as u32,
            },
        )?;
        linear.forward(ops, stream, blk.to_q, norm_img, q_img, ws.img_len, &[])?;
        linear.forward(ops, stream, blk.to_k, norm_img, k_img, ws.img_len, &[])?;
        linear.forward(ops, stream, blk.to_v, norm_img, v_img, ws.img_len, &[])?;
        ops.head_rmsnorm_bf16(
            stream,
            q_img,
            Some(blk.norm_q),
            ws.img_len as u32,
            heads,
            hd,
            cfg.eps,
        )?;
        ops.head_rmsnorm_bf16(
            stream,
            k_img,
            Some(blk.norm_k),
            ws.img_len as u32,
            heads,
            hd,
            cfg.eps,
        )?;

        // 2. Joint 4D interleaved RoPE + joint bidirectional SDPA (FP8 SageAttention2 on Blackwell).
        ops.rope_table_bf16(
            stream,
            &RopeTableArgs {
                x: ws.q_joint,
                cos_table: ws.rope_cos,
                sin_table: ws.rope_sin,
                tokens: ws.total_len as u32,
                heads,
                head_dim: hd,
                rot_half: hd / 2,
                interleaved: true,
            },
        )?;
        ops.rope_table_bf16(
            stream,
            &RopeTableArgs {
                x: ws.k_joint,
                cos_table: ws.rope_cos,
                sin_table: ws.rope_sin,
                tokens: ws.total_len as u32,
                heads,
                head_dim: hd,
                rot_half: hd / 2,
                interleaved: true,
            },
        )?;
        ops.dense_sdpa_bf16(
            stream,
            &DenseSdpaArgs {
                q: ws.q_joint,
                k: ws.k_joint,
                v: ws.v_joint,
                out: ws.attn_joint,
                q_len: ws.total_len as u32,
                kv_len: ws.total_len as u32,
                q_heads: heads,
                kv_heads: heads,
                head_dim: hd,
                scale,
                mask: AttentionMaskMode::Bidirectional,
            },
        )?;

        // 3. Separate output projections + linear-gated residuals.
        linear.forward(
            ops,
            stream,
            blk.to_add_out,
            ws.attn_joint,
            ws.proj_buf,
            ws.txt_len,
            &[],
        )?;
        ops.adaln_gate_add_bf16(
            stream,
            &AdalnGateAddArgs {
                residual: ws.txt_ptr,
                sublayer: ws.proj_buf,
                gate: mods.txt_gate1,
                mod_indices: None,
                tokens: ws.txt_len as u32,
                dim: inner as u32,
                mod_stride: inner as u32,
                use_tanh: false,
            },
        )?;

        linear.forward(
            ops,
            stream,
            blk.to_out,
            attn_img,
            ws.proj_buf,
            ws.img_len,
            &[],
        )?;
        ops.adaln_gate_add_bf16(
            stream,
            &AdalnGateAddArgs {
                residual: ws.img_ptr,
                sublayer: ws.proj_buf,
                gate: mods.img_gate1,
                mod_indices: None,
                tokens: ws.img_len as u32,
                dim: inner as u32,
                mod_stride: inner as u32,
                use_tanh: false,
            },
        )?;

        // 4. Text SwiGLU FFN (`ff_context`).
        ops.layernorm_bf16(
            stream,
            &LayerNormArgs {
                x: ws.txt_ptr,
                weight: None,
                bias: None,
                out: norm_txt,
                rows: ws.txt_len as u32,
                dim: inner as u32,
                eps: cfg.eps,
            },
        )?;
        ops.adaln_modulate_bf16(
            stream,
            &AdalnModulateArgs {
                x_norm: norm_txt,
                scale: mods.txt_scale2,
                shift: Some(mods.txt_shift2),
                mod_indices: None,
                out: norm_txt,
                tokens: ws.txt_len as u32,
                dim: inner as u32,
                mod_stride: inner as u32,
            },
        )?;
        linear.forward(
            ops,
            stream,
            blk.ff_ctx_in,
            norm_txt,
            ws.mlp_gu_buf,
            ws.txt_len,
            &[],
        )?;
        ops.swiglu_fused_bf16(
            stream,
            ws.mlp_gu_buf,
            ws.mlp_act_buf,
            ws.txt_len as u32,
            mlp_h as u32,
            true,
        )?;
        linear.forward(
            ops,
            stream,
            blk.ff_ctx_out,
            ws.mlp_act_buf,
            ws.proj_buf,
            ws.txt_len,
            &[],
        )?;
        ops.adaln_gate_add_bf16(
            stream,
            &AdalnGateAddArgs {
                residual: ws.txt_ptr,
                sublayer: ws.proj_buf,
                gate: mods.txt_gate2,
                mod_indices: None,
                tokens: ws.txt_len as u32,
                dim: inner as u32,
                mod_stride: inner as u32,
                use_tanh: false,
            },
        )?;

        // 5. Image SwiGLU FFN (`ff`), chunked by `MLP_TOKEN_CHUNK` for bounded 2K/4K VRAM.
        ops.layernorm_bf16(
            stream,
            &LayerNormArgs {
                x: ws.img_ptr,
                weight: None,
                bias: None,
                out: norm_img,
                rows: ws.img_len as u32,
                dim: inner as u32,
                eps: cfg.eps,
            },
        )?;
        ops.adaln_modulate_bf16(
            stream,
            &AdalnModulateArgs {
                x_norm: norm_img,
                scale: mods.img_scale2,
                shift: Some(mods.img_shift2),
                mod_indices: None,
                out: norm_img,
                tokens: ws.img_len as u32,
                dim: inner as u32,
                mod_stride: inner as u32,
            },
        )?;
        let mut off = 0usize;
        while off < ws.img_len {
            let chunk = (ws.img_len - off).min(MLP_TOKEN_CHUNK);
            let byte_off = off * inner * 2;
            linear.forward(
                ops,
                stream,
                blk.ff_in,
                norm_img.offset(byte_off),
                ws.mlp_gu_buf,
                chunk,
                &[],
            )?;
            ops.swiglu_fused_bf16(
                stream,
                ws.mlp_gu_buf,
                ws.mlp_act_buf,
                chunk as u32,
                mlp_h as u32,
                true,
            )?;
            linear.forward(
                ops,
                stream,
                blk.ff_out,
                ws.mlp_act_buf,
                ws.proj_buf,
                chunk,
                &[],
            )?;
            ops.adaln_gate_add_bf16(
                stream,
                &AdalnGateAddArgs {
                    residual: ws.img_ptr.offset(byte_off),
                    sublayer: ws.proj_buf,
                    gate: mods.img_gate2,
                    mod_indices: None,
                    tokens: chunk as u32,
                    dim: inner as u32,
                    mod_stride: inner as u32,
                    use_tanh: false,
                },
            )?;
            off += chunk;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_single_block(
    cfg: &Flux2TransformerConfig,
    ops: &KernelOps,
    linear: &MediaLinearRunner,
    stream: &Stream,
    blk: &SingleBlockView<'_>,
    ws: &ForwardWorkspace,
    shift: DevicePtr,
    scale_mod: DevicePtr,
    gate: DevicePtr,
) -> Result<()> {
    let inner = cfg.inner_dim();
    let mlp_h = cfg.mlp_hidden_dim();
    let heads = cfg.num_attention_heads as u32;
    let hd = cfg.attention_head_dim as u32;
    let attn_scale = 1.0 / (cfg.attention_head_dim as f32).sqrt();

    // Zero-copy row slices of `to_qkv_mlp_proj [3*inner + 2*mlp_h, inner]`.
    let (w_q, w_k, w_v, w_mlp_in) = slice_qkv_mlp_weight(blk.to_qkv_mlp_proj, inner, mlp_h)?;

    unsafe {
        ops.layernorm_bf16(
            stream,
            &LayerNormArgs {
                x: ws.txt_ptr,
                weight: None,
                bias: None,
                out: ws.norm_joint,
                rows: ws.total_len as u32,
                dim: inner as u32,
                eps: cfg.eps,
            },
        )?;
        ops.adaln_modulate_bf16(
            stream,
            &AdalnModulateArgs {
                x_norm: ws.norm_joint,
                scale: scale_mod,
                shift: Some(shift),
                mod_indices: None,
                out: ws.norm_joint,
                tokens: ws.total_len as u32,
                dim: inner as u32,
                mod_stride: inner as u32,
            },
        )?;

        linear.forward(
            ops,
            stream,
            &w_q,
            ws.norm_joint,
            ws.q_joint,
            ws.total_len,
            &[],
        )?;
        linear.forward(
            ops,
            stream,
            &w_k,
            ws.norm_joint,
            ws.k_joint,
            ws.total_len,
            &[],
        )?;
        linear.forward(
            ops,
            stream,
            &w_v,
            ws.norm_joint,
            ws.v_joint,
            ws.total_len,
            &[],
        )?;

        ops.head_rmsnorm_bf16(
            stream,
            ws.q_joint,
            Some(blk.norm_q),
            ws.total_len as u32,
            heads,
            hd,
            cfg.eps,
        )?;
        ops.head_rmsnorm_bf16(
            stream,
            ws.k_joint,
            Some(blk.norm_k),
            ws.total_len as u32,
            heads,
            hd,
            cfg.eps,
        )?;
        ops.rope_table_bf16(
            stream,
            &RopeTableArgs {
                x: ws.q_joint,
                cos_table: ws.rope_cos,
                sin_table: ws.rope_sin,
                tokens: ws.total_len as u32,
                heads,
                head_dim: hd,
                rot_half: hd / 2,
                interleaved: true,
            },
        )?;
        ops.rope_table_bf16(
            stream,
            &RopeTableArgs {
                x: ws.k_joint,
                cos_table: ws.rope_cos,
                sin_table: ws.rope_sin,
                tokens: ws.total_len as u32,
                heads,
                head_dim: hd,
                rot_half: hd / 2,
                interleaved: true,
            },
        )?;
        ops.dense_sdpa_bf16(
            stream,
            &DenseSdpaArgs {
                q: ws.q_joint,
                k: ws.k_joint,
                v: ws.v_joint,
                out: ws.attn_joint,
                q_len: ws.total_len as u32,
                kv_len: ws.total_len as u32,
                q_heads: heads,
                kv_heads: heads,
                head_dim: hd,
                scale: attn_scale,
                mask: AttentionMaskMode::Bidirectional,
            },
        )?;

        // Chunked parallel MLP + concat([attn, mlp]) + `to_out` + linear-gated residual.
        let mut off = 0usize;
        while off < ws.total_len {
            let chunk = (ws.total_len - off).min(MLP_TOKEN_CHUNK);
            let byte_off = off * inner * 2;
            linear.forward(
                ops,
                stream,
                &w_mlp_in,
                ws.norm_joint.offset(byte_off),
                ws.mlp_gu_buf,
                chunk,
                &[],
            )?;
            ops.swiglu_fused_bf16(
                stream,
                ws.mlp_gu_buf,
                ws.mlp_act_buf,
                chunk as u32,
                mlp_h as u32,
                true,
            )?;
            ops.concat_cols_bf16(
                stream,
                ws.attn_joint.offset(byte_off),
                ws.mlp_act_buf,
                ws.cat_buf,
                chunk as u32,
                inner as u32,
                mlp_h as u32,
            )?;
            linear.forward(ops, stream, blk.to_out, ws.cat_buf, ws.proj_buf, chunk, &[])?;
            ops.adaln_gate_add_bf16(
                stream,
                &AdalnGateAddArgs {
                    residual: ws.txt_ptr.offset(byte_off),
                    sublayer: ws.proj_buf,
                    gate,
                    mod_indices: None,
                    tokens: chunk as u32,
                    dim: inner as u32,
                    mod_stride: inner as u32,
                    use_tanh: false,
                },
            )?;
            off += chunk;
        }
    }
    Ok(())
}

/// Zero-copy row slicing of fused `to_qkv_mlp_proj [3 * inner + 2 * mlp_h, inner]` into
/// contiguous `(W_q, W_k, W_v, W_mlp_in)` views for BF16/FP8-tensorwise dense rows.
fn slice_qkv_mlp_weight(
    w: &MediaLinearWeight,
    inner: usize,
    mlp_h: usize,
) -> Result<(
    MediaLinearWeight,
    MediaLinearWeight,
    MediaLinearWeight,
    MediaLinearWeight,
)> {
    let row_bytes = match w.encoding {
        MediaWeightEncoding::Bf16 | MediaWeightEncoding::Fp16 => inner * 2,
        MediaWeightEncoding::Fp8Tensorwise { .. } => inner,
        other => {
            return Err(EngineError::InvalidWeight {
                name: "single_transformer_blocks.attn.to_qkv_mlp_proj".into(),
                detail: format!(
                    "unsupported encoding {other:?} for fused single-block QKV+MLP slicing"
                ),
            });
        }
    };
    let mk = |row_start: usize, out_rows: usize| MediaLinearWeight {
        out_features: out_rows,
        in_features: inner,
        data: w.data.offset(row_start * row_bytes),
        bias_bf16: w.bias_bf16.map(|b| b.offset(row_start * 2)),
        bias_f32: w.bias_f32.map(|b| b.offset(row_start * 4)),
        encoding: w.encoding,
    };
    Ok((
        mk(0, inner),
        mk(inner, inner),
        mk(2 * inner, inner),
        mk(3 * inner, 2 * mlp_h),
    ))
}

fn validate_config(cfg: &Flux2TransformerConfig) -> Result<()> {
    let rope_sum: usize = cfg
        .axes_dims_rope
        .iter()
        .try_fold(0usize, |acc, &d| acc.checked_add(d))
        .ok_or_else(|| EngineError::InvalidWeight {
            name: "transformer/config.json".into(),
            detail: "axes_dims_rope sum overflow".into(),
        })?;
    if rope_sum != cfg.attention_head_dim || cfg.axes_dims_rope.iter().any(|&d| d % 2 != 0) {
        return Err(EngineError::InvalidWeight {
            name: "transformer/config.json".into(),
            detail: format!(
                "axes_dims_rope {:?} must be even and sum to attention_head_dim {}",
                cfg.axes_dims_rope, cfg.attention_head_dim
            ),
        });
    }
    if cfg.patch_size != 1 {
        return Err(EngineError::InvalidWeight {
            name: "transformer/config.json".into(),
            detail: format!(
                "unsupported FLUX.2 transformer patch_size {} (expected 1)",
                cfg.patch_size
            ),
        });
    }
    Ok(())
}

fn load_resident_double_block(
    weights: &WeightIndex,
    cfg: &Flux2TransformerConfig,
    idx: usize,
) -> Result<ResidentDoubleBlock> {
    let inner = cfg.inner_dim();
    let mlp_h = cfg.mlp_hidden_dim();
    let hd = cfg.attention_head_dim;
    let p = format!("transformer_blocks.{idx}");
    Ok(ResidentDoubleBlock {
        norm_q: load_bf16_vec_checked(weights, &format!("{p}.attn.norm_q.weight"), hd)?,
        norm_k: load_bf16_vec_checked(weights, &format!("{p}.attn.norm_k.weight"), hd)?,
        norm_added_q: load_bf16_vec_checked(weights, &format!("{p}.attn.norm_added_q.weight"), hd)?,
        norm_added_k: load_bf16_vec_checked(weights, &format!("{p}.attn.norm_added_k.weight"), hd)?,
        to_q: LoadedLinear::load_checked(weights, &format!("{p}.attn.to_q"), inner, inner)?,
        to_k: LoadedLinear::load_checked(weights, &format!("{p}.attn.to_k"), inner, inner)?,
        to_v: LoadedLinear::load_checked(weights, &format!("{p}.attn.to_v"), inner, inner)?,
        to_out: LoadedLinear::load_checked(weights, &format!("{p}.attn.to_out.0"), inner, inner)?,
        add_q: LoadedLinear::load_checked(weights, &format!("{p}.attn.add_q_proj"), inner, inner)?,
        add_k: LoadedLinear::load_checked(weights, &format!("{p}.attn.add_k_proj"), inner, inner)?,
        add_v: LoadedLinear::load_checked(weights, &format!("{p}.attn.add_v_proj"), inner, inner)?,
        to_add_out: LoadedLinear::load_checked(
            weights,
            &format!("{p}.attn.to_add_out"),
            inner,
            inner,
        )?,
        ff_in: LoadedLinear::load_checked(weights, &format!("{p}.ff.linear_in"), 2 * mlp_h, inner)?,
        ff_out: LoadedLinear::load_checked(weights, &format!("{p}.ff.linear_out"), inner, mlp_h)?,
        ff_ctx_in: LoadedLinear::load_checked(
            weights,
            &format!("{p}.ff_context.linear_in"),
            2 * mlp_h,
            inner,
        )?,
        ff_ctx_out: LoadedLinear::load_checked(
            weights,
            &format!("{p}.ff_context.linear_out"),
            inner,
            mlp_h,
        )?,
    })
}

fn load_resident_single_block(
    weights: &WeightIndex,
    cfg: &Flux2TransformerConfig,
    idx: usize,
) -> Result<ResidentSingleBlock> {
    let inner = cfg.inner_dim();
    let mlp_h = cfg.mlp_hidden_dim();
    let hd = cfg.attention_head_dim;
    let p = format!("single_transformer_blocks.{idx}");
    Ok(ResidentSingleBlock {
        norm_q: load_bf16_vec_checked(weights, &format!("{p}.attn.norm_q.weight"), hd)?,
        norm_k: load_bf16_vec_checked(weights, &format!("{p}.attn.norm_k.weight"), hd)?,
        to_qkv_mlp_proj: LoadedLinear::load_checked(
            weights,
            &format!("{p}.attn.to_qkv_mlp_proj"),
            3 * inner + 2 * mlp_h,
            inner,
        )?,
        to_out: LoadedLinear::load_checked(
            weights,
            &format!("{p}.attn.to_out"),
            inner,
            inner + mlp_h,
        )?,
    })
}

fn estimate_double_block_bytes(weights: &WeightIndex, idx: usize) -> usize {
    let p = format!("transformer_blocks.{idx}");
    let linears = vec![
        format!("{p}.attn.to_q"),
        format!("{p}.attn.to_k"),
        format!("{p}.attn.to_v"),
        format!("{p}.attn.to_out.0"),
        format!("{p}.attn.add_q_proj"),
        format!("{p}.attn.add_k_proj"),
        format!("{p}.attn.add_v_proj"),
        format!("{p}.attn.to_add_out"),
        format!("{p}.ff.linear_in"),
        format!("{p}.ff.linear_out"),
        format!("{p}.ff_context.linear_in"),
        format!("{p}.ff_context.linear_out"),
    ];
    let extras = vec![
        format!("{p}.attn.norm_q.weight"),
        format!("{p}.attn.norm_k.weight"),
        format!("{p}.attn.norm_added_q.weight"),
        format!("{p}.attn.norm_added_k.weight"),
    ];
    estimate_staged_bytes(weights, &linears, &extras)
}

fn estimate_single_block_bytes(weights: &WeightIndex, idx: usize) -> usize {
    let p = format!("single_transformer_blocks.{idx}");
    let linears = vec![
        format!("{p}.attn.to_qkv_mlp_proj"),
        format!("{p}.attn.to_out"),
    ];
    let extras = vec![
        format!("{p}.attn.norm_q.weight"),
        format!("{p}.attn.norm_k.weight"),
    ];
    estimate_staged_bytes(weights, &linears, &extras)
}

fn stage_double_block(
    weights: &WeightIndex,
    cfg: &Flux2TransformerConfig,
    slot: &mut StagingSlot,
    idx: usize,
) -> Result<StagedDoubleBlock> {
    let inner = cfg.inner_dim();
    let mlp_h = cfg.mlp_hidden_dim();
    let hd = cfg.attention_head_dim;
    let p = format!("transformer_blocks.{idx}");
    Ok(StagedDoubleBlock {
        norm_q: slot.stage_bf16_vec_checked(weights, &format!("{p}.attn.norm_q.weight"), hd)?,
        norm_k: slot.stage_bf16_vec_checked(weights, &format!("{p}.attn.norm_k.weight"), hd)?,
        norm_added_q: slot.stage_bf16_vec_checked(
            weights,
            &format!("{p}.attn.norm_added_q.weight"),
            hd,
        )?,
        norm_added_k: slot.stage_bf16_vec_checked(
            weights,
            &format!("{p}.attn.norm_added_k.weight"),
            hd,
        )?,
        to_q: slot.stage_linear_checked(weights, &format!("{p}.attn.to_q"), inner, inner)?,
        to_k: slot.stage_linear_checked(weights, &format!("{p}.attn.to_k"), inner, inner)?,
        to_v: slot.stage_linear_checked(weights, &format!("{p}.attn.to_v"), inner, inner)?,
        to_out: slot.stage_linear_checked(weights, &format!("{p}.attn.to_out.0"), inner, inner)?,
        add_q: slot.stage_linear_checked(weights, &format!("{p}.attn.add_q_proj"), inner, inner)?,
        add_k: slot.stage_linear_checked(weights, &format!("{p}.attn.add_k_proj"), inner, inner)?,
        add_v: slot.stage_linear_checked(weights, &format!("{p}.attn.add_v_proj"), inner, inner)?,
        to_add_out: slot.stage_linear_checked(
            weights,
            &format!("{p}.attn.to_add_out"),
            inner,
            inner,
        )?,
        ff_in: slot.stage_linear_checked(
            weights,
            &format!("{p}.ff.linear_in"),
            2 * mlp_h,
            inner,
        )?,
        ff_out: slot.stage_linear_checked(weights, &format!("{p}.ff.linear_out"), inner, mlp_h)?,
        ff_ctx_in: slot.stage_linear_checked(
            weights,
            &format!("{p}.ff_context.linear_in"),
            2 * mlp_h,
            inner,
        )?,
        ff_ctx_out: slot.stage_linear_checked(
            weights,
            &format!("{p}.ff_context.linear_out"),
            inner,
            mlp_h,
        )?,
    })
}

fn stage_single_block(
    weights: &WeightIndex,
    cfg: &Flux2TransformerConfig,
    slot: &mut StagingSlot,
    idx: usize,
) -> Result<StagedSingleBlock> {
    let inner = cfg.inner_dim();
    let mlp_h = cfg.mlp_hidden_dim();
    let hd = cfg.attention_head_dim;
    let p = format!("single_transformer_blocks.{idx}");
    Ok(StagedSingleBlock {
        norm_q: slot.stage_bf16_vec_checked(weights, &format!("{p}.attn.norm_q.weight"), hd)?,
        norm_k: slot.stage_bf16_vec_checked(weights, &format!("{p}.attn.norm_k.weight"), hd)?,
        to_qkv_mlp_proj: slot.stage_linear_checked(
            weights,
            &format!("{p}.attn.to_qkv_mlp_proj"),
            3 * inner + 2 * mlp_h,
            inner,
        )?,
        to_out: slot.stage_linear_checked(
            weights,
            &format!("{p}.attn.to_out"),
            inner,
            inner + mlp_h,
        )?,
    })
}

/// Sinusoidal timestep embedding matching Diffusers `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)`.
fn sinusoidal_timestep_embed(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period = 10_000.0f64;
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-(max_period.ln()) * (i as f64) / (half as f64)).exp();
        let arg = (t as f64) * freq;
        out[i] = arg.cos() as f32;
        out[half + i] = arg.sin() as f32;
    }
    out
}

/// Builds 4D RoPE `(cos, sin)` tables `[total_tokens, head_dim / 2]` matching `Flux2PosEmbed`:
/// - Text tokens `0..txt_len`: `(0, 0, 0, l)`
/// - Target latent grid `(lh, lw)`: `(0, y, x, 0)`
/// - Each reference image `r` with grid `(rh, rw)`: `(10 + 10 * r, y, x, 0)`
pub fn build_flux2_rope_tables(
    axes_dims: &[usize; 4],
    rope_theta: f64,
    txt_len: usize,
    target_hw: (usize, usize),
    ref_hws: &[(usize, usize)],
) -> (Vec<f32>, Vec<f32>) {
    let total_tokens =
        txt_len + target_hw.0 * target_hw.1 + ref_hws.iter().map(|&(h, w)| h * w).sum::<usize>();
    let mut coords: Vec<[i32; 4]> = Vec::with_capacity(total_tokens);

    for l in 0..txt_len {
        coords.push([0, 0, 0, l as i32]);
    }
    for y in 0..target_hw.0 {
        for x in 0..target_hw.1 {
            coords.push([0, y as i32, x as i32, 0]);
        }
    }
    for (r, &(rh, rw)) in ref_hws.iter().enumerate() {
        let t_id = (10 + 10 * r) as i32;
        for y in 0..rh {
            for x in 0..rw {
                coords.push([t_id, y as i32, x as i32, 0]);
            }
        }
    }

    let inv_freqs: [Vec<f64>; 4] = std::array::from_fn(|a| {
        let d = axes_dims[a];
        (0..d / 2)
            .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / (d as f64)))
            .collect()
    });
    let half_total: usize = axes_dims.iter().map(|&d| d / 2).sum();
    let mut cos = vec![0.0f32; coords.len() * half_total];
    let mut sin = vec![0.0f32; coords.len() * half_total];
    for (ti, c4) in coords.iter().enumerate() {
        let mut off = ti * half_total;
        for a in 0..4 {
            for &inv in &inv_freqs[a] {
                let angle = (c4[a] as f64) * inv;
                cos[off] = angle.cos() as f32;
                sin[off] = angle.sin() as f32;
                off += 1;
            }
        }
    }
    (cos, sin)
}
