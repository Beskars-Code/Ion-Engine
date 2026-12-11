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

use std::path::{Path, PathBuf};

use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::media::ScaledMediaWeight;
use ion_kernels::linear::{LoraBranch, MediaLinearRunner, MediaLinearWeight, MediaWeightEncoding};
use ion_kernels::ops::{
    AdalnGateAddArgs, AttentionMaskMode, DenseSdpaArgs, DiTSdpaWorkspace, LayerNormArgs,
    RopeTableArgs,
};
use ion_model::{Dtype, Flux2TransformerConfig, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::ideogram46::lora::{BlockLora, DiTLora};
use crate::media::ideogram46::workspace::allocate_workspace;
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, LoadedLinear, StagingSlot, estimate_staged_bytes,
    f32_to_bf16_bytes, load_bf16_vec_checked,
};

/// Chunk size for token-wise MLP / `to_out` passes so 2K and 4K activations stay bounded.
const MLP_TOKEN_CHUNK: usize = 4096;

/// GPU-resident or hybrid VRAM + PCIe-streamed `Flux2Transformer2DModel`.
pub struct Flux2DiT {
    cfg: Flux2TransformerConfig,
    weights: WeightIndex,
    lora: DiTLora,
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
    to_q: TransformerLinear,
    to_k: TransformerLinear,
    to_v: TransformerLinear,
    to_out: TransformerLinear,
    add_q: TransformerLinear,
    add_k: TransformerLinear,
    add_v: TransformerLinear,
    to_add_out: TransformerLinear,
    ff_in: TransformerLinear,
    ff_out: TransformerLinear,
    ff_ctx_in: TransformerLinear,
    ff_ctx_out: TransformerLinear,
}

impl ResidentDoubleBlock {
    fn as_view(&self) -> DoubleBlockView {
        DoubleBlockView {
            norm_q: self.norm_q.ptr(),
            norm_k: self.norm_k.ptr(),
            norm_added_q: self.norm_added_q.ptr(),
            norm_added_k: self.norm_added_k.ptr(),
            to_q: self.to_q.as_weight(),
            to_k: self.to_k.as_weight(),
            to_v: self.to_v.as_weight(),
            to_out: self.to_out.as_weight(),
            add_q: self.add_q.as_weight(),
            add_k: self.add_k.as_weight(),
            add_v: self.add_v.as_weight(),
            to_add_out: self.to_add_out.as_weight(),
            ff_in: self.ff_in.as_weight(),
            ff_out: self.ff_out.as_weight(),
            ff_ctx_in: self.ff_ctx_in.as_weight(),
            ff_ctx_out: self.ff_ctx_out.as_weight(),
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
    fn as_view(&self) -> DoubleBlockView {
        DoubleBlockView {
            norm_q: self.norm_q,
            norm_k: self.norm_k,
            norm_added_q: self.norm_added_q,
            norm_added_k: self.norm_added_k,
            to_q: (&self.to_q).into(),
            to_k: (&self.to_k).into(),
            to_v: (&self.to_v).into(),
            to_out: (&self.to_out).into(),
            add_q: (&self.add_q).into(),
            add_k: (&self.add_k).into(),
            add_v: (&self.add_v).into(),
            to_add_out: (&self.to_add_out).into(),
            ff_in: (&self.ff_in).into(),
            ff_out: (&self.ff_out).into(),
            ff_ctx_in: (&self.ff_ctx_in).into(),
            ff_ctx_out: (&self.ff_ctx_out).into(),
        }
    }
}

struct DoubleBlockView {
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    norm_added_q: DevicePtr,
    norm_added_k: DevicePtr,
    to_q: ScaledMediaWeight,
    to_k: ScaledMediaWeight,
    to_v: ScaledMediaWeight,
    to_out: ScaledMediaWeight,
    add_q: ScaledMediaWeight,
    add_k: ScaledMediaWeight,
    add_v: ScaledMediaWeight,
    to_add_out: ScaledMediaWeight,
    ff_in: ScaledMediaWeight,
    ff_out: ScaledMediaWeight,
    ff_ctx_in: ScaledMediaWeight,
    ff_ctx_out: ScaledMediaWeight,
}

struct ResidentSingleBlock {
    norm_q: GpuBuffer,
    norm_k: GpuBuffer,
    to_qkv_mlp_proj: TransformerLinear,
    to_out: TransformerLinear,
}

impl ResidentSingleBlock {
    fn as_view(&self) -> SingleBlockView {
        SingleBlockView {
            norm_q: self.norm_q.ptr(),
            norm_k: self.norm_k.ptr(),
            to_qkv_mlp_proj: self.to_qkv_mlp_proj.as_weight(),
            to_out: self.to_out.as_weight(),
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
    fn as_view(&self) -> SingleBlockView {
        SingleBlockView {
            norm_q: self.norm_q,
            norm_k: self.norm_k,
            to_qkv_mlp_proj: (&self.to_qkv_mlp_proj).into(),
            to_out: (&self.to_out).into(),
        }
    }
}

struct SingleBlockView {
    norm_q: DevicePtr,
    norm_k: DevicePtr,
    to_qkv_mlp_proj: ScaledMediaWeight,
    to_out: ScaledMediaWeight,
}

impl Flux2DiT {
    pub fn open(
        cfg: Flux2TransformerConfig,
        weight_paths: &[PathBuf],
        free_vram_bytes: u64,
        lora_selection: Option<(&Path, f32)>,
    ) -> Result<Self> {
        validate_config(&cfg)?;
        let weights = WeightIndex::open_files(weight_paths)?;
        let lora = DiTLora::load(&weights, lora_selection)?;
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

        let global_bytes = lora.vram_bytes()
            + x_embedder.vram_bytes()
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
        let resident_bytes = global_bytes + all_blocks_bytes + ACT_RESERVE_FULL;
        let fully_fits = free_vram_bytes >= resident_bytes;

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
            check_streamable_transformer(&weights, resident_bytes, free_vram_bytes)?;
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
            lora,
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

    pub(super) fn workspace(
        &self,
        stream: &Stream,
        txt_len: usize,
        img_len: usize,
        target_tokens: usize,
        rope_cos: DevicePtr,
        rope_sin: DevicePtr,
    ) -> Result<ForwardWorkspace> {
        let inner = self.cfg.inner_dim();
        let mlp_h = self.cfg.mlp_hidden_dim();
        let total_len = txt_len + img_len;
        let row_bytes = inner * 2;
        let hidden_bytes = total_len * row_bytes;
        let chunk = total_len.min(MLP_TOKEN_CHUNK);
        let (
            _storage,
            [
                txt_ptr,
                norm_joint,
                q_joint,
                k_joint,
                v_joint,
                attn_joint,
                proj_buf,
                mlp_gu_buf,
                mlp_act_buf,
                cat_buf,
                t_mid,
                temb,
                temb_silu,
                mod_img_buf,
                mod_txt_buf,
                mod_single_buf,
                mod_out_buf,
            ],
        ) = allocate_workspace([
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            hidden_bytes,
            chunk * 4 * mlp_h,
            chunk * 2 * mlp_h,
            chunk * 2 * (inner + mlp_h),
            row_bytes,
            row_bytes,
            row_bytes,
            6 * row_bytes,
            6 * row_bytes,
            3 * row_bytes,
            2 * row_bytes,
        ])?;
        Ok(ForwardWorkspace {
            _storage,
            sdpa: DiTSdpaWorkspace::new(
                stream,
                self.cfg.attention_head_dim as u32,
                self.cfg.num_attention_heads as u32,
                total_len as u32,
            ),
            txt_len,
            img_len,
            total_len,
            target_tokens,
            txt_ptr,
            img_ptr: txt_ptr.offset(txt_len * row_bytes),
            norm_joint,
            q_joint,
            k_joint,
            v_joint,
            attn_joint,
            proj_buf,
            mlp_gu_buf,
            mlp_act_buf,
            cat_buf,
            t_mid,
            temb,
            temb_silu,
            mod_img_buf,
            mod_txt_buf,
            mod_single_buf,
            mod_out_buf,
            rope_cos,
            rope_sin,
        })
    }

    pub(super) fn timestep_inputs(&self, timesteps: &[f32]) -> Result<GpuBuffer> {
        let bytes = timesteps
            .iter()
            .flat_map(|timestep| {
                f32_to_bf16_bytes(&sinusoidal_timestep_embed(
                    *timestep,
                    self.cfg.timestep_guidance_channels,
                ))
            })
            .collect::<Vec<_>>();
        GpuBuffer::from_bytes(&bytes)
    }

    pub(super) fn project_text(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        embeds: &[u8],
        tokens: usize,
    ) -> Result<GpuBuffer> {
        let input = GpuBuffer::from_bytes(embeds)?;
        let text = GpuBuffer::alloc(tokens * self.cfg.inner_dim() * 2)?;
        unsafe {
            linear.forward(
                ops,
                stream,
                &self.context_embedder.weight,
                input.ptr(),
                text.ptr(),
                tokens,
                self.lora.branches("context_embedder"),
            )?;
        }
        stream.synchronize()?;
        Ok(text)
    }

    pub(super) fn guidance_embedding(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        guidance_scale: f32,
    ) -> Result<Option<GpuBuffer>> {
        let (Some(g1), Some(g2)) = (&self.guidance_lin1, &self.guidance_lin2) else {
            return Ok(None);
        };
        let inner = self.cfg.inner_dim();
        let sinusoid =
            sinusoidal_timestep_embed(guidance_scale * 1000.0, self.cfg.timestep_guidance_channels);
        let sin = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&sinusoid))?;
        let mid = GpuBuffer::alloc(inner * 2)?;
        let guidance = GpuBuffer::alloc(inner * 2)?;
        unsafe {
            linear.forward(
                ops,
                stream,
                &g1.weight,
                sin.ptr(),
                mid.ptr(),
                1,
                self.lora
                    .branches("time_guidance_embed.guidance_embedder.linear_1"),
            )?;
            ops.silu_bf16(stream, mid.ptr(), mid.ptr(), inner as u64)?;
            linear.forward(
                ops,
                stream,
                &g2.weight,
                mid.ptr(),
                guidance.ptr(),
                1,
                self.lora
                    .branches("time_guidance_embed.guidance_embedder.linear_2"),
            )?;
        }
        stream.synchronize()?;
        Ok(Some(guidance))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &mut self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        img_latents: DevicePtr,
        text: DevicePtr,
        timestep: DevicePtr,
        guidance: Option<DevicePtr>,
        ws: &ForwardWorkspace,
        velocity: DevicePtr,
    ) -> Result<()> {
        let inner = self.cfg.inner_dim();
        let mod_stride = inner * 2;
        let target_tokens = ws.target_tokens;

        unsafe {
            linear.forward(
                ops,
                stream,
                &self.time_lin1.weight,
                timestep,
                ws.t_mid,
                1,
                self.lora
                    .branches("time_guidance_embed.timestep_embedder.linear_1"),
            )?;
            ops.silu_bf16(stream, ws.t_mid, ws.t_mid, inner as u64)?;
            linear.forward(
                ops,
                stream,
                &self.time_lin2.weight,
                ws.t_mid,
                ws.temb,
                1,
                self.lora
                    .branches("time_guidance_embed.timestep_embedder.linear_2"),
            )?;

            if let Some(guidance) = guidance {
                ops.add_inplace(stream, ws.temb, guidance, inner as u32)?;
            }

            ops.silu_bf16(stream, ws.temb, ws.temb_silu, inner as u64)?;
            linear.forward(
                ops,
                stream,
                &self.mod_img.weight,
                ws.temb_silu,
                ws.mod_img_buf,
                1,
                self.lora.branches("double_stream_modulation_img.linear"),
            )?;
            linear.forward(
                ops,
                stream,
                &self.mod_txt.weight,
                ws.temb_silu,
                ws.mod_txt_buf,
                1,
                self.lora.branches("double_stream_modulation_txt.linear"),
            )?;
            linear.forward(
                ops,
                stream,
                &self.mod_single.weight,
                ws.temb_silu,
                ws.mod_single_buf,
                1,
                self.lora.branches("single_stream_modulation.linear"),
            )?;
            linear.forward(
                ops,
                stream,
                &self.norm_out_linear.weight,
                ws.temb_silu,
                ws.mod_out_buf,
                1,
                self.lora.branches("norm_out.linear"),
            )?;
        }

        // Unpack modulation pointers:
        // - Flux2Modulation: `(shift, scale, gate)` per set
        // - AdaLayerNormContinuous (`norm_out`): `(scale, shift)`
        let img_shift1 = ws.mod_img_buf;
        let img_scale1 = ws.mod_img_buf.offset(mod_stride);
        let img_gate1 = ws.mod_img_buf.offset(2 * mod_stride);
        let img_shift2 = ws.mod_img_buf.offset(3 * mod_stride);
        let img_scale2 = ws.mod_img_buf.offset(4 * mod_stride);
        let img_gate2 = ws.mod_img_buf.offset(5 * mod_stride);

        let txt_shift1 = ws.mod_txt_buf;
        let txt_scale1 = ws.mod_txt_buf.offset(mod_stride);
        let txt_gate1 = ws.mod_txt_buf.offset(2 * mod_stride);
        let txt_shift2 = ws.mod_txt_buf.offset(3 * mod_stride);
        let txt_scale2 = ws.mod_txt_buf.offset(4 * mod_stride);
        let txt_gate2 = ws.mod_txt_buf.offset(5 * mod_stride);

        let single_shift = ws.mod_single_buf;
        let single_scale = ws.mod_single_buf.offset(mod_stride);
        let single_gate = ws.mod_single_buf.offset(2 * mod_stride);

        let out_scale = ws.mod_out_buf;
        let out_shift = ws.mod_out_buf.offset(mod_stride);

        unsafe {
            ws.txt_ptr
                .copy_from_device_async(text, ws.txt_len * mod_stride, stream)?;
            linear.forward(
                ops,
                stream,
                &self.x_embedder.weight,
                img_latents,
                ws.img_ptr,
                ws.img_len,
                self.lora.branches("x_embedder"),
            )?;
        }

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
        for (idx, blk) in self.resident_double.iter().enumerate() {
            dispatch_double_block(
                &self.cfg,
                ops,
                linear,
                stream,
                &blk.as_view(),
                ws,
                &d_mods,
                self.lora.block("transformer_blocks", idx),
            )?;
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
                    ws,
                    &d_mods,
                    self.lora.block("transformer_blocks", idx),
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
        }

        // 4. Single-stream blocks (resident first, then async PCIe-streamed tail if any).
        let res_s_count = self.resident_single.len();
        for (idx, blk) in self.resident_single.iter().enumerate() {
            dispatch_single_block(
                &self.cfg,
                ops,
                linear,
                stream,
                &blk.as_view(),
                ws,
                single_shift,
                single_scale,
                single_gate,
                self.lora.block("single_transformer_blocks", idx),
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
                    ws,
                    single_shift,
                    single_scale,
                    single_gate,
                    self.lora.block("single_transformer_blocks", idx),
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
        }

        // 5. Final AdaLayerNormContinuous (`scale, shift`) + `proj_out` on target tokens only.
        unsafe {
            ops.layernorm_adaln_bf16(
                stream,
                &LayerNormArgs {
                    x: ws.img_ptr,
                    weight: None,
                    bias: None,
                    out: ws.norm_joint,
                    rows: target_tokens as u32,
                    dim: inner as u32,
                    eps: self.cfg.eps,
                },
                out_scale,
                Some(out_shift),
            )?;
            linear.forward(
                ops,
                stream,
                &self.proj_out.weight,
                ws.norm_joint,
                velocity,
                target_tokens,
                self.lora.branches("proj_out"),
            )?;
        }
        Ok(())
    }
}

pub(super) struct ForwardWorkspace {
    _storage: GpuBuffer,
    sdpa: DiTSdpaWorkspace,
    txt_len: usize,
    img_len: usize,
    total_len: usize,
    target_tokens: usize,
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
    t_mid: DevicePtr,
    temb: DevicePtr,
    temb_silu: DevicePtr,
    mod_img_buf: DevicePtr,
    mod_txt_buf: DevicePtr,
    mod_single_buf: DevicePtr,
    mod_out_buf: DevicePtr,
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
    blk: &DoubleBlockView,
    ws: &ForwardWorkspace,
    mods: &DoubleMods,
    lora: BlockLora<'_>,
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
        ops.layernorm_adaln_bf16(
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
            mods.txt_scale1,
            Some(mods.txt_shift1),
        )?;
        linear.forward_triple_shared_x(
            ops,
            stream,
            norm_txt,
            ws.txt_len,
            blk.add_q,
            ws.q_joint,
            lora.branches("attn.add_q_proj"),
            blk.add_k,
            ws.k_joint,
            lora.branches("attn.add_k_proj"),
            blk.add_v,
            ws.v_joint,
            lora.branches("attn.add_v_proj"),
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

        ops.layernorm_adaln_bf16(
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
            mods.img_scale1,
            Some(mods.img_shift1),
        )?;
        linear.forward_triple_shared_x(
            ops,
            stream,
            norm_img,
            ws.img_len,
            blk.to_q,
            q_img,
            lora.branches("attn.to_q"),
            blk.to_k,
            k_img,
            lora.branches("attn.to_k"),
            blk.to_v,
            v_img,
            lora.branches("attn.to_v"),
        )?;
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
        ops.dense_sdpa_with_workspace_bf16(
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
            &ws.sdpa,
        )?;

        // 3. Separate output projections + linear-gated residuals.
        linear.forward(
            ops,
            stream,
            blk.to_add_out,
            ws.attn_joint,
            ws.proj_buf,
            ws.txt_len,
            lora.branches("attn.to_add_out"),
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
            lora.branches("attn.to_out.0"),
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
        ops.layernorm_adaln_bf16(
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
            mods.txt_scale2,
            Some(mods.txt_shift2),
        )?;
        linear.forward(
            ops,
            stream,
            blk.ff_ctx_in,
            norm_txt,
            ws.mlp_gu_buf,
            ws.txt_len,
            lora.branches("ff_context.linear_in"),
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
            lora.branches("ff_context.linear_out"),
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
        ops.layernorm_adaln_bf16(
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
            mods.img_scale2,
            Some(mods.img_shift2),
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
                lora.branches("ff.linear_in"),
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
                lora.branches("ff.linear_out"),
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
    blk: &SingleBlockView,
    ws: &ForwardWorkspace,
    shift: DevicePtr,
    scale_mod: DevicePtr,
    gate: DevicePtr,
    lora: BlockLora<'_>,
) -> Result<()> {
    let inner = cfg.inner_dim();
    let mlp_h = cfg.mlp_hidden_dim();
    let heads = cfg.num_attention_heads as u32;
    let hd = cfg.attention_head_dim as u32;
    let attn_scale = 1.0 / (cfg.attention_head_dim as f32).sqrt();

    // Zero-copy row slices of `to_qkv_mlp_proj [3*inner + 2*mlp_h, inner]`.
    let (w_q, w_k, w_v, w_mlp_in) = slice_qkv_mlp_weight(blk.to_qkv_mlp_proj, inner, mlp_h)?;
    let packed_lora = lora.branches("attn.to_qkv_mlp_proj").first();
    let slice_lora = |start: usize, rows| {
        packed_lora.map(|branch| LoraBranch {
            b: branch.b.offset(start * branch.rank * 2),
            out_features: rows,
            ..*branch
        })
    };
    let q_lora = slice_lora(0, inner);
    let k_lora = slice_lora(inner, inner);
    let v_lora = slice_lora(2 * inner, inner);
    let mlp_lora = slice_lora(3 * inner, 2 * mlp_h);

    unsafe {
        ops.layernorm_adaln_bf16(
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
            scale_mod,
            Some(shift),
        )?;

        linear.forward_triple_shared_x(
            ops,
            stream,
            ws.norm_joint,
            ws.total_len,
            w_q,
            ws.q_joint,
            q_lora.as_slice(),
            w_k,
            ws.k_joint,
            k_lora.as_slice(),
            w_v,
            ws.v_joint,
            v_lora.as_slice(),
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
        ops.dense_sdpa_with_workspace_bf16(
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
            &ws.sdpa,
        )?;

        // Chunked parallel MLP + concat([attn, mlp]) + `to_out` + linear-gated residual.
        let mut off = 0usize;
        while off < ws.total_len {
            let chunk = (ws.total_len - off).min(MLP_TOKEN_CHUNK);
            let byte_off = off * inner * 2;
            linear.forward(
                ops,
                stream,
                w_mlp_in,
                ws.norm_joint.offset(byte_off),
                ws.mlp_gu_buf,
                chunk,
                mlp_lora.as_slice(),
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
            linear.forward(
                ops,
                stream,
                blk.to_out,
                ws.cat_buf,
                ws.proj_buf,
                chunk,
                lora.branches("attn.to_out"),
            )?;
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

fn slice_qkv_mlp_weight(
    scaled: ScaledMediaWeight,
    inner: usize,
    mlp_h: usize,
) -> Result<(
    ScaledMediaWeight,
    ScaledMediaWeight,
    ScaledMediaWeight,
    ScaledMediaWeight,
)> {
    let w = scaled.weight;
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
    let mk = |row_start: usize, out_rows: usize| ScaledMediaWeight {
        weight: MediaLinearWeight {
            out_features: out_rows,
            in_features: inner,
            data: w.data.offset(row_start * row_bytes),
            bias_bf16: w.bias_bf16.map(|b| b.offset(row_start * 2)),
            bias_f32: w.bias_f32.map(|b| b.offset(row_start * 4)),
            encoding: w.encoding,
        },
        output_scales: scaled
            .output_scales
            .map(|scales| scales.offset(row_start * 2)),
    };
    Ok((
        mk(0, inner),
        mk(inner, inner),
        mk(2 * inner, inner),
        mk(3 * inner, 2 * mlp_h),
    ))
}

pub(in crate::media) fn check_streamable_transformer(
    weights: &WeightIndex,
    needed: u64,
    available: u64,
) -> Result<()> {
    let has_channel_scales = weights.iter().any(|(name, info)| {
        info.dtype == Dtype::F8E4M3
            && name
                .strip_suffix(".weight")
                .is_some_and(|prefix| has_fp8_channel_scales(weights, prefix))
    });
    if has_channel_scales {
        return Err(EngineError::DoesNotFit {
            what: "resident FP8 transformer",
            needed,
            available,
        });
    }
    Ok(())
}

fn has_fp8_channel_scales(weights: &WeightIndex, prefix: &str) -> bool {
    weights
        .tensor(&format!("{prefix}.weight_scale"))
        .is_some_and(|(info, bytes)| info.dtype == Dtype::Bf16 && bytes.len() > 2)
}

pub(in crate::media) struct TransformerLinear {
    loaded: LoadedLinear,
    output_scales: Option<DevicePtr>,
}

impl TransformerLinear {
    pub(in crate::media) fn as_weight(&self) -> ScaledMediaWeight {
        ScaledMediaWeight {
            weight: self.loaded.weight,
            output_scales: self.output_scales,
        }
    }
}

pub(in crate::media) fn load_transformer_linear(
    weights: &WeightIndex,
    prefix: &str,
    out_features: usize,
    in_features: usize,
) -> Result<TransformerLinear> {
    let name = format!("{prefix}.weight");
    let Some((info, bytes)) = weights.tensor(&name) else {
        return Err(EngineError::MissingWeight(name));
    };
    if info.dtype != Dtype::F8E4M3 || !has_fp8_channel_scales(weights, prefix) {
        return Ok(TransformerLinear {
            loaded: LoadedLinear::load_checked(weights, prefix, out_features, in_features)?,
            output_scales: None,
        });
    }
    if info.shape.as_slice() != [out_features as u64, in_features as u64]
        || out_features.checked_mul(in_features) != Some(bytes.len())
    {
        return Err(EngineError::InvalidWeight {
            name,
            detail: format!(
                "expected FP8 [{out_features}, {in_features}], got {:?}",
                info.shape
            ),
        });
    }

    let data = GpuBuffer::from_bytes(bytes)?;
    let scales = load_bf16_vec_checked(weights, &format!("{prefix}.weight_scale"), out_features)?;
    let bias_name = format!("{prefix}.bias");
    let bias = weights
        .contains(&bias_name)
        .then(|| load_bf16_vec_checked(weights, &bias_name, out_features))
        .transpose()?;
    let weight = MediaLinearWeight {
        out_features,
        in_features,
        data: data.ptr(),
        bias_bf16: bias.as_ref().map(GpuBuffer::ptr),
        bias_f32: None,
        encoding: MediaWeightEncoding::Fp8Tensorwise { scale: 1.0 },
    };
    let output_scales = Some(scales.ptr());
    let mut buffers = vec![data, scales];
    buffers.extend(bias);
    Ok(TransformerLinear {
        loaded: LoadedLinear::from_parts(weight, buffers),
        output_scales,
    })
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
        to_q: load_transformer_linear(weights, &format!("{p}.attn.to_q"), inner, inner)?,
        to_k: load_transformer_linear(weights, &format!("{p}.attn.to_k"), inner, inner)?,
        to_v: load_transformer_linear(weights, &format!("{p}.attn.to_v"), inner, inner)?,
        to_out: load_transformer_linear(weights, &format!("{p}.attn.to_out.0"), inner, inner)?,
        add_q: load_transformer_linear(weights, &format!("{p}.attn.add_q_proj"), inner, inner)?,
        add_k: load_transformer_linear(weights, &format!("{p}.attn.add_k_proj"), inner, inner)?,
        add_v: load_transformer_linear(weights, &format!("{p}.attn.add_v_proj"), inner, inner)?,
        to_add_out: load_transformer_linear(
            weights,
            &format!("{p}.attn.to_add_out"),
            inner,
            inner,
        )?,
        ff_in: load_transformer_linear(weights, &format!("{p}.ff.linear_in"), 2 * mlp_h, inner)?,
        ff_out: load_transformer_linear(weights, &format!("{p}.ff.linear_out"), inner, mlp_h)?,
        ff_ctx_in: load_transformer_linear(
            weights,
            &format!("{p}.ff_context.linear_in"),
            2 * mlp_h,
            inner,
        )?,
        ff_ctx_out: load_transformer_linear(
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
        to_qkv_mlp_proj: load_transformer_linear(
            weights,
            &format!("{p}.attn.to_qkv_mlp_proj"),
            3 * inner + 2 * mlp_h,
            inner,
        )?,
        to_out: load_transformer_linear(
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
