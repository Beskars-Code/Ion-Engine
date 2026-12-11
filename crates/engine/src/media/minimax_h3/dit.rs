//! Partial-resident + async double-buffered `MiniMaxH3DiTModel` (50 NVFP4 + Rank-32
//! BF16 SVDQuant blocks + 2 BF16 `token_refiner` blocks + compressed `adaln_t_table`).
//!
//! Keeps as many DiT blocks resident in VRAM as free memory permits (all 50 on an
//! idle 16 GB RTX 5080) and streams any remaining tail blocks over a dedicated copy
//! stream overlapped with GPU compute.

use std::path::{Path, PathBuf};

use ion_hal::{Context, DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{LoraBranch, MediaLinearRunner, MediaLinearWeight};
use ion_kernels::ops::{
    AdalnGateAddArgs, AdalnModulateArgs, AttentionMaskMode, DenseSdpaArgs, MediaStep, RmsNormArgs,
    RopeTableArgs,
};
use ion_model::{LoraAdapter, LoraTargetMapping, MiniMaxH3DiTConfig, WeightIndex};

use super::ClipTiming;
use crate::error::{EngineError, Result};
use crate::media::streaming::{
    DoubleBufferedStaging, GpuBuffer, LoadedLinear, StagingSlot, estimate_staged_bytes,
    f32_to_bf16_bytes, load_bf16_vec_checked, tensor_to_bf16_bytes,
};

const ROPE_PAIRS: usize = 48; // 3 axes x 16 = 96 rotated dims of head_dim 128
const HEADROOM_ALL_RESIDENT: u64 = 2_000_000_000;
const HEADROOM_WITH_STAGING: u64 = 3_000_000_000;
const MLP_TOKEN_CHUNK: usize = 4096;

/// One conditioning keyframe latent (`FL2VA` first or last frame).
pub struct KeyframeCond {
    pub frame_index: usize,
    /// Patchified `[ (lh/2) * (lw/2), 96 ]` F32.
    pub patches_f32: Vec<f32>,
}

pub(super) struct H3Conditioning {
    text: GpuBuffer,
    txt_len: usize,
    cos: GpuBuffer,
    sin: GpuBuffer,
    tags: GpuBuffer,
}

pub(super) struct H3Workspace {
    video_tokens: usize,
    cond_tokens: usize,
    aud_tokens: usize,
    v_in: GpuBuffer,
    v_emb: GpuBuffer,
    a_in: GpuBuffer,
    hidden: GpuBuffer,
    raw_mod: GpuBuffer,
    mod_rows: GpuBuffer,
    norm_buf: GpuBuffer,
    mod_buf: GpuBuffer,
    qkv_buf: GpuBuffer,
    q_buf: GpuBuffer,
    k_buf: GpuBuffer,
    v_buf: GpuBuffer,
    attn_buf: GpuBuffer,
    proj_buf: GpuBuffer,
    ffn_gu: GpuBuffer,
    ffn_act: GpuBuffer,
    final_mod: GpuBuffer,
    v_bf16: GpuBuffer,
    a_bf16: GpuBuffer,
}

#[derive(Clone, Copy)]
pub(super) struct H3StepInput {
    pub video: DevicePtr,
    pub audio: Option<DevicePtr>,
    pub video_velocity: DevicePtr,
    pub audio_velocity: Option<DevicePtr>,
    pub curves: DevicePtr,
    pub carry: f32,
}

struct LoadedLora {
    branch: LoraBranch,
    _a_gpu: GpuBuffer,
    _b_gpu: GpuBuffer,
}

/// GPU-resident DiT block weights kept across all denoising steps.
struct ResidentH3Block {
    adaln_w: LoadedLinear,
    n1: GpuBuffer,
    qn: GpuBuffer,
    kn: GpuBuffer,
    qkv_w: LoadedLinear,
    out_w: LoadedLinear,
    n2: GpuBuffer,
    fc1_w: LoadedLinear,
    fc2_w: LoadedLinear,
    lora_qkv: Option<LoadedLora>,
    lora_out: Option<LoadedLora>,
    lora_fc1: Option<LoadedLora>,
    lora_fc2: Option<LoadedLora>,
}

/// Borrowed device pointers for one DiT block, backed by either a resident block
/// or an async [`StagingSlot`].
#[derive(Clone, Copy)]
struct H3BlockView {
    adaln_w: MediaLinearWeight,
    n1: DevicePtr,
    qn: DevicePtr,
    kn: DevicePtr,
    qkv_w: MediaLinearWeight,
    out_w: MediaLinearWeight,
    n2: DevicePtr,
    fc1_w: MediaLinearWeight,
    fc2_w: MediaLinearWeight,
    lora_qkv: Option<LoraBranch>,
    lora_out: Option<LoraBranch>,
    lora_fc1: Option<LoraBranch>,
    lora_fc2: Option<LoraBranch>,
}

impl ResidentH3Block {
    fn as_view(&self) -> H3BlockView {
        H3BlockView {
            adaln_w: self.adaln_w.weight,
            n1: self.n1.ptr(),
            qn: self.qn.ptr(),
            kn: self.kn.ptr(),
            qkv_w: self.qkv_w.weight,
            out_w: self.out_w.weight,
            n2: self.n2.ptr(),
            fc1_w: self.fc1_w.weight,
            fc2_w: self.fc2_w.weight,
            lora_qkv: self.lora_qkv.as_ref().map(|l| l.branch),
            lora_out: self.lora_out.as_ref().map(|l| l.branch),
            lora_fc1: self.lora_fc1.as_ref().map(|l| l.branch),
            lora_fc2: self.lora_fc2.as_ref().map(|l| l.branch),
        }
    }
}

/// Partial-resident + async double-buffered `MiniMax-H3` DiT runner.
pub struct MiniMaxH3DiT {
    cfg: MiniMaxH3DiTConfig,
    weights: WeightIndex,
    prefix: &'static str,
    adaln_t_table: Vec<f32>, // [1025, 8]
    rope_inv_freq: Vec<f32>, // [16]
    lora: Option<LoraAdapter>,
    video_patch_proj: LoadedLinear,
    audio_patch_proj: Option<LoadedLinear>,
    final_adaln: LoadedLinear,
    final_norm: GpuBuffer,
    video_out: LoadedLinear,
    audio_out: Option<LoadedLinear>,
    resident_blocks: Vec<ResidentH3Block>,
    tail_staging: Option<DoubleBufferedStaging>,
}

impl MiniMaxH3DiT {
    pub fn open(
        cfg: MiniMaxH3DiTConfig,
        weight_paths: &[PathBuf],
        lora_path: Option<(&Path, f32)>,
        ctx: &Context,
    ) -> Result<Self> {
        let weights = WeightIndex::open_files(weight_paths)?;
        let prefix = if weights.contains("model.diffusion_model.adaln_t_table") {
            "model.diffusion_model."
        } else if weights.contains("diffusion_model.adaln_t_table") {
            "diffusion_model."
        } else {
            ""
        };
        if cfg.patch_size != [1, 2, 2]
            || cfg.latents_dim != 24
            || cfg.audio_latents_dim != 32
            || cfg.attention_head_dim < ROPE_PAIRS * 2
        {
            return Err(EngineError::InvalidWeight {
                name: "transformer/config.json".into(),
                detail: format!(
                    "unsupported MiniMax-H3 dims: patch_size={:?} (expected [1, 2, 2]), latents_dim={} (expected 24), audio_latents_dim={} (expected 32), head_dim={}",
                    cfg.patch_size, cfg.latents_dim, cfg.audio_latents_dim, cfg.attention_head_dim
                ),
            });
        }
        let adaln_t_table = read_f32_vec(&weights, &format!("{prefix}adaln_t_table"))?;
        if adaln_t_table.len() != 1025 * 8 {
            return Err(EngineError::InvalidWeight {
                name: format!("{prefix}adaln_t_table"),
                detail: format!(
                    "expected 1025x8 F32 adaln_t_table, got {} floats",
                    adaln_t_table.len()
                ),
            });
        }
        let rope_inv_freq = read_f32_vec(&weights, &format!("{prefix}rope.inv_freq"))?;
        if rope_inv_freq.len() != 16 {
            return Err(EngineError::InvalidWeight {
                name: format!("{prefix}rope.inv_freq"),
                detail: format!(
                    "expected 16 F32 rope.inv_freq entries, got {}",
                    rope_inv_freq.len()
                ),
            });
        }
        let lora = match lora_path {
            Some((path, strength)) => Some(LoraAdapter::open(
                path,
                strength,
                LoraTargetMapping::StripModelPrefix,
            )?),
            None => None,
        };

        // Preload tiny fixed input/output projections (< 2 MB total) once for all steps.
        let h = cfg.hidden_size;
        let vid_patch_dim =
            cfg.latents_dim * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
        let video_patch_proj = LoadedLinear::load_checked(
            &weights,
            &format!("{prefix}video_patch_proj"),
            h,
            vid_patch_dim,
        )?;
        let audio_patch_proj = if weights.contains(&format!("{prefix}audio_patch_proj.weight")) {
            Some(LoadedLinear::load_checked(
                &weights,
                &format!("{prefix}audio_patch_proj"),
                h,
                cfg.audio_latents_dim,
            )?)
        } else {
            None
        };
        let final_adaln = LoadedLinear::load_checked(
            &weights,
            &format!("{prefix}final_layer.adaln_proj.linear"),
            2 * h,
            8,
        )?;
        let final_norm =
            load_bf16_vec_checked(&weights, &format!("{prefix}final_layer.norm.weight"), h)?;
        let video_out =
            LoadedLinear::load_checked(&weights, &format!("{prefix}final_layer.video_out"), 96, h)?;
        let audio_out = if weights.contains(&format!("{prefix}final_layer.audio_out.weight")) {
            Some(LoadedLinear::load_checked(
                &weights,
                &format!("{prefix}final_layer.audio_out"),
                32,
                h,
            )?)
        } else {
            None
        };

        // Preload as many DiT blocks as fit comfortably in live free VRAM.
        // If all blocks fit with `HEADROOM_ALL_RESIDENT`, skip allocating any streaming slabs.
        let block_estimates: Vec<usize> = (0..cfg.num_layers)
            .map(|i| estimate_dit_block_bytes(&weights, prefix, lora.as_ref(), i))
            .collect();
        let total_blocks_est: u64 = block_estimates.iter().map(|&b| b as u64).sum();
        let initial_free = ctx.memory_info().map(|(f, _)| f as u64).unwrap_or(0);
        let target_headroom =
            if initial_free >= total_blocks_est.saturating_add(HEADROOM_ALL_RESIDENT) {
                HEADROOM_ALL_RESIDENT
            } else {
                HEADROOM_WITH_STAGING
            };

        let mut resident_blocks = Vec::new();
        for (layer_idx, &est) in block_estimates.iter().enumerate() {
            let free = ctx.memory_info().map(|(f, _)| f as u64).unwrap_or(0);
            if free < target_headroom.saturating_add(est as u64) {
                break;
            }
            resident_blocks.push(load_resident_dit_block(
                &cfg,
                &weights,
                prefix,
                lora.as_ref(),
                layer_idx,
            )?);
        }

        let tail_staging = if resident_blocks.len() < cfg.num_layers {
            let max_tail = block_estimates[resident_blocks.len()..]
                .iter()
                .copied()
                .max()
                .unwrap_or(4 << 20);
            Some(DoubleBufferedStaging::new(max_tail)?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            weights,
            prefix,
            adaln_t_table,
            rope_inv_freq,
            lora,
            video_patch_proj,
            audio_patch_proj,
            final_adaln,
            final_norm,
            video_out,
            audio_out,
            resident_blocks,
            tail_staging,
        })
    }

    fn k(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.prefix)
    }

    /// Runs `condition_proj` -> `token_refiner.blocks.{0,1}` -> `token_refiner.final_norm`
    /// once per prompt so all denoising steps reuse the refined text tokens.
    fn refine_text(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        txt_bf16: &[u8],
        txt_len: usize,
    ) -> Result<GpuBuffer> {
        let h = self.cfg.hidden_size;
        let cond_proj = LoadedLinear::load_checked(
            &self.weights,
            &self.k("condition_proj"),
            h,
            self.cfg.text_dim,
        )?;
        let expected_txt_bytes = txt_len.checked_mul(self.cfg.text_dim * 2).ok_or_else(|| {
            EngineError::InvalidMediaRequest("text conditioning buffer overflow".into())
        })?;
        if txt_bf16.len() != expected_txt_bytes {
            return Err(EngineError::InvalidMediaRequest(format!(
                "text conditioning length {} != expected {expected_txt_bytes}",
                txt_bf16.len()
            )));
        }
        let x_in = GpuBuffer::from_bytes(txt_bf16)?;
        let hidden = GpuBuffer::alloc(txt_len * h * 2)?;
        unsafe {
            linear.forward(
                ops,
                stream,
                &cond_proj.weight,
                x_in.ptr(),
                hidden.ptr(),
                txt_len,
                &[],
            )?;
        }
        stream.synchronize()?;
        drop((cond_proj, x_in));

        let text_positions: Vec<[f32; 3]> = (0..txt_len).map(|i| [i as f32, 0.0, 0.0]).collect();
        let (cos_h, sin_h) = build_h3_rope(&text_positions, &self.rope_inv_freq);
        let cos_gpu = GpuBuffer::from_f32(&cos_h)?;
        let sin_gpu = GpuBuffer::from_f32(&sin_h)?;

        for i in 0..self.cfg.token_refiner_num_layers {
            self.run_refiner_block(
                ops,
                linear,
                stream,
                i,
                txt_len,
                &hidden,
                cos_gpu.ptr(),
                sin_gpu.ptr(),
            )?;
        }

        let fn_w =
            load_bf16_vec_checked(&self.weights, &self.k("token_refiner.final_norm.weight"), h)?;
        let out = GpuBuffer::alloc(txt_len * h * 2)?;
        unsafe {
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: fn_w.ptr(),
                    out: out.ptr(),
                    rows: txt_len as u32,
                    dim: h as u32,
                    eps: self.cfg.norm_eps,
                },
            )?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn conditioning(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        text: &[u8],
        txt_len: usize,
        lt: usize,
        lh: usize,
        lw: usize,
        keyframes: &[KeyframeCond],
        timing: ClipTiming,
        audio_steps: usize,
        workspace: &H3Workspace,
    ) -> Result<H3Conditioning> {
        let text = self.refine_text(ops, linear, stream, text, txt_len)?;
        let positions = build_joint_positions(txt_len, lt, lh, lw, keyframes, timing, audio_steps);
        let (cos, sin) = build_h3_rope(&positions, &self.rope_inv_freq);
        let mut tags = vec![1u32; txt_len];
        tags.resize(txt_len + workspace.video_tokens, 0);
        tags.resize(txt_len + workspace.video_tokens + workspace.cond_tokens, 3);
        tags.resize(positions.len(), 2);
        Ok(H3Conditioning {
            text,
            txt_len,
            cos: GpuBuffer::from_f32(&cos)?,
            sin: GpuBuffer::from_f32(&sin)?,
            tags: GpuBuffer::from_u32(&tags)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn workspace(
        &self,
        stream: &Stream,
        txt_len: usize,
        lt: usize,
        lh: usize,
        lw: usize,
        keyframes: &[KeyframeCond],
        audio_steps: usize,
    ) -> Result<H3Workspace> {
        let h = self.cfg.hidden_size;
        let [_, patch_h, patch_w] = self.cfg.patch_size;
        if lh % patch_h != 0 || lw % patch_w != 0 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "latent grid {lh}x{lw} not divisible by patch size {patch_h}x{patch_w}"
            )));
        }
        let spatial_tokens = lh / patch_h * (lw / patch_w);
        let video_tokens = lt * spatial_tokens;
        let cond_tokens = keyframes.len() * spatial_tokens;
        let aud_tokens = audio_steps * 2;
        let tokens = txt_len + video_tokens + cond_tokens + aud_tokens;
        let attn_dim = self.cfg.attn_inner_dim();
        let mlp_chunk = tokens.min(MLP_TOKEN_CHUNK);
        let workspace = H3Workspace {
            video_tokens,
            cond_tokens,
            aud_tokens,
            v_in: GpuBuffer::alloc(
                (video_tokens + cond_tokens)
                    * self.cfg.latents_dim
                    * self.cfg.patch_size.iter().product::<usize>()
                    * 2,
            )?,
            v_emb: GpuBuffer::alloc((video_tokens + cond_tokens) * h * 2)?,
            a_in: GpuBuffer::alloc(aud_tokens * self.cfg.audio_latents_dim * 2)?,
            hidden: GpuBuffer::alloc(tokens * h * 2)?,
            raw_mod: GpuBuffer::alloc(3 * 18 * h * 2)?,
            mod_rows: GpuBuffer::alloc(4 * 6 * h * 2)?,
            norm_buf: GpuBuffer::alloc(tokens * h * 2)?,
            mod_buf: GpuBuffer::alloc(tokens * h * 2)?,
            qkv_buf: GpuBuffer::alloc(tokens * 3 * attn_dim * 2)?,
            q_buf: GpuBuffer::alloc(tokens * attn_dim * 2)?,
            k_buf: GpuBuffer::alloc(tokens * attn_dim * 2)?,
            v_buf: GpuBuffer::alloc(tokens * attn_dim * 2)?,
            attn_buf: GpuBuffer::alloc(tokens * attn_dim * 2)?,
            proj_buf: GpuBuffer::alloc(tokens * h * 2)?,
            ffn_gu: GpuBuffer::alloc(mlp_chunk * 2 * self.cfg.ffn_hidden_size * 2)?,
            ffn_act: GpuBuffer::alloc(mlp_chunk * self.cfg.ffn_hidden_size * 2)?,
            final_mod: GpuBuffer::alloc(2 * 2 * h * 2)?,
            v_bf16: GpuBuffer::alloc(video_tokens * 96 * 2)?,
            a_bf16: GpuBuffer::alloc(aud_tokens * 32 * 2)?,
        };
        if cond_tokens > 0 {
            let dim = self.cfg.latents_dim * self.cfg.patch_size.iter().product::<usize>();
            let mut patches = Vec::with_capacity(cond_tokens * dim);
            for keyframe in keyframes {
                if keyframe.patches_f32.len() != spatial_tokens * dim {
                    return Err(EngineError::InvalidMediaRequest(
                        "keyframe patch length does not match the latent grid".into(),
                    ));
                }
                patches.extend_from_slice(&keyframe.patches_f32);
            }
            let static_cond_gpu = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&patches))?;
            unsafe {
                workspace
                    .v_in
                    .ptr()
                    .offset(video_tokens * dim * 2)
                    .copy_from_device_async(static_cond_gpu.ptr(), cond_tokens * dim * 2, stream)?;
            }
            stream.synchronize()?;
        }
        Ok(workspace)
    }

    pub(super) fn curve_inputs(&self, video: &[f32], audio: &[f32]) -> Result<GpuBuffer> {
        let mut bytes = vec![0u8; video.len() * 256];
        for (i, (&sigma_video, &sigma_audio)) in video.iter().zip(audio).enumerate() {
            let t_v = 1.0 - sigma_video.max(1e-6);
            let t_a = 1.0 - sigma_audio.max(1e-6);
            let curve_v = interp_adaln_curve(&self.adaln_t_table, t_v);
            let curve_a = interp_adaln_curve(&self.adaln_t_table, t_a);
            let curve_clean = interp_adaln_curve(&self.adaln_t_table, 1.0);
            let mut curves = [0.0; 24];
            curves[..8].copy_from_slice(&curve_v);
            curves[8..16].copy_from_slice(&curve_a);
            curves[16..].copy_from_slice(&curve_clean);
            bytes[i * 256..i * 256 + 48].copy_from_slice(&f32_to_bf16_bytes(&curves));
        }
        GpuBuffer::from_bytes(&bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_step(
        &mut self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        sampler: &MediaStep,
        stream: &Stream,
        conditioning: &H3Conditioning,
        workspace: &H3Workspace,
        input: H3StepInput,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let H3Workspace {
            video_tokens,
            cond_tokens,
            aud_tokens,
            v_in,
            v_emb,
            a_in,
            hidden,
            raw_mod,
            mod_rows,
            norm_buf,
            mod_buf,
            qkv_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_buf,
            proj_buf,
            ffn_gu,
            ffn_act,
            ..
        } = workspace;
        let (vid_tokens, cond_tokens, aud_tokens) = (*video_tokens, *cond_tokens, *aud_tokens);
        let txt_len = conditioning.txt_len;
        let total_tokens = txt_len + vid_tokens + cond_tokens + aud_tokens;
        let mod_idx_gpu = &conditioning.tags;
        let cos_gpu = &conditioning.cos;
        let sin_gpu = &conditioning.sin;
        let vid_patch_dim = self.cfg.latents_dim * self.cfg.patch_size.iter().product::<usize>();
        let txt_bytes = txt_len * h * 2;
        let vc_bytes = (vid_tokens + cond_tokens) * h * 2;
        unsafe {
            ops.f32_to_bf16(
                stream,
                input.video,
                v_in.ptr(),
                (vid_tokens * vid_patch_dim) as u64,
            )?;
            linear.forward(
                ops,
                stream,
                &self.video_patch_proj.weight,
                v_in.ptr(),
                v_emb.ptr(),
                vid_tokens + cond_tokens,
                &[],
            )?;
            hidden
                .ptr()
                .copy_from_device_async(conditioning.text.ptr(), txt_bytes, stream)?;
            hidden
                .ptr()
                .offset(txt_bytes)
                .copy_from_device_async(v_emb.ptr(), vc_bytes, stream)?;
            if let Some(audio) = input.audio {
                let aud_proj = self
                    .audio_patch_proj
                    .as_ref()
                    .ok_or_else(|| EngineError::MissingWeight(self.k("audio_patch_proj.weight")))?;
                let carry = if (input.carry - 1.0).abs() > 1e-6 {
                    input.carry
                } else {
                    1.0
                };
                sampler.audio_input(
                    stream,
                    audio,
                    a_in.ptr(),
                    aud_tokens * self.cfg.audio_latents_dim,
                    carry,
                )?;
                linear.forward(
                    ops,
                    stream,
                    &aud_proj.weight,
                    a_in.ptr(),
                    hidden.ptr().offset(txt_bytes + vc_bytes),
                    aud_tokens,
                    &[],
                )?;
            }
        }

        let mlp_chunk = total_tokens.min(MLP_TOKEN_CHUNK);

        // 3a. Execute all VRAM-resident blocks back-to-back with zero host synchronization.
        for block in &self.resident_blocks {
            let view = block.as_view();
            self.execute_dit_block(
                ops,
                linear,
                stream,
                &view,
                total_tokens,
                mlp_chunk,
                hidden,
                input.curves,
                mod_idx_gpu,
                raw_mod,
                mod_rows,
                norm_buf,
                mod_buf,
                qkv_buf,
                q_buf,
                k_buf,
                v_buf,
                attn_buf,
                proj_buf,
                ffn_gu,
                ffn_act,
                cos_gpu.ptr(),
                sin_gpu.ptr(),
            )?;
        }

        // 3b. Stream any remaining tail blocks with async PCIe DMA overlapped with compute.
        let first_tail = self.resident_blocks.len();
        let tail_count = self.cfg.num_layers.saturating_sub(first_tail);
        if tail_count > 0 {
            let mut staging = self.tail_staging.take().ok_or_else(|| {
                EngineError::InvalidMediaRequest("missing tail staging buffer".into())
            })?;
            let tail_res = (|| -> Result<()> {
                let mut cur_view = staging.prefetch(0, |slot| {
                    stage_dit_block(
                        &self.cfg,
                        &self.weights,
                        self.prefix,
                        self.lora.as_ref(),
                        first_tail,
                        slot,
                    )
                })?;
                for offset in 0..tail_count {
                    let cur = offset & 1;
                    let next_view = if offset + 1 < tail_count {
                        Some(staging.prefetch(cur ^ 1, |slot| {
                            stage_dit_block(
                                &self.cfg,
                                &self.weights,
                                self.prefix,
                                self.lora.as_ref(),
                                first_tail + offset + 1,
                                slot,
                            )
                        })?)
                    } else {
                        None
                    };
                    staging.begin_compute(cur, stream)?;
                    self.execute_dit_block(
                        ops,
                        linear,
                        stream,
                        &cur_view,
                        total_tokens,
                        mlp_chunk,
                        hidden,
                        input.curves,
                        mod_idx_gpu,
                        raw_mod,
                        mod_rows,
                        norm_buf,
                        mod_buf,
                        qkv_buf,
                        q_buf,
                        k_buf,
                        v_buf,
                        attn_buf,
                        proj_buf,
                        ffn_gu,
                        ffn_act,
                        cos_gpu.ptr(),
                        sin_gpu.ptr(),
                    )?;
                    staging.end_compute(cur, stream)?;
                    if let Some(next_view) = next_view {
                        cur_view = next_view;
                    }
                }
                Ok(())
            })();
            if tail_res.is_err() {
                let _ = staging.finish(stream);
            }
            self.tail_staging = Some(staging);
            tail_res?;
        }

        self.decode_final_heads(ops, linear, stream, workspace, txt_len, input)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_refiner_block(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        layer_idx: usize,
        tokens: usize,
        hidden: &GpuBuffer,
        cos_ptr: DevicePtr,
        sin_ptr: DevicePtr,
    ) -> Result<()> {
        let p = format!("token_refiner.blocks.{layer_idx}");
        let wp = self.k(&p);
        let h = self.cfg.hidden_size;
        let attn_dim = self.cfg.attn_inner_dim();

        let hd = self.cfg.attention_head_dim;
        let ffn = self.cfg.ffn_hidden_size;
        let n1 = load_bf16_vec_checked(&self.weights, &format!("{wp}.norm1.weight"), h)?;
        let n2 = load_bf16_vec_checked(&self.weights, &format!("{wp}.norm2.weight"), h)?;
        let qn = load_bf16_vec_checked(&self.weights, &format!("{wp}.attn.q_norm.weight"), hd)?;
        let kn = load_bf16_vec_checked(&self.weights, &format!("{wp}.attn.k_norm.weight"), hd)?;
        let qkv_w = LoadedLinear::load_checked(
            &self.weights,
            &format!("{wp}.attn.qkv_proj"),
            3 * attn_dim,
            h,
        )?;
        let out_w =
            LoadedLinear::load_checked(&self.weights, &format!("{wp}.attn.out_proj"), h, attn_dim)?;
        let fc1_w =
            LoadedLinear::load_checked(&self.weights, &format!("{wp}.mlp.fc1"), 2 * ffn, h)?;
        let fc2_w = LoadedLinear::load_checked(&self.weights, &format!("{wp}.mlp.fc2"), h, ffn)?;
        let lora_qkv = load_block_lora(self.lora.as_ref(), &format!("{p}.attn.qkv_proj"))?;
        let lora_out = load_block_lora(self.lora.as_ref(), &format!("{p}.attn.out_proj"))?;
        let lora_fc1 = load_block_lora(self.lora.as_ref(), &format!("{p}.mlp.fc1"))?;
        let lora_fc2 = load_block_lora(self.lora.as_ref(), &format!("{p}.mlp.fc2"))?;

        let norm_buf = GpuBuffer::alloc(tokens * h * 2)?;
        let qkv_buf = GpuBuffer::alloc(tokens * 3 * attn_dim * 2)?;
        let q_buf = GpuBuffer::alloc(tokens * attn_dim * 2)?;
        let k_buf = GpuBuffer::alloc(tokens * attn_dim * 2)?;
        let v_buf = GpuBuffer::alloc(tokens * attn_dim * 2)?;
        let attn_buf = GpuBuffer::alloc(tokens * attn_dim * 2)?;
        let proj_buf = GpuBuffer::alloc(tokens * h * 2)?;
        let ffn_gu = GpuBuffer::alloc(tokens * 2 * self.cfg.ffn_hidden_size * 2)?;
        let ffn_act = GpuBuffer::alloc(tokens * self.cfg.ffn_hidden_size * 2)?;

        unsafe {
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: n1.ptr(),
                    out: norm_buf.ptr(),
                    rows: tokens as u32,
                    dim: h as u32,
                    eps: self.cfg.norm_eps,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &qkv_w.weight,
                norm_buf.ptr(),
                qkv_buf.ptr(),
                tokens,
                loaded_lora_slice(&lora_qkv),
            )?;
            ops.split_qkv_rows_bf16(
                stream,
                qkv_buf.ptr(),
                q_buf.ptr(),
                k_buf.ptr(),
                v_buf.ptr(),
                tokens as u32,
                attn_dim as u32,
            )?;
            ops.head_rmsnorm_bf16(
                stream,
                q_buf.ptr(),
                Some(qn.ptr()),
                tokens as u32,
                self.cfg.num_attention_heads as u32,
                self.cfg.attention_head_dim as u32,
                self.cfg.qk_norm_eps,
            )?;
            ops.head_rmsnorm_bf16(
                stream,
                k_buf.ptr(),
                Some(kn.ptr()),
                tokens as u32,
                self.cfg.num_attention_heads as u32,
                self.cfg.attention_head_dim as u32,
                self.cfg.qk_norm_eps,
            )?;
            let rq = RopeTableArgs {
                x: q_buf.ptr(),
                cos_table: cos_ptr,
                sin_table: sin_ptr,
                tokens: tokens as u32,
                heads: self.cfg.num_attention_heads as u32,
                head_dim: self.cfg.attention_head_dim as u32,
                rot_half: ROPE_PAIRS as u32,
                interleaved: false,
            };
            ops.rope_table_bf16(stream, &rq)?;
            ops.rope_table_bf16(
                stream,
                &RopeTableArgs {
                    x: k_buf.ptr(),
                    ..rq
                },
            )?;
            ops.dense_sdpa_bf16(
                stream,
                &DenseSdpaArgs {
                    q: q_buf.ptr(),
                    k: k_buf.ptr(),
                    v: v_buf.ptr(),
                    out: attn_buf.ptr(),
                    q_len: tokens as u32,
                    kv_len: tokens as u32,
                    q_heads: self.cfg.num_attention_heads as u32,
                    kv_heads: self.cfg.num_attention_heads as u32,
                    head_dim: self.cfg.attention_head_dim as u32,
                    scale: 1.0 / (self.cfg.attention_head_dim as f32).sqrt(),
                    mask: AttentionMaskMode::Bidirectional,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &out_w.weight,
                attn_buf.ptr(),
                proj_buf.ptr(),
                tokens,
                loaded_lora_slice(&lora_out),
            )?;
            ops.add_inplace(stream, hidden.ptr(), proj_buf.ptr(), (tokens * h) as u32)?;

            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: n2.ptr(),
                    out: norm_buf.ptr(),
                    rows: tokens as u32,
                    dim: h as u32,
                    eps: self.cfg.norm_eps,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &fc1_w.weight,
                norm_buf.ptr(),
                ffn_gu.ptr(),
                tokens,
                loaded_lora_slice(&lora_fc1),
            )?;
            ops.swiglu_fused_bf16(
                stream,
                ffn_gu.ptr(),
                ffn_act.ptr(),
                tokens as u32,
                self.cfg.ffn_hidden_size as u32,
                true,
            )?;
            linear.forward(
                ops,
                stream,
                &fc2_w.weight,
                ffn_act.ptr(),
                proj_buf.ptr(),
                tokens,
                loaded_lora_slice(&lora_fc2),
            )?;
            ops.add_inplace(stream, hidden.ptr(), proj_buf.ptr(), (tokens * h) as u32)?;
        }
        stream.synchronize()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_dit_block(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        block: &H3BlockView,
        tokens: usize,
        mlp_chunk: usize,
        hidden: &GpuBuffer,
        curves: DevicePtr,
        mod_idx_gpu: &GpuBuffer,
        raw_mod: &GpuBuffer,
        mod_rows: &GpuBuffer,
        norm_buf: &GpuBuffer,
        mod_buf: &GpuBuffer,
        qkv_buf: &GpuBuffer,
        q_buf: &GpuBuffer,
        k_buf: &GpuBuffer,
        v_buf: &GpuBuffer,
        attn_buf: &GpuBuffer,
        proj_buf: &GpuBuffer,
        ffn_gu: &GpuBuffer,
        ffn_act: &GpuBuffer,
        cos_ptr: DevicePtr,
        sin_ptr: DevicePtr,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let attn_dim = self.cfg.attn_inner_dim();
        let slice_bytes = 6 * h * 2;
        let stride6 = (6 * h) as u32;
        let shift1 = mod_rows.ptr();
        let scale1 = mod_rows.ptr().offset(h * 2);
        let gate1 = mod_rows.ptr().offset(2 * h * 2);
        let shift2 = mod_rows.ptr().offset(3 * h * 2);
        let scale2 = mod_rows.ptr().offset(4 * h * 2);
        let gate2 = mod_rows.ptr().offset(5 * h * 2);

        // Project 3 curves `[t_v, t_a, t_clean]` -> `[3, 18 * H]` and assemble 4 stream rows on GPU:
        //   row 0: curve 0 (t_v), tag 0 (video)
        //   row 1: curve 0 (t_v), tag 1 (text)
        //   row 2: curve 1 (t_a), tag 2 (audio)
        //   row 3: curve 2 (t_clean), tag 0 (cond frame)
        unsafe {
            linear.forward(ops, stream, &block.adaln_w, curves, raw_mod.ptr(), 3, &[])?;
            mod_rows
                .ptr()
                .copy_from_device_async(raw_mod.ptr(), 2 * slice_bytes, stream)?;
            mod_rows
                .ptr()
                .offset(2 * slice_bytes)
                .copy_from_device_async(
                    raw_mod.ptr().offset(5 * slice_bytes),
                    slice_bytes,
                    stream,
                )?;
            mod_rows
                .ptr()
                .offset(3 * slice_bytes)
                .copy_from_device_async(
                    raw_mod.ptr().offset(6 * slice_bytes),
                    slice_bytes,
                    stream,
                )?;

            // Attention sublayer (NVFP4 + SVDQuant + optional Turbo LoRA).
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: block.n1,
                    out: norm_buf.ptr(),
                    rows: tokens as u32,
                    dim: h as u32,
                    eps: self.cfg.norm_eps,
                },
            )?;
            ops.adaln_modulate_bf16(
                stream,
                &AdalnModulateArgs {
                    x_norm: norm_buf.ptr(),
                    scale: scale1,
                    shift: Some(shift1),
                    mod_indices: Some(mod_idx_gpu.ptr()),
                    out: mod_buf.ptr(),
                    tokens: tokens as u32,
                    dim: h as u32,
                    mod_stride: stride6,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &block.qkv_w,
                mod_buf.ptr(),
                qkv_buf.ptr(),
                tokens,
                opt_lora_slice(&block.lora_qkv),
            )?;
            ops.split_qkv_rows_bf16(
                stream,
                qkv_buf.ptr(),
                q_buf.ptr(),
                k_buf.ptr(),
                v_buf.ptr(),
                tokens as u32,
                attn_dim as u32,
            )?;
            ops.head_rmsnorm_bf16(
                stream,
                q_buf.ptr(),
                Some(block.qn),
                tokens as u32,
                self.cfg.num_attention_heads as u32,
                self.cfg.attention_head_dim as u32,
                self.cfg.qk_norm_eps,
            )?;
            ops.head_rmsnorm_bf16(
                stream,
                k_buf.ptr(),
                Some(block.kn),
                tokens as u32,
                self.cfg.num_attention_heads as u32,
                self.cfg.attention_head_dim as u32,
                self.cfg.qk_norm_eps,
            )?;
            let rq = RopeTableArgs {
                x: q_buf.ptr(),
                cos_table: cos_ptr,
                sin_table: sin_ptr,
                tokens: tokens as u32,
                heads: self.cfg.num_attention_heads as u32,
                head_dim: self.cfg.attention_head_dim as u32,
                rot_half: ROPE_PAIRS as u32,
                interleaved: false,
            };
            ops.rope_table_bf16(stream, &rq)?;
            ops.rope_table_bf16(
                stream,
                &RopeTableArgs {
                    x: k_buf.ptr(),
                    ..rq
                },
            )?;
            ops.dense_sdpa_bf16(
                stream,
                &DenseSdpaArgs {
                    q: q_buf.ptr(),
                    k: k_buf.ptr(),
                    v: v_buf.ptr(),
                    out: attn_buf.ptr(),
                    q_len: tokens as u32,
                    kv_len: tokens as u32,
                    q_heads: self.cfg.num_attention_heads as u32,
                    kv_heads: self.cfg.num_attention_heads as u32,
                    head_dim: self.cfg.attention_head_dim as u32,
                    scale: 1.0 / (self.cfg.attention_head_dim as f32).sqrt(),
                    mask: AttentionMaskMode::Bidirectional,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &block.out_w,
                attn_buf.ptr(),
                proj_buf.ptr(),
                tokens,
                opt_lora_slice(&block.lora_out),
            )?;
            ops.adaln_gate_add_bf16(
                stream,
                &AdalnGateAddArgs {
                    residual: hidden.ptr(),
                    sublayer: proj_buf.ptr(),
                    gate: gate1,
                    mod_indices: Some(mod_idx_gpu.ptr()),
                    tokens: tokens as u32,
                    dim: h as u32,
                    mod_stride: stride6,
                    use_tanh: false,
                },
            )?;

            // MLP sublayer (chunked along tokens when `tokens > MLP_TOKEN_CHUNK`).
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: hidden.ptr(),
                    weight: block.n2,
                    out: norm_buf.ptr(),
                    rows: tokens as u32,
                    dim: h as u32,
                    eps: self.cfg.norm_eps,
                },
            )?;
            ops.adaln_modulate_bf16(
                stream,
                &AdalnModulateArgs {
                    x_norm: norm_buf.ptr(),
                    scale: scale2,
                    shift: Some(shift2),
                    mod_indices: Some(mod_idx_gpu.ptr()),
                    out: mod_buf.ptr(),
                    tokens: tokens as u32,
                    dim: h as u32,
                    mod_stride: stride6,
                },
            )?;
            let mut t0 = 0usize;
            while t0 < tokens {
                let n = (tokens - t0).min(mlp_chunk);
                let row_off = t0 * h * 2;
                linear.forward(
                    ops,
                    stream,
                    &block.fc1_w,
                    mod_buf.ptr().offset(row_off),
                    ffn_gu.ptr(),
                    n,
                    opt_lora_slice(&block.lora_fc1),
                )?;
                ops.swiglu_fused_bf16(
                    stream,
                    ffn_gu.ptr(),
                    ffn_act.ptr(),
                    n as u32,
                    self.cfg.ffn_hidden_size as u32,
                    true,
                )?;
                linear.forward(
                    ops,
                    stream,
                    &block.fc2_w,
                    ffn_act.ptr(),
                    proj_buf.ptr().offset(row_off),
                    n,
                    opt_lora_slice(&block.lora_fc2),
                )?;
                t0 += n;
            }
            ops.adaln_gate_add_bf16(
                stream,
                &AdalnGateAddArgs {
                    residual: hidden.ptr(),
                    sublayer: proj_buf.ptr(),
                    gate: gate2,
                    mod_indices: Some(mod_idx_gpu.ptr()),
                    tokens: tokens as u32,
                    dim: h as u32,
                    mod_stride: stride6,
                    use_tanh: false,
                },
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_final_heads(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        workspace: &H3Workspace,
        txt_len: usize,
        input: H3StepInput,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let H3Workspace {
            hidden,
            final_mod,
            norm_buf,
            mod_buf,
            v_bf16,
            a_bf16,
            video_tokens,
            cond_tokens,
            aud_tokens,
            ..
        } = workspace;
        let (vid_tokens, cond_tokens, aud_tokens) = (*video_tokens, *cond_tokens, *aud_tokens);
        unsafe {
            linear.forward(
                ops,
                stream,
                &self.final_adaln.weight,
                input.curves,
                final_mod.ptr(),
                2,
                &[],
            )?;
        }

        let v_ptr = hidden.ptr().offset(txt_len * h * 2);
        unsafe {
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: v_ptr,
                    weight: self.final_norm.ptr(),
                    out: norm_buf.ptr(),
                    rows: vid_tokens as u32,
                    dim: h as u32,
                    eps: self.cfg.final_norm_eps,
                },
            )?;
            ops.adaln_modulate_bf16(
                stream,
                &AdalnModulateArgs {
                    x_norm: norm_buf.ptr(),
                    scale: final_mod.ptr().offset(h * 2),
                    shift: Some(final_mod.ptr()),
                    mod_indices: None,
                    out: mod_buf.ptr(),
                    tokens: vid_tokens as u32,
                    dim: h as u32,
                    mod_stride: (2 * h) as u32,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &self.video_out.weight,
                mod_buf.ptr(),
                v_bf16.ptr(),
                vid_tokens,
                &[],
            )?;
            ops.bf16_to_f32(
                stream,
                v_bf16.ptr(),
                input.video_velocity,
                (vid_tokens * 96) as u64,
            )?;
        }

        if let Some(audio_velocity) = input.audio_velocity {
            let aud_out_w = self.audio_out.as_ref().ok_or_else(|| {
                EngineError::MissingWeight(self.k("final_layer.audio_out.weight"))
            })?;
            let a_ptr = hidden
                .ptr()
                .offset((txt_len + vid_tokens + cond_tokens) * h * 2);
            let a_shift = final_mod.ptr().offset(2 * h * 2);
            let a_scale = final_mod.ptr().offset(3 * h * 2);
            unsafe {
                ops.rmsnorm(
                    stream,
                    RmsNormArgs {
                        x: a_ptr,
                        weight: self.final_norm.ptr(),
                        out: norm_buf.ptr(),
                        rows: aud_tokens as u32,
                        dim: h as u32,
                        eps: self.cfg.final_norm_eps,
                    },
                )?;
                ops.adaln_modulate_bf16(
                    stream,
                    &AdalnModulateArgs {
                        x_norm: norm_buf.ptr(),
                        scale: a_scale,
                        shift: Some(a_shift),
                        mod_indices: None,
                        out: mod_buf.ptr(),
                        tokens: aud_tokens as u32,
                        dim: h as u32,
                        mod_stride: (2 * h) as u32,
                    },
                )?;
                linear.forward(
                    ops,
                    stream,
                    &aud_out_w.weight,
                    mod_buf.ptr(),
                    a_bf16.ptr(),
                    aud_tokens,
                    &[],
                )?;
                ops.bf16_to_f32(
                    stream,
                    a_bf16.ptr(),
                    audio_velocity,
                    (aud_tokens * 32) as u64,
                )?;
            }
        }
        Ok(())
    }
}

fn estimate_dit_block_bytes(
    weights: &WeightIndex,
    prefix: &str,
    lora: Option<&LoraAdapter>,
    layer_idx: usize,
) -> usize {
    let p = format!("blocks.{layer_idx}");
    let wp = format!("{prefix}{p}");
    let linears = [
        format!("{wp}.adaln_proj.linear"),
        format!("{wp}.attn.qkv_proj"),
        format!("{wp}.attn.out_proj"),
        format!("{wp}.mlp.fc1"),
        format!("{wp}.mlp.fc2"),
    ];
    let extras = [
        format!("{wp}.norm1.weight"),
        format!("{wp}.norm2.weight"),
        format!("{wp}.attn.q_norm.weight"),
        format!("{wp}.attn.k_norm.weight"),
    ];
    let mut total = estimate_staged_bytes(weights, &linears, &extras);
    if let Some(adapter) = lora {
        for suffix in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"] {
            if let Some(layer) = adapter.layer(&format!("{p}.{suffix}")) {
                let a_bytes = (layer.rank * layer.in_features * 2).next_multiple_of(256) + 256;
                let b_bytes = (layer.out_features * layer.rank * 2).next_multiple_of(256) + 256;
                total = total.saturating_add(a_bytes + b_bytes);
            }
        }
    }
    total
}

fn load_resident_dit_block(
    cfg: &MiniMaxH3DiTConfig,
    weights: &WeightIndex,
    prefix: &str,
    lora: Option<&LoraAdapter>,
    layer_idx: usize,
) -> Result<ResidentH3Block> {
    let p = format!("blocks.{layer_idx}");
    let wp = format!("{prefix}{p}");
    let h = cfg.hidden_size;
    let attn_dim = cfg.attn_inner_dim();
    let hd = cfg.attention_head_dim;
    let ffn = cfg.ffn_hidden_size;

    Ok(ResidentH3Block {
        adaln_w: LoadedLinear::load_checked(
            weights,
            &format!("{wp}.adaln_proj.linear"),
            18 * h,
            8,
        )?,
        n1: load_bf16_vec_checked(weights, &format!("{wp}.norm1.weight"), h)?,
        qn: load_bf16_vec_checked(weights, &format!("{wp}.attn.q_norm.weight"), hd)?,
        kn: load_bf16_vec_checked(weights, &format!("{wp}.attn.k_norm.weight"), hd)?,
        qkv_w: LoadedLinear::load_checked(
            weights,
            &format!("{wp}.attn.qkv_proj"),
            3 * attn_dim,
            h,
        )?,
        out_w: LoadedLinear::load_checked(weights, &format!("{wp}.attn.out_proj"), h, attn_dim)?,
        n2: load_bf16_vec_checked(weights, &format!("{wp}.norm2.weight"), h)?,
        fc1_w: LoadedLinear::load_checked(weights, &format!("{wp}.mlp.fc1"), 2 * ffn, h)?,
        fc2_w: LoadedLinear::load_checked(weights, &format!("{wp}.mlp.fc2"), h, ffn)?,
        lora_qkv: load_block_lora(lora, &format!("{p}.attn.qkv_proj"))?,
        lora_out: load_block_lora(lora, &format!("{p}.attn.out_proj"))?,
        lora_fc1: load_block_lora(lora, &format!("{p}.mlp.fc1"))?,
        lora_fc2: load_block_lora(lora, &format!("{p}.mlp.fc2"))?,
    })
}

fn stage_dit_block(
    cfg: &MiniMaxH3DiTConfig,
    weights: &WeightIndex,
    prefix: &str,
    lora: Option<&LoraAdapter>,
    layer_idx: usize,
    slot: &mut StagingSlot,
) -> Result<H3BlockView> {
    let p = format!("blocks.{layer_idx}");
    let wp = format!("{prefix}{p}");
    let h = cfg.hidden_size;
    let attn_dim = cfg.attn_inner_dim();
    let hd = cfg.attention_head_dim;
    let ffn = cfg.ffn_hidden_size;

    Ok(H3BlockView {
        adaln_w: slot.stage_linear_checked(
            weights,
            &format!("{wp}.adaln_proj.linear"),
            18 * h,
            8,
        )?,
        n1: slot.stage_bf16_vec_checked(weights, &format!("{wp}.norm1.weight"), h)?,
        qn: slot.stage_bf16_vec_checked(weights, &format!("{wp}.attn.q_norm.weight"), hd)?,
        kn: slot.stage_bf16_vec_checked(weights, &format!("{wp}.attn.k_norm.weight"), hd)?,
        qkv_w: slot.stage_linear_checked(
            weights,
            &format!("{wp}.attn.qkv_proj"),
            3 * attn_dim,
            h,
        )?,
        out_w: slot.stage_linear_checked(weights, &format!("{wp}.attn.out_proj"), h, attn_dim)?,
        n2: slot.stage_bf16_vec_checked(weights, &format!("{wp}.norm2.weight"), h)?,
        fc1_w: slot.stage_linear_checked(weights, &format!("{wp}.mlp.fc1"), 2 * ffn, h)?,
        fc2_w: slot.stage_linear_checked(weights, &format!("{wp}.mlp.fc2"), h, ffn)?,
        lora_qkv: stage_block_lora(lora, slot, &format!("{p}.attn.qkv_proj"))?,
        lora_out: stage_block_lora(lora, slot, &format!("{p}.attn.out_proj"))?,
        lora_fc1: stage_block_lora(lora, slot, &format!("{p}.mlp.fc1"))?,
        lora_fc2: stage_block_lora(lora, slot, &format!("{p}.mlp.fc2"))?,
    })
}

fn load_block_lora(adapter: Option<&LoraAdapter>, target: &str) -> Result<Option<LoadedLora>> {
    let Some(adapter) = adapter else {
        return Ok(None);
    };
    let Some(layer) = adapter.layer(target) else {
        return Ok(None);
    };
    let (a_info, a_raw) = adapter
        .tensor_bytes(&layer.lora_a_key)
        .ok_or_else(|| EngineError::MissingWeight(layer.lora_a_key.clone()))?;
    let (b_info, b_raw) = adapter
        .tensor_bytes(&layer.lora_b_key)
        .ok_or_else(|| EngineError::MissingWeight(layer.lora_b_key.clone()))?;
    let a_bf16 = tensor_to_bf16_bytes(&layer.lora_a_key, &a_info.dtype, a_raw)?;
    let b_bf16 = tensor_to_bf16_bytes(&layer.lora_b_key, &b_info.dtype, b_raw)?;
    let a_gpu = GpuBuffer::from_bytes(&a_bf16)?;
    let b_gpu = GpuBuffer::from_bytes(&b_bf16)?;
    let branch = LoraBranch {
        a: a_gpu.ptr(),
        b: b_gpu.ptr(),
        rank: layer.rank,
        in_features: layer.in_features,
        out_features: layer.out_features,
        col_offset: 0,
        scale: layer.scale * adapter.strength(),
    };
    Ok(Some(LoadedLora {
        branch,
        _a_gpu: a_gpu,
        _b_gpu: b_gpu,
    }))
}

fn stage_block_lora(
    adapter: Option<&LoraAdapter>,
    slot: &mut StagingSlot,
    target: &str,
) -> Result<Option<LoraBranch>> {
    let Some(adapter) = adapter else {
        return Ok(None);
    };
    let Some(layer) = adapter.layer(target) else {
        return Ok(None);
    };
    let (a_info, a_raw) = adapter
        .tensor_bytes(&layer.lora_a_key)
        .ok_or_else(|| EngineError::MissingWeight(layer.lora_a_key.clone()))?;
    let (b_info, b_raw) = adapter
        .tensor_bytes(&layer.lora_b_key)
        .ok_or_else(|| EngineError::MissingWeight(layer.lora_b_key.clone()))?;
    let a_bf16 = tensor_to_bf16_bytes(&layer.lora_a_key, &a_info.dtype, a_raw)?;
    let b_bf16 = tensor_to_bf16_bytes(&layer.lora_b_key, &b_info.dtype, b_raw)?;
    let a = slot.stage_bytes(&a_bf16)?;
    let b = slot.stage_bytes(&b_bf16)?;
    Ok(Some(LoraBranch {
        a,
        b,
        rank: layer.rank,
        in_features: layer.in_features,
        out_features: layer.out_features,
        col_offset: 0,
        scale: layer.scale * adapter.strength(),
    }))
}

fn loaded_lora_slice(opt: &Option<LoadedLora>) -> &[LoraBranch] {
    match opt {
        Some(l) => std::slice::from_ref(&l.branch),
        None => &[],
    }
}

fn opt_lora_slice(opt: &Option<LoraBranch>) -> &[LoraBranch] {
    match opt {
        Some(b) => std::slice::from_ref(b),
        None => &[],
    }
}

fn interp_adaln_curve(table: &[f32], t: f32) -> [f32; 8] {
    let pos = t.clamp(0.0, 1.0) * 1024.0;
    let low = (pos.floor() as usize).min(1023);
    let w = pos - low as f32;
    let mut out = [0f32; 8];
    for i in 0..8 {
        out[i] = table[low * 8 + i] * (1.0 - w) + table[(low + 1) * 8 + i] * w;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_joint_positions(
    txt_len: usize,
    lt: usize,
    lh: usize,
    lw: usize,
    keyframes: &[KeyframeCond],
    timing: ClipTiming,
    audio_steps: usize,
) -> Vec<[f32; 3]> {
    let mut pos = Vec::new();
    for i in 0..txt_len {
        pos.push([i as f32, 0.0, 0.0]);
    }
    let cursor = txt_len as f32;
    let (row_at, col_at) = spatial_grid_coords(lh, lw);

    for k in 0..lt {
        let pt = cursor + timing.audio_ticks(timing.latent_frame(k));
        for &ry in &row_at {
            for &cx in &col_at {
                pos.push([pt, ry, cx]);
            }
        }
    }

    for kf in keyframes {
        let pt = cursor + timing.audio_ticks(kf.frame_index);
        for &ry in &row_at {
            for &cx in &col_at {
                pos.push([pt, ry, cx]);
            }
        }
    }

    if audio_steps != 0 {
        let w_low = *col_at.first().unwrap_or(&0.0);
        let w_high = *col_at.last().unwrap_or(&0.0);
        for stream_idx in 0..2 {
            let w_val = if stream_idx == 0 { w_low } else { w_high };
            for k in 0..audio_steps {
                pos.push([cursor + k as f32, 0.0, w_val]);
            }
        }
    }
    pos
}

fn spatial_grid_coords(lh: usize, lw: usize) -> (Vec<f32>, Vec<f32>) {
    let sqrt_area = ((lh * lw) as f32).sqrt();
    let make_axis = |dim: usize| {
        let ratio = dim as f32 / sqrt_area;
        let n = (dim / 2).max(1);
        (0..n)
            .map(|i| ((i as f32) * (ratio / n as f32) + (1.0 - ratio) * 0.5) * 32.0)
            .collect::<Vec<_>>()
    };
    (make_axis(lh), make_axis(lw))
}

fn build_h3_rope(positions: &[[f32; 3]], inv_freq: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0f32; positions.len() * ROPE_PAIRS];
    let mut sin = vec![0f32; positions.len() * ROPE_PAIRS];
    for (ti, p) in positions.iter().enumerate() {
        let base = ti * ROPE_PAIRS;
        for axis in 0..3 {
            for d in 0..16 {
                let angle = p[axis] * inv_freq[d];
                cos[base + axis * 16 + d] = angle.cos();
                sin[base + axis * 16 + d] = angle.sin();
            }
        }
    }
    (cos, sin)
}

fn read_f32_vec(weights: &WeightIndex, key: &str) -> Result<Vec<f32>> {
    let (_, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}
