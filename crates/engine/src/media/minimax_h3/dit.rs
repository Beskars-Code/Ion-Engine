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
    AdalnGateAddArgs, AdalnModulateArgs, AttentionMaskMode, DenseSdpaArgs, RmsNormArgs,
    RopeTableArgs,
};
use ion_model::{LoraAdapter, LoraTargetMapping, MiniMaxH3DiTConfig, WeightIndex};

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

/// Output velocities from one `MiniMax-H3` DiT step.
pub struct H3StepVelocities {
    /// Video patch velocity `[lt * (lh/2) * (lw/2), 96]` F32.
    pub video_patches_f32: Vec<f32>,
    /// Stereo audio velocity `[2 * audio_steps, 32]` F32 (empty when audio disabled).
    pub audio_f32: Vec<f32>,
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
    pub fn refine_text(
        &self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        txt_bf16: &[u8],
        txt_len: usize,
    ) -> Result<Vec<u8>> {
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
        out.read_to_vec(txt_len * h * 2)
    }

    /// Executes one full 50-layer denoising step over `[text; video; cond_frames; audio]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &mut self,
        ops: &KernelOps,
        linear: &MediaLinearRunner,
        stream: &Stream,
        refined_txt_bf16: &[u8],
        txt_len: usize,
        video_patches_f32: &[f32],
        lt: usize,
        lh: usize,
        lw: usize,
        keyframes: &[KeyframeCond],
        audio_f32: &[f32],
        audio_steps: usize,
        sigma_video: f32,
        sigma_audio: f32,
    ) -> Result<H3StepVelocities> {
        let h = self.cfg.hidden_size;
        if lh % self.cfg.patch_size[1] != 0 || lw % self.cfg.patch_size[2] != 0 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "latent grid {lh}x{lw} not divisible by patch_size {:?}",
                self.cfg.patch_size
            )));
        }
        let ph = lh / self.cfg.patch_size[1];
        let pw = lw / self.cfg.patch_size[2];
        let vid_tokens = lt * ph * pw;
        let cond_tokens: usize = keyframes.iter().map(|_| ph * pw).sum();
        let aud_tokens = if audio_f32.is_empty() {
            0
        } else {
            audio_steps * 2
        };
        let total_tokens = txt_len + vid_tokens + cond_tokens + aud_tokens;

        // 1. Validate every input slice against projected dimensions before GPU upload.
        let vid_patch_dim = self.cfg.latents_dim
            * self.cfg.patch_size[0]
            * self.cfg.patch_size[1]
            * self.cfg.patch_size[2];
        let expected_txt_bytes = txt_len.checked_mul(h * 2).ok_or_else(|| {
            EngineError::InvalidMediaRequest("refined text buffer size overflow".into())
        })?;
        if refined_txt_bf16.len() != expected_txt_bytes {
            return Err(EngineError::InvalidMediaRequest(format!(
                "refined text bytes {} != expected {expected_txt_bytes}",
                refined_txt_bf16.len()
            )));
        }
        let expected_vid_elems = vid_tokens.checked_mul(vid_patch_dim).ok_or_else(|| {
            EngineError::InvalidMediaRequest("video patch buffer size overflow".into())
        })?;
        if video_patches_f32.len() != expected_vid_elems {
            return Err(EngineError::InvalidMediaRequest(format!(
                "video patch length {} != expected {expected_vid_elems}",
                video_patches_f32.len()
            )));
        }
        let expected_kf_elems = (ph * pw).checked_mul(vid_patch_dim).ok_or_else(|| {
            EngineError::InvalidMediaRequest("keyframe patch buffer size overflow".into())
        })?;
        for kf in keyframes {
            if kf.patches_f32.len() != expected_kf_elems {
                return Err(EngineError::InvalidMediaRequest(format!(
                    "keyframe patch length {} != expected {expected_kf_elems}",
                    kf.patches_f32.len()
                )));
            }
        }
        if aud_tokens > 0 {
            let expected_aud_elems = aud_tokens
                .checked_mul(self.cfg.audio_latents_dim)
                .ok_or_else(|| {
                    EngineError::InvalidMediaRequest("audio latent buffer size overflow".into())
                })?;
            if audio_f32.len() != expected_aud_elems {
                return Err(EngineError::InvalidMediaRequest(format!(
                    "audio latent length {} != expected {expected_aud_elems}",
                    audio_f32.len()
                )));
            }
        }
        let mut all_vid_f32 = Vec::with_capacity((vid_tokens + cond_tokens) * vid_patch_dim);
        all_vid_f32.extend_from_slice(video_patches_f32);
        for kf in keyframes {
            all_vid_f32.extend_from_slice(&kf.patches_f32);
        }
        let v_in = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&all_vid_f32))?;
        let v_emb = GpuBuffer::alloc((vid_tokens + cond_tokens) * h * 2)?;
        unsafe {
            linear.forward(
                ops,
                stream,
                &self.video_patch_proj.weight,
                v_in.ptr(),
                v_emb.ptr(),
                vid_tokens + cond_tokens,
                &[],
            )?;
        }

        let (a_in, a_emb) = if aud_tokens > 0 {
            let aud_proj = self
                .audio_patch_proj
                .as_ref()
                .ok_or_else(|| EngineError::MissingWeight(self.k("audio_patch_proj.weight")))?;
            let a_in = GpuBuffer::from_bytes(&f32_to_bf16_bytes(audio_f32))?;
            let out = GpuBuffer::alloc(aud_tokens * h * 2)?;
            unsafe {
                linear.forward(
                    ops,
                    stream,
                    &aud_proj.weight,
                    a_in.ptr(),
                    out.ptr(),
                    aud_tokens,
                    &[],
                )?;
            }
            (Some(a_in), Some(out))
        } else {
            (None, None)
        };

        // Assemble contiguous joint sequence `[text; video; cond; audio]`.
        let hidden = GpuBuffer::alloc(total_tokens * h * 2)?;
        let txt_bytes = txt_len * h * 2;
        let vc_bytes = (vid_tokens + cond_tokens) * h * 2;
        let txt_gpu = GpuBuffer::from_bytes(refined_txt_bf16)?;
        unsafe {
            hidden
                .ptr()
                .copy_from_device_async(txt_gpu.ptr(), txt_bytes, stream)?;
            hidden
                .ptr()
                .offset(txt_bytes)
                .copy_from_device_async(v_emb.ptr(), vc_bytes, stream)?;
            if let Some(ae) = &a_emb {
                hidden
                    .ptr()
                    .offset(txt_bytes + vc_bytes)
                    .copy_from_device_async(ae.ptr(), aud_tokens * h * 2, stream)?;
            }
        }
        stream.synchronize()?;
        drop((v_in, a_in, txt_gpu, v_emb, a_emb));

        // 2. Build 3-axis RoPE positions and per-token stream tags (`0=video, 1=text, 2=audio, 3=cond`).
        let positions =
            build_joint_positions(txt_len, lt, lh, lw, keyframes, audio_steps, aud_tokens > 0);
        let (cos_h, sin_h) = build_h3_rope(&positions, &self.rope_inv_freq);
        let cos_gpu = GpuBuffer::from_f32(&cos_h)?;
        let sin_gpu = GpuBuffer::from_f32(&sin_h)?;

        // Mod indices: 0=video (t_v), 1=text (t_v), 2=audio (t_a), 3=cond (t=1.0 clean).
        let mut mod_idx = Vec::with_capacity(total_tokens);
        mod_idx.resize(txt_len, 1u32);
        mod_idx.resize(txt_len + vid_tokens, 0u32);
        mod_idx.resize(txt_len + vid_tokens + cond_tokens, 3u32);
        mod_idx.resize(total_tokens, 2u32);
        let mod_idx_gpu = GpuBuffer::from_u32(&mod_idx)?;

        let t_v = 1.0 - sigma_video.max(1e-6);
        let t_a = 1.0 - sigma_audio.max(1e-6);
        let curve_v = interp_adaln_curve(&self.adaln_t_table, t_v);
        let curve_a = interp_adaln_curve(&self.adaln_t_table, t_a);
        let curve_clean = interp_adaln_curve(&self.adaln_t_table, 1.0);
        // 3 curve rows `[t_v, t_a, t_clean]` fed to `adaln_proj`.
        let mut curves = Vec::with_capacity(24);
        curves.extend_from_slice(&curve_v);
        curves.extend_from_slice(&curve_a);
        curves.extend_from_slice(&curve_clean);
        let curves_gpu = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&curves))?;

        // Reusable activation buffers for all 50 blocks (MLP chunked to cap VRAM on long clips).
        let attn_dim = self.cfg.attn_inner_dim();
        let mlp_chunk = total_tokens.min(MLP_TOKEN_CHUNK);
        let raw_mod = GpuBuffer::alloc(3 * 18 * h * 2)?;
        let mod_rows = GpuBuffer::alloc(4 * 6 * h * 2)?;
        let norm_buf = GpuBuffer::alloc(total_tokens * h * 2)?;
        let mod_buf = GpuBuffer::alloc(total_tokens * h * 2)?;
        let qkv_buf = GpuBuffer::alloc(total_tokens * 3 * attn_dim * 2)?;
        let q_buf = GpuBuffer::alloc(total_tokens * attn_dim * 2)?;
        let k_buf = GpuBuffer::alloc(total_tokens * attn_dim * 2)?;
        let v_buf = GpuBuffer::alloc(total_tokens * attn_dim * 2)?;
        let attn_buf = GpuBuffer::alloc(total_tokens * attn_dim * 2)?;
        let proj_buf = GpuBuffer::alloc(total_tokens * h * 2)?;
        let ffn_gu = GpuBuffer::alloc(mlp_chunk * 2 * self.cfg.ffn_hidden_size * 2)?;
        let ffn_act = GpuBuffer::alloc(mlp_chunk * self.cfg.ffn_hidden_size * 2)?;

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
                &hidden,
                &curves_gpu,
                &mod_idx_gpu,
                &raw_mod,
                &mod_rows,
                &norm_buf,
                &mod_buf,
                &qkv_buf,
                &q_buf,
                &k_buf,
                &v_buf,
                &attn_buf,
                &proj_buf,
                &ffn_gu,
                &ffn_act,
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
                let mut cur_view = {
                    let slot = staging.begin_pack(0)?;
                    let view = stage_dit_block(
                        &self.cfg,
                        &self.weights,
                        self.prefix,
                        self.lora.as_ref(),
                        first_tail,
                        slot,
                    )?;
                    staging.commit_copy(0)?;
                    view
                };
                for offset in 0..tail_count {
                    let cur = offset & 1;
                    let next_view = if offset + 1 < tail_count {
                        let next_slot = cur ^ 1;
                        let slot = staging.begin_pack(next_slot)?;
                        let view = stage_dit_block(
                            &self.cfg,
                            &self.weights,
                            self.prefix,
                            self.lora.as_ref(),
                            first_tail + offset + 1,
                            slot,
                        )?;
                        staging.commit_copy(next_slot)?;
                        Some(view)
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
                        &hidden,
                        &curves_gpu,
                        &mod_idx_gpu,
                        &raw_mod,
                        &mod_rows,
                        &norm_buf,
                        &mod_buf,
                        &qkv_buf,
                        &q_buf,
                        &k_buf,
                        &v_buf,
                        &attn_buf,
                        &proj_buf,
                        &ffn_gu,
                        &ffn_act,
                        cos_gpu.ptr(),
                        sin_gpu.ptr(),
                    )?;
                    staging.end_compute(cur, stream)?;
                    if let Some(nv) = next_view {
                        cur_view = nv;
                    }
                }
                staging.finish(stream)?;
                Ok(())
            })();
            self.tail_staging = Some(staging);
            tail_res?;
        }

        // 4. `final_layer`: AdaLN `[shift, scale]` -> `video_out` on video tokens + `audio_out` on audio tokens.
        self.decode_final_heads(
            ops,
            linear,
            stream,
            &hidden,
            &curves_gpu,
            txt_len,
            vid_tokens,
            cond_tokens,
            aud_tokens,
        )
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
        curves_gpu: &GpuBuffer,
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
            linear.forward(
                ops,
                stream,
                &block.adaln_w,
                curves_gpu.ptr(),
                raw_mod.ptr(),
                3,
                &[],
            )?;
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
        hidden: &GpuBuffer,
        curves_gpu: &GpuBuffer,
        txt_len: usize,
        vid_tokens: usize,
        cond_tokens: usize,
        aud_tokens: usize,
    ) -> Result<H3StepVelocities> {
        let h = self.cfg.hidden_size;
        let final_mod = GpuBuffer::alloc(2 * 2 * h * 2)?; // curve 0 (video), curve 1 (audio)
        unsafe {
            linear.forward(
                ops,
                stream,
                &self.final_adaln.weight,
                curves_gpu.ptr(),
                final_mod.ptr(),
                2,
                &[],
            )?;
        }

        let v_ptr = hidden.ptr().offset(txt_len * h * 2);
        let v_norm = GpuBuffer::alloc(vid_tokens * h * 2)?;
        let v_mod = GpuBuffer::alloc(vid_tokens * h * 2)?;
        let v_bf16 = GpuBuffer::alloc(vid_tokens * 96 * 2)?;
        let v_f32 = GpuBuffer::alloc(vid_tokens * 96 * 4)?;
        unsafe {
            ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x: v_ptr,
                    weight: self.final_norm.ptr(),
                    out: v_norm.ptr(),
                    rows: vid_tokens as u32,
                    dim: h as u32,
                    eps: self.cfg.final_norm_eps,
                },
            )?;
            ops.adaln_modulate_bf16(
                stream,
                &AdalnModulateArgs {
                    x_norm: v_norm.ptr(),
                    scale: final_mod.ptr().offset(h * 2),
                    shift: Some(final_mod.ptr()),
                    mod_indices: None,
                    out: v_mod.ptr(),
                    tokens: vid_tokens as u32,
                    dim: h as u32,
                    mod_stride: (2 * h) as u32,
                },
            )?;
            linear.forward(
                ops,
                stream,
                &self.video_out.weight,
                v_mod.ptr(),
                v_bf16.ptr(),
                vid_tokens,
                &[],
            )?;
            ops.bf16_to_f32(stream, v_bf16.ptr(), v_f32.ptr(), (vid_tokens * 96) as u64)?;
        }

        let audio_f32 = if aud_tokens > 0 {
            let aud_out_w = self.audio_out.as_ref().ok_or_else(|| {
                EngineError::MissingWeight(self.k("final_layer.audio_out.weight"))
            })?;
            let a_ptr = hidden
                .ptr()
                .offset((txt_len + vid_tokens + cond_tokens) * h * 2);
            let a_norm = GpuBuffer::alloc(aud_tokens * h * 2)?;
            let a_mod = GpuBuffer::alloc(aud_tokens * h * 2)?;
            let a_bf16 = GpuBuffer::alloc(aud_tokens * 32 * 2)?;
            let a_f32 = GpuBuffer::alloc(aud_tokens * 32 * 4)?;
            let a_shift = final_mod.ptr().offset(2 * h * 2);
            let a_scale = final_mod.ptr().offset(3 * h * 2);
            unsafe {
                ops.rmsnorm(
                    stream,
                    RmsNormArgs {
                        x: a_ptr,
                        weight: self.final_norm.ptr(),
                        out: a_norm.ptr(),
                        rows: aud_tokens as u32,
                        dim: h as u32,
                        eps: self.cfg.final_norm_eps,
                    },
                )?;
                ops.adaln_modulate_bf16(
                    stream,
                    &AdalnModulateArgs {
                        x_norm: a_norm.ptr(),
                        scale: a_scale,
                        shift: Some(a_shift),
                        mod_indices: None,
                        out: a_mod.ptr(),
                        tokens: aud_tokens as u32,
                        dim: h as u32,
                        mod_stride: (2 * h) as u32,
                    },
                )?;
                linear.forward(
                    ops,
                    stream,
                    &aud_out_w.weight,
                    a_mod.ptr(),
                    a_bf16.ptr(),
                    aud_tokens,
                    &[],
                )?;
                ops.bf16_to_f32(stream, a_bf16.ptr(), a_f32.ptr(), (aud_tokens * 32) as u64)?;
            }
            stream.synchronize()?;
            a_f32.read_f32(aud_tokens * 32)?
        } else {
            stream.synchronize()?;
            Vec::new()
        };
        let video_patches_f32 = v_f32.read_f32(vid_tokens * 96)?;

        Ok(H3StepVelocities {
            video_patches_f32,
            audio_f32,
        })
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

fn build_joint_positions(
    txt_len: usize,
    lt: usize,
    lh: usize,
    lw: usize,
    keyframes: &[KeyframeCond],
    audio_steps: usize,
    has_audio: bool,
) -> Vec<[f32; 3]> {
    let mut pos = Vec::new();
    for i in 0..txt_len {
        pos.push([i as f32, 0.0, 0.0]);
    }
    let cursor = txt_len as f32;
    let (row_at, col_at) = spatial_grid_coords(lh, lw);

    let mut t_acc = 0.0f32;
    for k in 0..lt {
        let pt = cursor + t_acc;
        for &ry in &row_at {
            for &cx in &col_at {
                pos.push([pt, ry, cx]);
            }
        }
        let frames_per_tok = if k % 5 == 0 { 1.0f32 } else { 4.0f32 };
        t_acc += (5.0 / 3.0) * frames_per_tok;
    }

    for kf in keyframes {
        let pt = cursor + (5.0 / 3.0) * (kf.frame_index as f32);
        for &ry in &row_at {
            for &cx in &col_at {
                pos.push([pt, ry, cx]);
            }
        }
    }

    if has_audio {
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
