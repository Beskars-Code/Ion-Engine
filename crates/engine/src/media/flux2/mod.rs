//! Stage-managed `FLUX.2-klein` pipeline (`4B` and `9B`, Base and Distilled)
//! implementing [`MediaPipeline`] for both Text-to-Image and multi-reference Image Editing.
//!
//! Enforces strict VRAM discipline on 16 GB desktop GPUs:
//! 1. Encode prompt (+ optional negative prompt for CFG) via layer-streamed `Qwen3ForCausalLM`
//!    (cached in host RAM LRU for instant seed re-rolls) -> drop text encoder
//! 2. If editing (`input_images` non-empty), load `AutoencoderKLFlux2` -> encode references -> drop
//! 3. Load `Flux2DiT` (adaptive GPU-resident or hybrid VRAM + PCIe 5.0 block streaming) ->
//!    empirical-mu FlowMatch Euler denoising with live `x0_hat` previews
//! 4. Ensure VAE headroom (evicting cached DiT only when needed) -> `AutoencoderKLFlux2` decode -> PNG

pub mod dit;
pub mod text_encoder;
pub mod vae;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_hal::{Context, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::MediaLinearRunner;
use ion_model::{Flux2TransformerConfig, Flux2VaeConfig, ModelManifest, Qwen3VlTextConfig};

use self::dit::{Flux2DiT, build_flux2_rope_tables};
use self::text_encoder::{Flux2PromptCache, Flux2TextEncoder};
use self::vae::Flux2Vae;
use crate::error::{EngineError, Result};
use crate::media::codec::{encode_latent_preview_png, resize_image};
use crate::media::scheduler::{FlowMatchConfig, FlowMatchEulerScheduler};
use crate::media::streaming::{GpuBuffer, f32_to_bf16_bytes};
use crate::media::{
    ImageBuffer, ImageOutput, ImageRequest, MediaPipeline, ProgressCallback, ProgressEvent,
    ProgressStage, check_cancelled, resolve_registered_lora,
};

/// Maximum area for conditioning reference images (`1024 x 1024`, matches Diffusers FLUX.2 Klein).
const MAX_CONDITION_IMAGE_AREA: u64 = 1024 * 1024;
/// Minimum free VRAM required before loading `AutoencoderKLFlux2` without evicting a warm DiT.
const MIN_FREE_VRAM_FOR_VAE: u64 = 2_600_000_000;

type DitCacheKey = Option<(PathBuf, u32)>;

pub struct Flux2KleinPipeline {
    manifest: ModelManifest,
    ctx: Arc<Context>,
    stream: Stream,
    ops: KernelOps,
    linear: MediaLinearRunner,
    prompt_cache: Flux2PromptCache,
    cached_dit: Option<(DitCacheKey, Flux2DiT)>,
    active_vram: u64,
    total_vram: u64,
}

impl Flux2KleinPipeline {
    pub fn open(manifest: ModelManifest, ctx: Arc<Context>) -> Result<Self> {
        let stream = Stream::new()?;
        let ops = KernelOps::load()?;
        let linear = MediaLinearRunner::new()?;
        let mut pipe = Self {
            manifest,
            ctx,
            stream,
            ops,
            linear,
            prompt_cache: Flux2PromptCache::new(8),
            cached_dit: None,
            active_vram: 0,
            total_vram: 0,
        };
        pipe.sample_vram_bytes();
        Ok(pipe)
    }

    fn free_vram_bytes(&self) -> u64 {
        self.ctx.memory_info().map_or(0, |(free, _)| free as u64)
    }

    fn evict_cached_dit_if_tight(&mut self, min_free_bytes: u64) -> Result<()> {
        if self.cached_dit.is_some() && self.free_vram_bytes() < min_free_bytes {
            self.cached_dit = None;
            self.ctx.synchronize()?;
        }
        Ok(())
    }

    fn sample_vram_bytes(&mut self) -> u64 {
        if let Ok((free, total)) = self.ctx.memory_info() {
            self.active_vram = total.saturating_sub(free) as u64;
            self.total_vram = total as u64;
        }
        self.active_vram
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        cb: Option<&ProgressCallback>,
        started: Instant,
        stage: ProgressStage,
        step: u32,
        total: u32,
        msg: impl Into<String>,
        preview_b64: Option<String>,
    ) {
        let vram = self.sample_vram_bytes();
        if let Some(cb) = cb {
            cb(ProgressEvent {
                stage,
                step,
                total_steps: total,
                vram_used_mib: vram / (1024 * 1024),
                vram_total_mib: self.total_vram / (1024 * 1024),
                elapsed_ms: started.elapsed().as_millis() as u64,
                message: msg.into(),
                preview_b64,
            });
        }
    }
}

impl MediaPipeline for Flux2KleinPipeline {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    fn active_vram_bytes(&self) -> u64 {
        self.active_vram
    }

    fn generate_image(
        &mut self,
        req: &ImageRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageOutput> {
        let res = self.generate_image_inner(req, on_progress, cancel);
        if res.is_err() {
            self.cached_dit = None;
        }
        let _ = self.ops.release_scratch(&self.stream);
        let _ = self.ctx.synchronize();
        self.sample_vram_bytes();
        res
    }
}

impl Flux2KleinPipeline {
    fn generate_image_inner(
        &mut self,
        req: &ImageRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageOutput> {
        req.validate(&self.manifest)?;
        let lora_path = resolve_registered_lora(&self.manifest, req.lora.as_deref())?;
        let lora_key = lora_path.map(|path| (path, req.lora_strength.to_bits()));
        check_cancelled(cancel)?;
        let started = Instant::now();

        let dit_cfg =
            Flux2TransformerConfig::from_json(&self.manifest.read_component_json("transformer")?)?;
        let vae_cfg = Flux2VaeConfig::from_json(&self.manifest.read_component_json("vae")?)?;
        let te_cfg =
            Qwen3VlTextConfig::from_json(&self.manifest.read_component_json("text_encoder")?)?;

        let expected_joint_dim = te_cfg.hidden_size * 3;
        if expected_joint_dim != dit_cfg.joint_attention_dim {
            return Err(EngineError::InvalidWeight {
                name: "text_encoder/transformer".into(),
                detail: format!(
                    "3 * text_encoder.hidden_size ({expected_joint_dim}) != transformer.joint_attention_dim ({})",
                    dit_cfg.joint_attention_dim
                ),
            });
        }
        if vae_cfg.patch_channels() != dit_cfg.in_channels
            || vae_cfg.patch_channels() != dit_cfg.effective_out_channels()
        {
            return Err(EngineError::InvalidWeight {
                name: "vae/transformer".into(),
                detail: format!(
                    "VAE patch_channels {} incompatible with transformer in/out ({}/{})",
                    vae_cfg.patch_channels(),
                    dit_cfg.in_channels,
                    dit_cfg.effective_out_channels()
                ),
            });
        }

        let tok_comp = self.manifest.component("tokenizer")?;
        let tok_rel = tok_comp
            .path
            .as_deref()
            .ok_or_else(|| EngineError::InvalidMediaRequest("missing tokenizer path".into()))?;
        let tok_path = self.manifest.resolve_path(tok_rel);

        // Stage 1: Encode prompt (+ negative prompt for CFG when guidance_scale > 1.0).
        let use_cfg = req.guidance_scale > 1.0 && !dit_cfg.guidance_embeds;
        let neg_str = req.negative_prompt.as_deref().unwrap_or("");
        let cached_pos = self.prompt_cache.get(&req.prompt);
        let cached_neg = if use_cfg {
            self.prompt_cache.get(neg_str)
        } else {
            None
        };

        let (pos_embeds, neg_embeds) = match (cached_pos, use_cfg, cached_neg) {
            (Some(pos), false, _) => {
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::EncodingPrompt,
                    0,
                    req.steps,
                    "Prompt cache hit",
                    None,
                );
                (pos, None)
            }
            (Some(pos), true, Some(neg)) => {
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::EncodingPrompt,
                    0,
                    req.steps,
                    "Prompt cache hit",
                    None,
                );
                (pos, Some(neg))
            }
            (pos_opt, need_neg, neg_opt) => {
                self.evict_cached_dit_if_tight(2_200_000_000)?;
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::EncodingPrompt,
                    0,
                    req.steps,
                    "Encoding prompt with Qwen3",
                    None,
                );
                let te_paths = self.manifest.component_weight_paths("text_encoder")?;
                let te = Flux2TextEncoder::open(te_cfg, &tok_path, &te_paths)?;
                let pos = match pos_opt {
                    Some(p) => p,
                    None => {
                        let p = te.encode(&self.ops, &self.linear, &self.stream, &req.prompt)?;
                        self.prompt_cache.insert(&req.prompt, p.clone());
                        p
                    }
                };
                check_cancelled(cancel)?;
                let neg = if need_neg {
                    match neg_opt {
                        Some(n) => Some(n),
                        None => {
                            let n = te.encode(&self.ops, &self.linear, &self.stream, neg_str)?;
                            self.prompt_cache.insert(neg_str, n.clone());
                            Some(n)
                        }
                    }
                } else {
                    None
                };
                drop(te);
                self.ctx.synchronize()?;
                (pos, neg)
            }
        };
        check_cancelled(cancel)?;

        // Stage 2: Encode optional reference images for editing (`AutoencoderKLFlux2`).
        let mut ref_bf16_chunks: Vec<Vec<u8>> = Vec::with_capacity(req.input_images.len());
        let mut ref_hws: Vec<(usize, usize)> = Vec::with_capacity(req.input_images.len());
        if !req.input_images.is_empty() {
            self.evict_cached_dit_if_tight(MIN_FREE_VRAM_FOR_VAE)?;
            self.emit(
                on_progress,
                started,
                ProgressStage::EncodingImages,
                0,
                req.steps,
                format!("Encoding {} reference image(s)", req.input_images.len()),
                None,
            );
            let vae_paths = self.manifest.component_weight_paths("vae")?;
            let vae = Flux2Vae::open(vae_cfg.clone(), &vae_paths)?;
            let scale = vae_cfg.total_scale_factor();
            let patch_ch = vae_cfg.patch_channels();
            for img in &req.input_images {
                check_cancelled(cancel)?;
                let aligned = align_reference_image(img)?;
                let rh = (aligned.height as usize) / scale;
                let rw = (aligned.width as usize) / scale;
                let chw = vae.encode(&self.ops, &self.linear, &self.stream, &aligned)?;
                let hwc = chw_to_hwc(&chw, patch_ch, rh, rw);
                ref_bf16_chunks.push(f32_to_bf16_bytes(&hwc));
                ref_hws.push((rh, rw));
            }
            drop(vae);
            self.ctx.synchronize()?;
        }

        // Stage 3: Load (or reuse) Flux2DiT and run empirical-mu FlowMatch Euler denoising.
        if self
            .cached_dit
            .as_ref()
            .is_none_or(|(key, _)| *key != lora_key)
        {
            self.cached_dit = None;
            self.emit(
                on_progress,
                started,
                ProgressStage::LoadingTransformer,
                0,
                req.steps,
                "Loading FLUX.2 transformer",
                None,
            );
            let dit_paths = self.manifest.component_weight_paths("transformer")?;
            let free = self.free_vram_bytes();
            let selection = lora_key
                .as_ref()
                .map(|(path, strength)| (path.as_path(), f32::from_bits(*strength)));
            let dit = Flux2DiT::open(dit_cfg.clone(), &dit_paths, free, selection)?;
            self.cached_dit = Some((lora_key, dit));
        }

        let scale = vae_cfg.total_scale_factor();
        let patch_ch = vae_cfg.patch_channels();
        let lh = (req.height as usize) / scale;
        let lw = (req.width as usize) / scale;
        let target_tokens = lh * lw;
        let ref_tokens: usize = ref_hws.iter().map(|&(h, w)| h * w).sum();
        let img_len = target_tokens + ref_tokens;
        let txt_len = pos_embeds.seq_len;

        // Precompute 4D RoPE tables on GPU once for the entire denoising loop.
        let (rope_cos_h, rope_sin_h) = build_flux2_rope_tables(
            &dit_cfg.axes_dims_rope,
            dit_cfg.rope_theta,
            txt_len,
            (lh, lw),
            &ref_hws,
        );
        let rope_cos_gpu = GpuBuffer::from_f32(&rope_cos_h)?;
        let rope_sin_gpu = GpuBuffer::from_f32(&rope_sin_h)?;

        // Initial Gaussian latent noise via GPU Philox RNG (`[target_tokens, 128]` F32).
        let lat_elems = target_tokens * patch_ch;
        let noise_gpu = GpuBuffer::alloc(lat_elems * 4)?;
        unsafe {
            self.ops
                .philox_randn_f32(&self.stream, noise_gpu.ptr(), lat_elems as u64, req.seed)?;
        }

        let scheduler = FlowMatchEulerScheduler::new(FlowMatchConfig::flux2_klein());
        let schedule = scheduler.build_flux2_schedule(req.steps as usize, target_tokens);
        let total_steps = schedule.steps() as u32;

        let image_gpu = GpuBuffer::alloc(img_len * patch_ch * 2)?;
        let ref_tail_bf16: Vec<u8> = ref_bf16_chunks.into_iter().flatten().collect();
        unsafe {
            image_gpu
                .ptr()
                .offset(lat_elems * 2)
                .copy_from_host(&ref_tail_bf16)?;
        }
        let velocity_gpu = GpuBuffer::alloc(lat_elems * 2)?;
        let preview_gpu = on_progress
            .map(|_| GpuBuffer::alloc(lat_elems * 4))
            .transpose()?;
        let (_, dit) = self.cached_dit.as_ref().expect("cached_dit loaded");
        let workspace = dit.workspace(
            &self.stream,
            txt_len,
            img_len,
            target_tokens,
            rope_cos_gpu.ptr(),
            rope_sin_gpu.ptr(),
        )?;
        let timestep_inputs = dit.timestep_inputs(&schedule.timesteps)?;
        let guidance =
            dit.guidance_embedding(&self.ops, &self.linear, &self.stream, req.guidance_scale)?;
        let text = dit.project_text(
            &self.ops,
            &self.linear,
            &self.stream,
            &pos_embeds.hidden_bf16,
            txt_len,
        )?;
        let uncond = neg_embeds
            .as_ref()
            .map(|neg| -> Result<_> {
                let text = dit.project_text(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    &neg.hidden_bf16,
                    txt_len,
                )?;
                Ok((text, GpuBuffer::alloc(lat_elems * 2)?))
            })
            .transpose()?;

        let (res_d, res_s) = self
            .cached_dit
            .as_ref()
            .map_or((0, 0), |(_, dit)| dit.resident_counts());
        let residency_note = if res_d == dit_cfg.num_layers && res_s == dit_cfg.num_single_layers {
            "resident".to_owned()
        } else {
            format!(
                "{}/{} blocks resident",
                res_d + res_s,
                dit_cfg.num_layers + dit_cfg.num_single_layers
            )
        };

        for step_idx in 0..schedule.steps() {
            check_cancelled(cancel)?;
            let t_step = Instant::now();
            let sigma = schedule.sigmas[step_idx];
            let dt = schedule.dt(step_idx);
            let timestep = timestep_inputs
                .ptr()
                .offset(step_idx * dit_cfg.timestep_guidance_channels * 2);

            unsafe {
                self.ops.f32_to_bf16(
                    &self.stream,
                    noise_gpu.ptr(),
                    image_gpu.ptr(),
                    lat_elems as u64,
                )?;
            }
            let (_, dit) = self.cached_dit.as_mut().expect("cached_dit loaded");
            dit.forward(
                &self.ops,
                &self.linear,
                &self.stream,
                image_gpu.ptr(),
                text.ptr(),
                timestep,
                guidance.as_ref().map(GpuBuffer::ptr),
                &workspace,
                velocity_gpu.ptr(),
            )?;
            if let Some((neg_text, neg_velocity)) = &uncond {
                check_cancelled(cancel)?;
                dit.forward(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    image_gpu.ptr(),
                    neg_text.ptr(),
                    timestep,
                    guidance.as_ref().map(GpuBuffer::ptr),
                    &workspace,
                    neg_velocity.ptr(),
                )?;
            }

            let preview = preview_gpu.as_ref().filter(|_| {
                step_idx == 0 || (step_idx + 1) % 2 == 0 || step_idx + 1 == schedule.steps()
            });
            unsafe {
                self.ops.dit_euler_step(
                    &self.stream,
                    noise_gpu.ptr(),
                    velocity_gpu.ptr(),
                    uncond.as_ref().map(|(_, velocity)| velocity.ptr()),
                    req.guidance_scale,
                    dt,
                    preview.map(GpuBuffer::ptr),
                    -sigma,
                    lat_elems as u64,
                )?;
            }
            self.stream.synchronize()?;
            let preview_b64 = if let Some(preview) = preview {
                let estimate = preview.read_f32(lat_elems)?;
                encode_latent_preview_png(&estimate, lh, lw, patch_ch, 256)
                    .map(|png| BASE64.encode(&png))
            } else {
                None
            };

            self.emit(
                on_progress,
                started,
                ProgressStage::Denoising,
                (step_idx + 1) as u32,
                total_steps,
                format!(
                    "Step {}/{} ({:.2}s, {residency_note})",
                    step_idx + 1,
                    total_steps,
                    t_step.elapsed().as_secs_f32()
                ),
                preview_b64,
            );
        }

        let latents_hwc = noise_gpu.read_f32(lat_elems)?;
        drop((
            noise_gpu,
            workspace,
            timestep_inputs,
            image_gpu,
            velocity_gpu,
            preview_gpu,
            guidance,
            text,
            uncond,
        ));
        drop(rope_cos_gpu);
        drop(rope_sin_gpu);
        let _ = self.ops.release_scratch(&self.stream);

        // Stage 4: Decode packed `[128, lh, lw]` latents into RGBA8 image.
        self.evict_cached_dit_if_tight(MIN_FREE_VRAM_FOR_VAE)?;
        check_cancelled(cancel)?;
        self.emit(
            on_progress,
            started,
            ProgressStage::LoadingVae,
            total_steps,
            total_steps,
            "Decoding image with FLUX.2 VAE",
            None,
        );

        let latents_chw = hwc_to_chw(&latents_hwc, patch_ch, lh, lw);
        let vae_paths = self.manifest.component_weight_paths("vae")?;
        let vae = Flux2Vae::open(vae_cfg, &vae_paths)?;
        let image = vae.decode(
            &self.ops,
            &self.linear,
            &self.stream,
            &latents_chw,
            lh,
            lw,
            cancel,
        )?;
        drop(vae);
        self.ctx.synchronize()?;

        self.emit(
            on_progress,
            started,
            ProgressStage::Saving,
            total_steps,
            total_steps,
            format!("Done in {:.2}s", started.elapsed().as_secs_f32()),
            None,
        );

        Ok(ImageOutput {
            image,
            seed: req.seed,
            steps: req.steps,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }
}

fn align_reference_image(img: &ImageBuffer) -> Result<ImageBuffer> {
    let area = (img.width as u64) * (img.height as u64);
    let (mut w, mut h) = if area > MAX_CONDITION_IMAGE_AREA {
        let ratio = (MAX_CONDITION_IMAGE_AREA as f64 / area as f64).sqrt();
        (
            ((img.width as f64 * ratio) as u32).max(16),
            ((img.height as f64 * ratio) as u32).max(16),
        )
    } else {
        (img.width, img.height)
    };
    w = (w / 16).max(1) * 16;
    h = (h / 16).max(1) * 16;
    if w == img.width && h == img.height {
        Ok(img.clone())
    } else {
        resize_image(img, w, h)
    }
}

fn chw_to_hwc(chw: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; hw * c];
    for ch in 0..c {
        let src_plane = &chw[ch * hw..(ch + 1) * hw];
        for p in 0..hw {
            out[p * c + ch] = src_plane[p];
        }
    }
    out
}

fn hwc_to_chw(hwc: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; c * hw];
    for p in 0..hw {
        let src_row = &hwc[p * c..(p + 1) * c];
        for ch in 0..c {
            out[ch * hw + p] = src_row[ch];
        }
    }
    out
}
