//! Stage-managed `Qwen-Image-2.1` pipeline implementing [`MediaPipeline`].
//!
//! Enforces Rule 2 on 16 GB VRAM by executing one stage at a time:
//! 1. Load & run `Qwen3-VL-8B` (layer-streamed) -> drop
//! 2. If editing (`input_images` non-empty), load `AutoencoderKLQwenImage21` -> encode -> drop
//! 3. Load `QwenImage21DiT` (7.12 GB FP8 + optional 4-step Turbo LoRA) -> FlowMatch denoise -> drop
//! 4. Load `AutoencoderKLQwenImage21` -> decode RGBA8 PNG -> drop

pub mod dit;
pub mod vae;

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const HIRES_PIXEL_THRESHOLD: u64 = 4_500_000;
const HIRES_REFINE_START_SIGMA: f32 = 0.48;
const TEACACHE_THRESHOLD: f32 = 0.055;

fn disable_hires() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("ION_NO_HIRES")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

fn disable_teacache() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("ION_NO_TEACACHE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_hal::{Context, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::MediaLinearRunner;
use ion_model::{ModelManifest, Qwen3VlConfig, QwenImage21Config, QwenImage21VaeConfig};

use self::dit::{FirstBlockCache, QwenImage21DiT};
use self::vae::QwenImage21Vae;
use crate::error::{EngineError, Result};
use crate::media::codec::{encode_latent_preview_png, resize_image};
use crate::media::qwen3_vl::{PromptCache, Qwen3VlEncoder, Qwen3VlPromptStyle};
use crate::media::scheduler::{
    FlowMatchConfig, FlowMatchEulerScheduler, NoiseScheduler, blend_true_cfg,
};
use crate::media::streaming::GpuBuffer;
use crate::media::{
    ImageOutput, ImageRequest, MediaPipeline, ProgressCallback, ProgressEvent, ProgressStage,
    check_cancelled, resolve_registered_lora,
};

type DitCacheKey = (Option<PathBuf>, u32);

pub struct QwenImage21Pipeline {
    manifest: ModelManifest,
    ctx: Arc<Context>,
    stream: Stream,
    ops: KernelOps,
    linear: MediaLinearRunner,
    prompt_cache: PromptCache,
    cached_dit: Option<(DitCacheKey, QwenImage21DiT)>,
    active_vram: u64,
    total_vram: u64,
}

impl QwenImage21Pipeline {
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
            prompt_cache: PromptCache::new(8),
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

impl MediaPipeline for QwenImage21Pipeline {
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

impl QwenImage21Pipeline {
    fn generate_image_inner(
        &mut self,
        req: &ImageRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageOutput> {
        req.validate(&self.manifest)?;
        check_cancelled(cancel)?;
        let started = Instant::now();

        let dit_cfg =
            QwenImage21Config::from_json(&self.manifest.read_component_json("transformer")?)?;
        let vae_cfg = QwenImage21VaeConfig::from_json(&self.manifest.read_component_json("vae")?)?;
        let te_cfg = Qwen3VlConfig::from_json(&self.manifest.read_component_json("text_encoder")?)?;
        if te_cfg.text_config.hidden_size != dit_cfg.context_in_dim {
            return Err(EngineError::InvalidWeight {
                name: "text_encoder/transformer".into(),
                detail: format!(
                    "text_encoder hidden_size {} != transformer context_in_dim {}",
                    te_cfg.text_config.hidden_size, dit_cfg.context_in_dim
                ),
            });
        }
        if vae_cfg.z_dim != dit_cfg.in_channels || vae_cfg.z_dim != dit_cfg.out_channels {
            return Err(EngineError::InvalidWeight {
                name: "vae/transformer".into(),
                detail: format!(
                    "vae z_dim {} incompatible with transformer in/out channels ({}/{})",
                    vae_cfg.z_dim, dit_cfg.in_channels, dit_cfg.out_channels
                ),
            });
        }

        let tok_comp = self.manifest.component("tokenizer")?;
        let tok_rel = tok_comp
            .path
            .as_deref()
            .ok_or_else(|| EngineError::InvalidMediaRequest("missing tokenizer path".into()))?;
        let tok_path = self.manifest.resolve_path(tok_rel);

        // Pre-align input images once to multiples of 32 within `[384^2, 768^2]` so that
        // Qwen3-VL ViT merged tokens (stride 32) and VAE latents (stride 16) satisfy the
        // exact 4:1 ratio (`_IMG_TOKENS_PER_SLOT = 4`).
        let mut aligned_inputs = Vec::with_capacity(req.input_images.len());
        for img in &req.input_images {
            let (tw, th) = align_condition_image_dims(img.width, img.height);
            aligned_inputs.push(crate::media::codec::resize_image(img, tw, th)?);
        }

        // Stage 1: Encode prompt (+ optional reference images) via layer-streamed Qwen3-VL-8B
        // with bounded host-RAM LRU caching for instant seed re-rolls.
        let style = Qwen3VlPromptStyle::QwenImage21;
        let cached_pos = self.prompt_cache.get(&req.prompt, &aligned_inputs, style);
        let need_neg = req.guidance_scale > 1.0;
        let neg_str = req.negative_prompt.as_deref().unwrap_or("");
        let cached_neg = if need_neg {
            self.prompt_cache.get(neg_str, &aligned_inputs, style)
        } else {
            None
        };
        let (pos_cond, neg_cond) = match (cached_pos, need_neg, cached_neg) {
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
            (cached_pos, _, cached_neg) => {
                // Keep warm resident DiT across prompt encoding when at least 2.4 GiB stays free.
                self.evict_cached_dit_if_tight(2_400_000_000)?;
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::LoadingEncoder,
                    0,
                    req.steps,
                    "Loading Qwen3-VL-8B",
                    None,
                );
                let te_weights = self.manifest.component_weight_paths("text_encoder")?;
                let te_layers = self.manifest.component("text_encoder")?.num_layers_override;
                let encoder = Qwen3VlEncoder::open(te_cfg, &tok_path, &te_weights, te_layers)?;
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::EncodingPrompt,
                    0,
                    req.steps,
                    "Encoding prompt",
                    None,
                );
                let pos = match cached_pos {
                    Some(p) => p,
                    None => {
                        let encoded = encoder.encode(
                            &self.ops,
                            &self.linear,
                            &self.stream,
                            &req.prompt,
                            &aligned_inputs,
                            style,
                        )?;
                        self.prompt_cache.insert(
                            &req.prompt,
                            &aligned_inputs,
                            style,
                            encoded.clone(),
                        );
                        encoded
                    }
                };
                let neg = if need_neg {
                    match cached_neg {
                        Some(n) => Some(n),
                        None => {
                            let encoded = encoder.encode(
                                &self.ops,
                                &self.linear,
                                &self.stream,
                                neg_str,
                                &aligned_inputs,
                                style,
                            )?;
                            self.prompt_cache.insert(
                                neg_str,
                                &aligned_inputs,
                                style,
                                encoded.clone(),
                            );
                            Some(encoded)
                        }
                    }
                } else {
                    None
                };
                drop(encoder);
                self.ctx.synchronize()?;
                (pos, neg)
            }
        };

        // Stage 2: Encode optional reference input images through VAE.
        check_cancelled(cancel)?;
        let vae_weights = self.manifest.component_weight_paths("vae")?;
        let mut cond_latents = Vec::new();
        if !aligned_inputs.is_empty() {
            self.evict_cached_dit_if_tight(2_600_000_000)?;
            self.emit(
                on_progress,
                started,
                ProgressStage::EncodingImages,
                0,
                req.steps,
                "Input VAE",
                None,
            );
            let vae = QwenImage21Vae::open(vae_cfg.clone(), &vae_weights)?;
            for aligned in &aligned_inputs {
                check_cancelled(cancel)?;
                let lat_chw = vae.encode(&self.ops, &self.linear, &self.stream, aligned)?;
                let (ch_h, ch_w) = (
                    (aligned.height / 16) as usize,
                    (aligned.width / 16) as usize,
                );
                let packed = chw_to_hwc(&lat_chw, vae_cfg.z_dim, ch_h, ch_w);
                cond_latents.push((packed, ch_h, ch_w));
            }
            drop(vae);
            self.ctx.synchronize()?;
        }

        // Stage 3: Load (or reuse warm resident) DiT (+ optional Turbo LoRA) and run FlowMatch loop.
        check_cancelled(cancel)?;
        let lh = (req.height as usize) / vae_cfg.scale_factor_spatial;
        let lw = (req.width as usize) / vae_cfg.scale_factor_spatial;
        let target_tokens = lh * lw;

        let dit_weights = self.manifest.component_weight_paths("transformer")?;
        let lora_path = resolve_registered_lora(&self.manifest, req.lora.as_deref())?;
        let lora_ref = lora_path.as_deref().map(|p| (p, req.lora_strength));
        let dit_key: DitCacheKey = (lora_path.clone(), req.lora_strength.to_bits());
        if self.cached_dit.as_ref().is_some_and(|(k, _)| *k != dit_key) {
            self.cached_dit = None;
            self.ctx.synchronize()?;
        }

        // Sum the exact positive and optional negative prefix K/V cache lengths AND
        // request-dependent DiT activation buffers (which scale with prefix + target tokens).
        let cond_latent_tokens: usize = cond_latents.iter().map(|(_, h, w)| h * w).sum();
        let prefix_len_for = |seq_len: usize, pad_mask: &[bool]| -> u64 {
            let slots = pad_mask.iter().filter(|&&b| b).count();
            (seq_len.saturating_sub(slots)).saturating_add(cond_latent_tokens.max(slots * 4)) as u64
        };
        let pos_prefix_tokens = prefix_len_for(pos_cond.seq_len, &pos_cond.image_pad_mask);
        let neg_prefix_tokens = neg_cond
            .as_ref()
            .map_or(0u64, |neg| prefix_len_for(neg.seq_len, &neg.image_pad_mask));
        let hidden = dit_cfg.hidden_dim() as u64;
        let prefix_kv_bytes = pos_prefix_tokens
            .saturating_add(neg_prefix_tokens)
            .saturating_mul(hidden)
            .saturating_mul(4) // K + V in BF16 (2 bytes each)
            .saturating_mul(dit_cfg.num_layers as u64);
        // Per-step activations in `QwenImage21DiT::forward_step`: hidden, norm/proj, mod,
        // Q/K/V, attn, plus cached K/V staging (9 * d BF16 per token) and bounded 4096-token
        // chunked SwiGLU MLP workspace (`3 * mlp_ratio * d * 2` bytes per chunk token).
        let peak_active_tokens = pos_prefix_tokens
            .max(neg_prefix_tokens)
            .saturating_add(target_tokens as u64);
        let mlp_chunk_tokens = peak_active_tokens.min(4096);
        let mlp_workspace_bytes = mlp_chunk_tokens
            .saturating_mul(hidden)
            .saturating_mul((3 * dit_cfg.mlp_ratio) as u64)
            .saturating_mul(2);
        let dit_activation_bytes = peak_active_tokens
            .saturating_mul(hidden)
            .saturating_mul(9)
            .saturating_mul(2)
            .saturating_add(mlp_workspace_bytes);
        let working_vram_required = prefix_kv_bytes
            .saturating_add(dit_activation_bytes)
            .saturating_add(512_000_000);

        let (dit, stream_blocks) = if self.cached_dit.is_some()
            && self.free_vram_bytes() >= working_vram_required
        {
            self.emit(
                on_progress,
                started,
                ProgressStage::LoadingTransformer,
                0,
                req.steps,
                "Qwen-Image-2.1 DiT (warm)",
                None,
            );
            (self.cached_dit.take().unwrap().1, false)
        } else {
            if self.cached_dit.is_some() {
                self.cached_dit = None;
                self.ctx.synchronize()?;
            }
            self.emit(
                on_progress,
                started,
                ProgressStage::LoadingTransformer,
                0,
                req.steps,
                "Qwen-Image-2.1 DiT",
                None,
            );
            let free_vram = self.free_vram_bytes();
            let dit_stream_overhead = 768_000_000u64; // single active FP8 block (~220 MiB) + fixed heads + safety margin
            let dit_resident_weights = 7_900_000_000u64; // 32 FP8 blocks + Turbo LoRA + fixed heads
            let min_stream_vram = prefix_kv_bytes
                .saturating_add(dit_activation_bytes)
                .saturating_add(dit_stream_overhead);
            if free_vram > 0 && min_stream_vram > free_vram {
                return Err(EngineError::InvalidMediaRequest(format!(
                    "Qwen-Image-2.1 request requires {:.2} GiB (prefix K/V {:.2} GiB + activations {:.2} GiB) but only {:.2} GiB VRAM is free; reduce input images, resolution, or guidance_scale",
                    min_stream_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                    prefix_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    dit_activation_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                )));
            }
            // Keep all 32 FP8 blocks + LoRA resident only when weights + prefix K/V + activations fit.
            let resident_required = dit_resident_weights.saturating_add(working_vram_required);
            let stream_blocks = free_vram < resident_required;
            let loaded = QwenImage21DiT::load(dit_cfg, &dit_weights, lora_ref, stream_blocks)?;
            (loaded, stream_blocks)
        };
        self.sample_vram_bytes();

        let mut sched_cfg = FlowMatchConfig::qwen_image_21();
        if lora_path.is_some() {
            // Distilled 4-step/8-step Turbo LoRAs require unstretched terminal sigmas.
            sched_cfg.shift_terminal = None;
        }
        let scheduler = FlowMatchEulerScheduler::new(sched_cfg);
        let use_hires = req.input_images.is_empty()
            && req.steps >= 16
            && (req.width as u64).saturating_mul(req.height as u64) > HIRES_PIXEL_THRESHOLD
            && !disable_hires();

        let (latents_hwc, dit) = if use_hires {
            // Stage 3a: Generate global layout & anatomy at half linear resolution (16x cheaper attention).
            // Align coarse dims to 32 px (`latent % 2 == 0`) so `coarse_lh * coarse_lw` is
            // divisible by 16 and hits native Blackwell FP8 Tensor Cores on Stage 1.
            let coarse_w = ((req.width / 2 + 16) / 32).max(16) * 32;
            let coarse_h = ((req.height / 2 + 16) / 32).max(16) * 32;
            let coarse_lw = (coarse_w as usize) / vae_cfg.scale_factor_spatial;
            let coarse_lh = (coarse_h as usize) / vae_cfg.scale_factor_spatial;
            let coarse_tokens = coarse_lh * coarse_lw;
            let total_steps = req.steps as usize;
            let coarse_steps = (total_steps * 55 / 100).clamp(12, total_steps.saturating_sub(8));
            let refine_steps = total_steps - coarse_steps;
            let coarse_sched = scheduler.build_schedule(coarse_steps, coarse_tokens);
            let use_2m = lora_path.is_none() && coarse_sched.steps() >= 10;

            let mut coarse_latents = sample_noise_f32(
                &self.ops,
                &self.stream,
                coarse_tokens * vae_cfg.z_dim,
                req.seed,
            )?;
            let mut pos_cache = None;
            let mut neg_cache = None;
            let tc_needed = (coarse_tokens as u64)
                .saturating_mul(hidden)
                .saturating_mul(if neg_cond.is_some() { 8 } else { 4 })
                .saturating_add(1_500_000_000);
            let teacache_ok = !disable_teacache()
                && lora_path.is_none()
                && coarse_sched.steps() >= 12
                && self.free_vram_bytes() >= tc_needed;
            let mut pos_fb = teacache_ok.then(|| FirstBlockCache::new(TEACACHE_THRESHOLD));
            let mut neg_fb = (teacache_ok && neg_cond.is_some())
                .then(|| FirstBlockCache::new(TEACACHE_THRESHOLD));
            let mut prev_step: Option<(Vec<f32>, f32)> = None;
            self.emit(
                on_progress,
                started,
                ProgressStage::Denoising,
                0,
                req.steps,
                format!("Qwen-Image-2.1 (Stage 1 {coarse_w}x{coarse_h})"),
                None,
            );
            for step_idx in 0..coarse_sched.steps() {
                check_cancelled(cancel)?;
                let step_t0 = Instant::now();
                let t = coarse_sched.timesteps[step_idx];
                let sigma = coarse_sched.sigmas[step_idx];
                let dt = coarse_sched.dt(step_idx);
                let allow_skip = step_idx >= 4 && step_idx + 4 < coarse_sched.steps();
                let v_pos = dit.forward_step(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    &coarse_latents,
                    &cond_latents,
                    &pos_cond.hidden_bf16,
                    pos_cond.seq_len,
                    &pos_cond.image_pad_mask,
                    coarse_lh,
                    coarse_lw,
                    t,
                    &mut pos_cache,
                    pos_fb.as_mut(),
                    allow_skip,
                )?;
                let velocity = if let Some(neg) = &neg_cond {
                    let v_neg = dit.forward_step(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &coarse_latents,
                        &cond_latents,
                        &neg.hidden_bf16,
                        neg.seq_len,
                        &neg.image_pad_mask,
                        coarse_lh,
                        coarse_lw,
                        t,
                        &mut neg_cache,
                        neg_fb.as_mut(),
                        allow_skip,
                    )?;
                    blend_true_cfg(&v_pos, &v_neg, req.guidance_scale, vae_cfg.z_dim)
                } else {
                    v_pos
                };
                let preview_b64 = if on_progress.is_some() {
                    let x0_hat: Vec<f32> = coarse_latents
                        .iter()
                        .zip(velocity.iter())
                        .map(|(&x, &v)| x - sigma * v)
                        .collect();
                    encode_latent_preview_png(&x0_hat, coarse_lh, coarse_lw, vae_cfg.z_dim, 256)
                        .map(|png| BASE64.encode(png))
                } else {
                    None
                };
                let is_final = step_idx + 1 == coarse_sched.steps();
                if use_2m {
                    let prev_ref = prev_step.as_ref().map(|(v, d)| (v.as_slice(), *d));
                    scheduler.step_2m_host(&mut coarse_latents, &velocity, dt, prev_ref, is_final);
                    prev_step = Some((velocity, dt));
                } else {
                    scheduler.step_host(&mut coarse_latents, &velocity, dt);
                }
                let step_ms = step_t0.elapsed().as_millis() as u64;
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::Denoising,
                    (step_idx + 1) as u32,
                    req.steps,
                    format!("Qwen-Image-2.1 Stage 1 ({step_ms} ms/step)"),
                    preview_b64,
                );
            }
            drop(pos_cache);
            drop(neg_cache);
            drop(pos_fb);
            drop(neg_fb);
            self.ops.release_scratch(&self.stream)?;
            self.ctx.synchronize()?;

            // Pixel-space bicubic upscale -> tiled VAE re-encode keeps resident DiT warm.
            let bridge_vae = QwenImage21Vae::open(vae_cfg.clone(), &vae_weights)?;
            let bridge_free = self.free_vram_bytes();
            let coarse_chw = hwc_to_chw(&coarse_latents, vae_cfg.z_dim, coarse_lh, coarse_lw);
            let coarse_img = bridge_vae.decode(
                &self.ops,
                &self.linear,
                &self.stream,
                &coarse_chw,
                coarse_lh,
                coarse_lw,
                bridge_free,
                cancel,
            )?;
            let upscaled_img = resize_image(&coarse_img, req.width, req.height)?;
            let upscaled_chw =
                bridge_vae.encode(&self.ops, &self.linear, &self.stream, &upscaled_img)?;
            drop(bridge_vae);
            self.ctx.synchronize()?;

            // Stage 3b: Full-resolution 4K detail refinement from `sigma = HIRES_REFINE_START_SIGMA`.
            let refine_sched = scheduler.build_refinement_schedule(
                refine_steps,
                target_tokens,
                HIRES_REFINE_START_SIGMA,
            );
            let use_2m_refine = lora_path.is_none() && refine_sched.steps() >= 8;
            let clean_hwc = chw_to_hwc(&upscaled_chw, vae_cfg.z_dim, lh, lw);
            let eps_hwc = sample_noise_f32(
                &self.ops,
                &self.stream,
                target_tokens * vae_cfg.z_dim,
                req.seed.wrapping_add(1),
            )?;
            let sigma0 = refine_sched.sigmas[0];
            let mut latents_hwc: Vec<f32> = clean_hwc
                .iter()
                .zip(eps_hwc.iter())
                .map(|(&x0, &e)| (1.0 - sigma0) * x0 + sigma0 * e)
                .collect();

            let mut pos_cache = None;
            let mut neg_cache = None;
            let tc_refine_needed = (target_tokens as u64)
                .saturating_mul(hidden)
                .saturating_mul(if neg_cond.is_some() { 8 } else { 4 })
                .saturating_add(1_800_000_000);
            let tc_refine_ok = !disable_teacache()
                && lora_path.is_none()
                && refine_sched.steps() >= 8
                && self.free_vram_bytes() >= tc_refine_needed;
            let mut pos_fb = tc_refine_ok.then(|| FirstBlockCache::new(TEACACHE_THRESHOLD));
            let mut neg_fb = (tc_refine_ok && neg_cond.is_some())
                .then(|| FirstBlockCache::new(TEACACHE_THRESHOLD));
            let mut prev_refine: Option<(Vec<f32>, f32)> = None;
            for step_idx in 0..refine_sched.steps() {
                check_cancelled(cancel)?;
                let step_t0 = Instant::now();
                let t = refine_sched.timesteps[step_idx];
                let sigma = refine_sched.sigmas[step_idx];
                let dt = refine_sched.dt(step_idx);
                let allow_skip = step_idx >= 2 && step_idx + 4 < refine_sched.steps();
                let v_pos = dit.forward_step(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    &latents_hwc,
                    &cond_latents,
                    &pos_cond.hidden_bf16,
                    pos_cond.seq_len,
                    &pos_cond.image_pad_mask,
                    lh,
                    lw,
                    t,
                    &mut pos_cache,
                    pos_fb.as_mut(),
                    allow_skip,
                )?;
                let velocity = if let Some(neg) = &neg_cond {
                    let v_neg = dit.forward_step(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &latents_hwc,
                        &cond_latents,
                        &neg.hidden_bf16,
                        neg.seq_len,
                        &neg.image_pad_mask,
                        lh,
                        lw,
                        t,
                        &mut neg_cache,
                        neg_fb.as_mut(),
                        allow_skip,
                    )?;
                    blend_true_cfg(&v_pos, &v_neg, req.guidance_scale, vae_cfg.z_dim)
                } else {
                    v_pos
                };
                let preview_b64 = if on_progress.is_some() {
                    let x0_hat: Vec<f32> = latents_hwc
                        .iter()
                        .zip(velocity.iter())
                        .map(|(&x, &v)| x - sigma * v)
                        .collect();
                    encode_latent_preview_png(&x0_hat, lh, lw, vae_cfg.z_dim, 256)
                        .map(|png| BASE64.encode(png))
                } else {
                    None
                };
                let is_final = step_idx + 1 == refine_sched.steps();
                if use_2m_refine {
                    let prev_ref = prev_refine.as_ref().map(|(v, d)| (v.as_slice(), *d));
                    scheduler.step_2m_host(&mut latents_hwc, &velocity, dt, prev_ref, is_final);
                    prev_refine = Some((velocity, dt));
                } else {
                    scheduler.step_host(&mut latents_hwc, &velocity, dt);
                }
                let step_ms = step_t0.elapsed().as_millis() as u64;
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::Denoising,
                    (coarse_steps + step_idx + 1) as u32,
                    req.steps,
                    format!("Qwen-Image-2.1 4K Refine ({step_ms} ms/step)"),
                    preview_b64,
                );
            }
            drop(pos_cache);
            drop(neg_cache);
            drop(pos_fb);
            drop(neg_fb);
            self.ops.release_scratch(&self.stream)?;
            self.ctx.synchronize()?;
            (latents_hwc, dit)
        } else {
            let schedule = scheduler.build_schedule(req.steps as usize, target_tokens);
            let use_2m = lora_path.is_none() && schedule.steps() >= 10;
            let mut latents_hwc = sample_noise_f32(
                &self.ops,
                &self.stream,
                target_tokens * vae_cfg.z_dim,
                req.seed,
            )?;

            let mut pos_cache = None;
            let mut neg_cache = None;
            let tc_needed = (target_tokens as u64)
                .saturating_mul(hidden)
                .saturating_mul(if neg_cond.is_some() { 8 } else { 4 })
                .saturating_add(1_500_000_000);
            let teacache_ok = !disable_teacache()
                && lora_path.is_none()
                && schedule.steps() >= 16
                && self.free_vram_bytes() >= tc_needed;
            let mut pos_fb = teacache_ok.then(|| FirstBlockCache::new(TEACACHE_THRESHOLD));
            let mut neg_fb = (teacache_ok && neg_cond.is_some())
                .then(|| FirstBlockCache::new(TEACACHE_THRESHOLD));
            let mut prev_step: Option<(Vec<f32>, f32)> = None;
            self.emit(
                on_progress,
                started,
                ProgressStage::Denoising,
                0,
                req.steps,
                "Qwen-Image-2.1",
                None,
            );
            for step_idx in 0..schedule.steps() {
                check_cancelled(cancel)?;
                let step_t0 = Instant::now();
                let t = schedule.timesteps[step_idx];
                let sigma = schedule.sigmas[step_idx];
                let dt = schedule.dt(step_idx);
                let allow_skip = step_idx >= 5 && step_idx + 6 < schedule.steps();
                let v_pos = dit.forward_step(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    &latents_hwc,
                    &cond_latents,
                    &pos_cond.hidden_bf16,
                    pos_cond.seq_len,
                    &pos_cond.image_pad_mask,
                    lh,
                    lw,
                    t,
                    &mut pos_cache,
                    pos_fb.as_mut(),
                    allow_skip,
                )?;
                let velocity = if let Some(neg) = &neg_cond {
                    let v_neg = dit.forward_step(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &latents_hwc,
                        &cond_latents,
                        &neg.hidden_bf16,
                        neg.seq_len,
                        &neg.image_pad_mask,
                        lh,
                        lw,
                        t,
                        &mut neg_cache,
                        neg_fb.as_mut(),
                        allow_skip,
                    )?;
                    blend_true_cfg(&v_pos, &v_neg, req.guidance_scale, vae_cfg.z_dim)
                } else {
                    v_pos
                };
                let preview_b64 = if on_progress.is_some() {
                    let x0_hat: Vec<f32> = latents_hwc
                        .iter()
                        .zip(velocity.iter())
                        .map(|(&x, &v)| x - sigma * v)
                        .collect();
                    encode_latent_preview_png(&x0_hat, lh, lw, vae_cfg.z_dim, 256)
                        .map(|png| BASE64.encode(png))
                } else {
                    None
                };
                let is_final = step_idx + 1 == schedule.steps();
                if use_2m {
                    let prev_ref = prev_step.as_ref().map(|(v, d)| (v.as_slice(), *d));
                    scheduler.step_2m_host(&mut latents_hwc, &velocity, dt, prev_ref, is_final);
                    prev_step = Some((velocity, dt));
                } else {
                    scheduler.step_host(&mut latents_hwc, &velocity, dt);
                }
                let step_ms = step_t0.elapsed().as_millis() as u64;
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::Denoising,
                    (step_idx + 1) as u32,
                    req.steps,
                    format!("Qwen-Image-2.1 ({step_ms} ms/step)"),
                    preview_b64,
                );
            }
            drop(pos_cache);
            drop(neg_cache);
            drop(pos_fb);
            drop(neg_fb);
            self.ops.release_scratch(&self.stream)?;
            self.ctx.synchronize()?;
            (latents_hwc, dit)
        };
        // Keep resident DiT warm across Stage 4 VAE decode when at least 2.8 GiB remains free
        // (cached 768x768 tiled VAE peaks at ~2.36 GiB); otherwise evict cleanly.
        if !stream_blocks && self.free_vram_bytes() >= 2_800_000_000 {
            self.cached_dit = Some((dit_key, dit));
        } else {
            drop(dit);
            self.active_vram = 0;
            self.ctx.synchronize()?;
        }

        // Stage 4: Decode denoised latents to RGBA8 image via VAE.
        check_cancelled(cancel)?;
        self.emit(
            on_progress,
            started,
            ProgressStage::LoadingVae,
            req.steps,
            req.steps,
            "RGBA VAE",
            None,
        );
        let vae = QwenImage21Vae::open(vae_cfg.clone(), &vae_weights)?;
        let vae_free = self.free_vram_bytes();
        let latents_chw = hwc_to_chw(&latents_hwc, vae_cfg.z_dim, lh, lw);
        let image = vae.decode(
            &self.ops,
            &self.linear,
            &self.stream,
            &latents_chw,
            lh,
            lw,
            vae_free,
            cancel,
        )?;
        drop(vae);
        self.ctx.synchronize()?;
        self.sample_vram_bytes();
        check_cancelled(cancel)?;

        Ok(ImageOutput {
            image,
            seed: req.seed,
            steps: req.steps,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }
}

pub(crate) fn estimate_edit_prefix_kv_bytes(input_dims: &[(u32, u32)], cfg_enabled: bool) -> u64 {
    let mut latent_tokens = 256u64; // conservative prompt token overhead
    for &(w, h) in input_dims {
        let (tw, th) = align_condition_image_dims(w, h);
        latent_tokens = latent_tokens.saturating_add(((tw / 16) as u64) * ((th / 16) as u64));
    }
    let cfg_branches = if cfg_enabled { 2u64 } else { 1u64 };
    // 32 blocks x 2 (K + V) x 4096 hidden x 2 bytes (BF16) = 524,288 bytes/token/branch.
    latent_tokens
        .saturating_mul(32 * 2 * 4096 * 2)
        .saturating_mul(cfg_branches)
}

pub(crate) fn align_condition_image_dims(w: u32, h: u32) -> (u32, u32) {
    let unit = 32.0f64;
    let min_px = (384 * 384) as f64;
    let max_px = (768 * 768) as f64;
    let mut tw = (w.max(32) as f64 / unit).round().max(1.0) * unit;
    let mut th = (h.max(32) as f64 / unit).round().max(1.0) * unit;
    let area = tw * th;
    if area > max_px {
        let s = (max_px / area).sqrt();
        tw = ((tw * s / unit).floor().max(1.0)) * unit;
        th = ((th * s / unit).floor().max(1.0)) * unit;
    } else if area < min_px {
        let s = (min_px / area).sqrt();
        tw = ((tw * s / unit).ceil().max(1.0)) * unit;
        th = ((th * s / unit).ceil().max(1.0)) * unit;
    }
    (tw as u32, th as u32)
}

fn chw_to_hwc(chw: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0f32; c * hw];
    for p in 0..hw {
        for ch in 0..c {
            out[p * c + ch] = chw[ch * hw + p];
        }
    }
    out
}

fn hwc_to_chw(hwc: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0f32; c * hw];
    for p in 0..hw {
        for ch in 0..c {
            out[ch * hw + p] = hwc[p * c + ch];
        }
    }
    out
}

fn sample_noise_f32(ops: &KernelOps, stream: &Stream, n: usize, seed: u64) -> Result<Vec<f32>> {
    let noise_gpu = GpuBuffer::alloc(n * 4)?;
    unsafe {
        ops.philox_randn_f32(stream, noise_gpu.ptr(), n as u64, seed)?;
    }
    stream.synchronize()?;
    noise_gpu.read_f32(n)
}
