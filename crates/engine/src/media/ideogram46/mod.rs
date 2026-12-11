//! Stage-managed `Ideogram-4.6-dev` pipeline implementing [`MediaPipeline`] for
//! native Text-to-Image and multi-reference Image Editing (CFG-free 12-step Euler).
//!
//! Reuses:
//! - [`Qwen3VlEncoder`] (13-layer interleaved hidden-state taps `(0, 3, ..., 33, 35)`)
//! - [`Flux2Vae`] (`encode_raw_32ch` / `decode_raw_32ch` + Ideogram-4.6 `LATENT_SHIFT`/`LATENT_SCALE`)
//! - [`Ideogram46DiT`] (34-layer `head_dim = 256` single-stream DiT, adaptive resident/hybrid PCIe)

pub mod dit;
pub mod latent_norm;
pub(super) mod lora;
pub(super) mod workspace;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_hal::{Context, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::MediaLinearRunner;
use ion_model::{Flux2VaeConfig, Ideogram46Config, ModelManifest, Qwen3VlConfig};

use self::dit::{Ideogram46DiT, build_ideogram46_mrope_tables};
use self::latent_norm::{denormalize_and_unpatch_2x2, normalize_and_patch_ref_4x4};
use crate::error::{EngineError, Result};
use crate::media::codec::{encode_latent_preview_png, resize_image};
use crate::media::flux2::vae::Flux2Vae;
use crate::media::qwen3_vl::{PromptCache, Qwen3VlEncoder, Qwen3VlPromptStyle};
use crate::media::scheduler::build_ideogram46_schedule;
use crate::media::streaming::{GpuBuffer, f32_to_bf16_bytes};
use crate::media::{
    ImageBuffer, ImageOutput, ImageRequest, MediaPipeline, ProgressCallback, ProgressEvent,
    ProgressStage, check_cancelled, resolve_registered_lora,
};

/// Official 13 Qwen3-VL layers concatenated for `Ideogram-4.6-dev`.
const IDEOGRAM46_QWEN3_TAPS: [usize; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];
/// Official `V4_6_TURBO_12` resolution-aware logit-normal schedule defaults.
const DEFAULT_MU: f32 = 1.25;
const DEFAULT_STD: f32 = 2.25;
const DEFAULT_ALPHA: f32 = 0.25;
const MAX_REF_PIXELS: u64 = 4096 * 4096;
const MIN_FREE_VRAM_FOR_VAE: u64 = 2_600_000_000;

type DitCacheKey = Option<(PathBuf, u32)>;

pub struct Ideogram46Pipeline {
    manifest: ModelManifest,
    ctx: Arc<Context>,
    stream: Stream,
    ops: KernelOps,
    linear: MediaLinearRunner,
    prompt_cache: PromptCache,
    cached_dit: Option<(DitCacheKey, Ideogram46DiT)>,
    active_vram: u64,
    total_vram: u64,
}

impl Ideogram46Pipeline {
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

impl MediaPipeline for Ideogram46Pipeline {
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

impl Ideogram46Pipeline {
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
            Ideogram46Config::from_json(&self.manifest.read_component_json("transformer")?)?;
        let vae_cfg = Flux2VaeConfig::from_json(&self.manifest.read_component_json("vae")?)?;
        let te_cfg = Qwen3VlConfig::from_json(&self.manifest.read_component_json("text_encoder")?)?;

        let expected_llm_dim = te_cfg.text_config.hidden_size * IDEOGRAM46_QWEN3_TAPS.len();
        if expected_llm_dim != dit_cfg.llm_features_dim {
            return Err(EngineError::InvalidWeight {
                name: "text_encoder/transformer".into(),
                detail: format!(
                    "13 * Qwen3-VL hidden_size ({expected_llm_dim}) != transformer llm_features_dim ({})",
                    dit_cfg.llm_features_dim
                ),
            });
        }
        if vae_cfg.latent_channels * 4 != dit_cfg.in_channels {
            return Err(EngineError::InvalidWeight {
                name: "vae/transformer".into(),
                detail: format!(
                    "VAE 2x2 packed channels {} != transformer in_channels {}",
                    vae_cfg.latent_channels * 4,
                    dit_cfg.in_channels
                ),
            });
        }

        let tok_comp = self.manifest.component("tokenizer")?;
        let tok_rel = tok_comp
            .path
            .as_deref()
            .ok_or_else(|| EngineError::InvalidMediaRequest("missing tokenizer path".into()))?;
        let tok_path = self.manifest.resolve_path(tok_rel);

        // Stage 1: Encode prompt via Qwen3-VL-8B (13-layer interleaved hidden states, cached).
        let add_gen_prompt = req.input_images.is_empty();
        let style = if add_gen_prompt {
            Qwen3VlPromptStyle::Ideogram46T2i
        } else {
            Qwen3VlPromptStyle::Ideogram46I2i
        };
        let prompt_out = match self.prompt_cache.get(&req.prompt, &[], style) {
            Some(cached) => {
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::EncodingPrompt,
                    0,
                    req.steps,
                    "Prompt cache hit",
                    None,
                );
                cached
            }
            None => {
                self.evict_cached_dit_if_tight(2_200_000_000)?;
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::EncodingPrompt,
                    0,
                    req.steps,
                    "Encoding prompt with Qwen3-VL (13 taps)",
                    None,
                );
                let te_paths = self.manifest.component_weight_paths("text_encoder")?;
                let te = Qwen3VlEncoder::open(te_cfg, &tok_path, &te_paths, None)?;
                let encoded = te.encode_ideogram46_taps(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    &req.prompt,
                    add_gen_prompt,
                    &IDEOGRAM46_QWEN3_TAPS,
                )?;
                drop(te);
                self.ctx.synchronize()?;
                self.prompt_cache
                    .insert(&req.prompt, &[], style, encoded.clone());
                encoded
            }
        };
        check_cancelled(cancel)?;

        // Stage 2: Encode optional reference images into 4x4 patched 512-ch tokens.
        let mut ref_bf16 = Vec::new();
        let mut ref_grids: Vec<(usize, usize)> = Vec::with_capacity(req.input_images.len());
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
            let vae_scale = vae_cfg.vae_scale_factor();
            for img in &req.input_images {
                check_cancelled(cancel)?;
                let snapped = snap_reference_image(img)?;
                let lat_h = (snapped.height as usize) / vae_scale;
                let lat_w = (snapped.width as usize) / vae_scale;
                let raw_32 =
                    vae.encode_raw_32ch(&self.ops, &self.linear, &self.stream, &snapped)?;
                let (patched, rh, rw) = normalize_and_patch_ref_4x4(&raw_32, lat_h, lat_w);
                ref_bf16.extend_from_slice(&f32_to_bf16_bytes(&patched));
                ref_grids.push((rh, rw));
            }
            drop(vae);
            self.ctx.synchronize()?;
        }

        // Stage 3: Load (or reuse) Ideogram46DiT and run CFG-free logit-normal Euler denoising.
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
                "Loading Ideogram 4.6 transformer",
                None,
            );
            let dit_paths = self.manifest.component_weight_paths("transformer")?;
            let free = self.free_vram_bytes();
            let selection = lora_key
                .as_ref()
                .map(|(path, strength)| (path.as_path(), f32::from_bits(*strength)));
            let dit = Ideogram46DiT::open(dit_cfg.clone(), &dit_paths, free, selection)?;
            self.cached_dit = Some((lora_key, dit));
        }

        let grid_h = (req.height as usize) / 16;
        let grid_w = (req.width as usize) / 16;
        let num_img_tokens = grid_h * grid_w;
        let txt_len = prompt_out.seq_len;
        let ref_len: usize = ref_grids.iter().map(|&(h, w)| h * w).sum();
        let cond_len = txt_len + ref_len;

        let (cos_h, sin_h) = build_ideogram46_mrope_tables(
            dit_cfg.head_dim(),
            dit_cfg.rope_theta,
            dit_cfg.mrope_section,
            txt_len,
            &ref_grids,
            (grid_h, grid_w),
        );
        let rope_cos_gpu = GpuBuffer::from_f32(&cos_h)?;
        let rope_sin_gpu = GpuBuffer::from_f32(&sin_h)?;

        let static_cond_gpu = self.cached_dit.as_ref().unwrap().1.encode_static_cond(
            &self.ops,
            &self.linear,
            &self.stream,
            &prompt_out.hidden_bf16,
            txt_len,
            &ref_bf16,
            ref_len,
        )?;

        // Initial Gaussian noise `z ~ N(0, I)` at `t ~ 0`.
        let lat_elems = num_img_tokens * dit_cfg.in_channels;
        let noise_gpu = GpuBuffer::alloc(lat_elems * 4)?;
        unsafe {
            self.ops
                .philox_randn_f32(&self.stream, noise_gpu.ptr(), lat_elems as u64, req.seed)?;
        }

        let image_gpu = GpuBuffer::alloc(lat_elems * 2)?;
        let velocity_gpu = GpuBuffer::alloc(lat_elems * 2)?;
        let preview_gpu = on_progress
            .map(|_| GpuBuffer::alloc(lat_elems * 4))
            .transpose()?;

        let times = build_ideogram46_schedule(
            req.steps as usize,
            req.height as usize,
            req.width as usize,
            DEFAULT_MU,
            DEFAULT_STD,
            DEFAULT_ALPHA,
        );
        let total_steps = (times.len() - 1) as u32;
        let (_, dit) = self.cached_dit.as_ref().expect("cached_dit loaded");
        let workspace = dit.workspace(
            cond_len,
            num_img_tokens,
            rope_cos_gpu.ptr(),
            rope_sin_gpu.ptr(),
        )?;
        let timestep_inputs = dit.timestep_inputs(&times[..total_steps as usize])?;

        let res_blocks = self
            .cached_dit
            .as_ref()
            .map_or(0, |(_, dit)| dit.resident_block_count());
        let residency_note = if res_blocks == dit_cfg.num_layers {
            "resident".to_owned()
        } else {
            format!("{res_blocks}/{} blocks resident", dit_cfg.num_layers)
        };

        for step_idx in 0..(times.len() - 1) {
            check_cancelled(cancel)?;
            let t_step = Instant::now();
            let t_val = times[step_idx];
            let s_val = times[step_idx + 1];
            let dt = s_val - t_val;

            let (_, dit) = self.cached_dit.as_mut().expect("cached_dit loaded");
            unsafe {
                self.ops.f32_to_bf16(
                    &self.stream,
                    noise_gpu.ptr(),
                    image_gpu.ptr(),
                    lat_elems as u64,
                )?;
            }
            dit.forward(
                &self.ops,
                &self.linear,
                &self.stream,
                static_cond_gpu.ptr(),
                image_gpu.ptr(),
                timestep_inputs.ptr().offset(step_idx * dit_cfg.emb_dim * 2),
                &workspace,
                velocity_gpu.ptr(),
            )?;

            let preview = preview_gpu.as_ref().filter(|_| {
                step_idx == 0 || (step_idx + 1) % 2 == 0 || step_idx + 1 == times.len() - 1
            });
            unsafe {
                self.ops.dit_euler_step(
                    &self.stream,
                    noise_gpu.ptr(),
                    velocity_gpu.ptr(),
                    None,
                    1.0,
                    dt,
                    preview.map(GpuBuffer::ptr),
                    1.0 - t_val,
                    lat_elems as u64,
                )?;
            }
            self.stream.synchronize()?;
            let preview_b64 = if let Some(preview) = preview {
                let estimate = preview.read_f32(lat_elems)?;
                encode_latent_preview_png(&estimate, grid_h, grid_w, dit_cfg.in_channels, 256)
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

        let z = noise_gpu.read_f32(lat_elems)?;
        drop((
            noise_gpu,
            workspace,
            timestep_inputs,
            image_gpu,
            velocity_gpu,
            preview_gpu,
        ));
        drop(static_cond_gpu);
        drop(rope_cos_gpu);
        drop(rope_sin_gpu);
        let _ = self.ops.release_scratch(&self.stream);

        // Stage 4: Denormalize, unpatch 2x2 -> `[32, grid_h*2, grid_w*2]`, decode via Flux2Vae.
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

        let z_32ch = denormalize_and_unpatch_2x2(&z, grid_h, grid_w);
        let vae_paths = self.manifest.component_weight_paths("vae")?;
        let vae = Flux2Vae::open(vae_cfg, &vae_paths)?;
        let image = vae.decode_raw_32ch(
            &self.ops,
            &self.linear,
            &self.stream,
            &z_32ch,
            grid_h * 2,
            grid_w * 2,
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

/// Snaps a reference image to multiples of 32 pixels within `4096 x 4096` pixels
/// (matching `Ideogram4_6Pipeline._snap_reference_size`).
fn snap_reference_image(img: &ImageBuffer) -> Result<ImageBuffer> {
    let area = (img.width as u64) * (img.height as u64);
    let scale = if area > MAX_REF_PIXELS {
        (MAX_REF_PIXELS as f64 / area as f64).sqrt()
    } else {
        1.0
    };
    let w = (((img.width as f64 * scale) as u32) / 32).max(1) * 32;
    let h = (((img.height as f64 * scale) as u32) / 32).max(1) * 32;
    if w == img.width && h == img.height {
        Ok(img.clone())
    } else {
        resize_image(img, w, h)
    }
}
