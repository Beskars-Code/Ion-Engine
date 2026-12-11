//! Stage-managed `MiniMax-H3` FL2VA pipeline implementing [`MediaPipeline`].
//!
//! Executes strictly one stage at a time on a 16 GB RTX 5080:
//! 1. Layer-streamed `Qwen3-VL-32B` NVFP4-AWQ prompt/vision encoder -> drop
//! 2. Optional First/Last-Frame `MiniMaxH3VideoVAE` 3D CNN encoder -> drop
//! 3. Layer-streamed `MiniMaxH3DiT` (50 NVFP4 + SVDQuant blocks + optional 4-step Turbo LoRA)
//!    with dual FlowMatch shift (`video = 12.0`, `audio = 3.0`) -> drop
//! 4. Layer-streamed `MiniMaxH3VideoVAE` 36-layer ViT3D decoder -> drop
//! 5. Optional `MiniMaxH3AudioVAE` BigVGAN 32 kHz stereo decoder -> drop

pub mod audio_vae;
pub mod dit;
pub mod video_vae;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_hal::{Context, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::MediaLinearRunner;
use ion_kernels::ops::{MediaAudioStepArgs, MediaStep};
use ion_model::{
    MiniMaxH3AudioVaeConfig, MiniMaxH3DiTConfig, MiniMaxH3VideoVaeConfig, ModelManifest,
    Qwen3VlConfig,
};

use self::audio_vae::MiniMaxH3AudioVae;
use self::dit::{H3StepInput, KeyframeCond, MiniMaxH3DiT};
use self::video_vae::MiniMaxH3VideoVae;
use crate::error::{EngineError, Result};
use crate::media::codec::{encode_video_latent_filmstrip_png, resize_image};
use crate::media::qwen3_vl::{PromptCache, Qwen3VlEncoder, Qwen3VlPromptStyle};
use crate::media::scheduler::{
    FlowMatchConfig, FlowMatchEulerScheduler, GpuFlowSampler, NoiseScheduler,
};
use crate::media::streaming::GpuBuffer;
use crate::media::{
    MediaPipeline, ProgressCallback, ProgressEvent, ProgressStage, VideoOutput, VideoRequest,
    check_cancelled, resolve_registered_lora,
};

type DitCacheKey = (Option<PathBuf>, u32);

const AUDIO_LATENT_HZ: u32 = 40;
const VIDEO_FRAMES_PER_LATENT: usize = 4;

#[derive(Clone, Copy)]
struct ClipTiming {
    fps: u32,
    leading_frames: usize,
}

impl ClipTiming {
    fn audio_ticks(self, frame: usize) -> f32 {
        frame as f32 * (AUDIO_LATENT_HZ as f32 / self.fps as f32)
    }

    fn latent_frame(self, latent: usize) -> usize {
        (latent * VIDEO_FRAMES_PER_LATENT).saturating_sub(self.leading_frames)
    }
}

pub struct MiniMaxH3Pipeline {
    manifest: ModelManifest,
    ctx: Arc<Context>,
    stream: Stream,
    ops: KernelOps,
    linear: MediaLinearRunner,
    prompt_cache: PromptCache,
    cached_dit: Option<(DitCacheKey, MiniMaxH3DiT)>,
    active_vram: u64,
    total_vram: u64,
}

impl MiniMaxH3Pipeline {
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

impl MediaPipeline for MiniMaxH3Pipeline {
    fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    fn active_vram_bytes(&self) -> u64 {
        self.active_vram
    }

    fn generate_video(
        &mut self,
        req: &VideoRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<VideoOutput> {
        let res = self.generate_video_inner(req, on_progress, cancel);
        if res.is_err() {
            self.cached_dit = None;
        }
        let _ = self.ops.release_scratch(&self.stream);
        let _ = self.ctx.synchronize();
        self.sample_vram_bytes();
        res
    }
}

impl MiniMaxH3Pipeline {
    fn generate_video_inner(
        &mut self,
        req: &VideoRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<VideoOutput> {
        req.validate(&self.manifest)?;
        check_cancelled(cancel)?;
        let started = Instant::now();

        let dit_cfg =
            MiniMaxH3DiTConfig::from_json(&self.manifest.read_component_json("transformer")?)?;
        if dit_cfg.patch_size != [1, 2, 2]
            || dit_cfg.latents_dim != 24
            || dit_cfg.audio_latents_dim != 32
        {
            return Err(EngineError::InvalidWeight {
                name: "transformer/config.json".into(),
                detail: format!(
                    "unsupported MiniMax-H3 dims: patch_size={:?} (expected [1, 2, 2]), latents_dim={} (expected 24), audio_latents_dim={} (expected 32)",
                    dit_cfg.patch_size, dit_cfg.latents_dim, dit_cfg.audio_latents_dim
                ),
            });
        }
        let vvae_cfg =
            MiniMaxH3VideoVaeConfig::from_json(&self.manifest.read_component_json("video_vae")?)?;
        let avae_cfg =
            MiniMaxH3AudioVaeConfig::from_json(&self.manifest.read_component_json("audio_vae")?)?;
        let te_cfg = Qwen3VlConfig::from_json(&self.manifest.read_component_json("text_encoder")?)?;
        if te_cfg.text_config.hidden_size != dit_cfg.text_dim {
            return Err(EngineError::InvalidWeight {
                name: "text_encoder/transformer".into(),
                detail: format!(
                    "text_encoder hidden_size {} != transformer text_dim {}",
                    te_cfg.text_config.hidden_size, dit_cfg.text_dim
                ),
            });
        }
        let tok_rel = self
            .manifest
            .component("tokenizer")?
            .path
            .as_deref()
            .ok_or_else(|| EngineError::InvalidMediaRequest("missing tokenizer path".into()))?;
        let tok_path = self.manifest.resolve_path(tok_rel);

        // Stage 1: Encode prompt (+ optional negative prompt for undistilled True CFG) via Qwen3-VL-32B.
        let lora_path = resolve_registered_lora(&self.manifest, req.lora.as_deref())?;
        let need_neg = req.guidance_scale > 1.0 && lora_path.is_none();
        let neg_str = req.negative_prompt.as_deref().unwrap_or("");
        let mut cond_imgs = Vec::new();
        if let Some(first) = &req.first_frame {
            cond_imgs.push(first.clone());
        }
        if let Some(last) = &req.last_frame {
            cond_imgs.push(last.clone());
        }
        cond_imgs.extend(req.reference_images.iter().cloned());
        let cached_pos =
            self.prompt_cache
                .get(&req.prompt, &cond_imgs, Qwen3VlPromptStyle::MiniMaxH3);
        let cached_neg = if need_neg {
            self.prompt_cache
                .get(neg_str, &cond_imgs, Qwen3VlPromptStyle::MiniMaxH3)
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
                self.evict_cached_dit_if_tight(2_400_000_000)?;
                self.emit(
                    on_progress,
                    started,
                    ProgressStage::LoadingEncoder,
                    0,
                    req.steps,
                    "Loading Qwen3-VL-32B NVFP4",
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
                    "Encoding prompt (50 layers)",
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
                            &cond_imgs,
                            Qwen3VlPromptStyle::MiniMaxH3,
                        )?;
                        self.prompt_cache.insert(
                            &req.prompt,
                            &cond_imgs,
                            Qwen3VlPromptStyle::MiniMaxH3,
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
                                &cond_imgs,
                                Qwen3VlPromptStyle::MiniMaxH3,
                            )?;
                            self.prompt_cache.insert(
                                neg_str,
                                &cond_imgs,
                                Qwen3VlPromptStyle::MiniMaxH3,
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

        // Stage 2: Encode optional first/last frames through MiniMaxH3VideoVAE 3D CNN encoder.
        check_cancelled(cancel)?;
        let lh = (req.height as usize) / 16;
        let lw = (req.width as usize) / 16;
        let timing = ClipTiming {
            fps: req.fps,
            leading_frames: vvae_cfg.vae_token_drop,
        };
        let lt = (req.frames as usize + timing.leading_frames).div_ceil(VIDEO_FRAMES_PER_LATENT);
        let ph = lh / dit_cfg.patch_size[1];
        let pw = lw / dit_cfg.patch_size[2];
        let vvae_weights = self.manifest.component_weight_paths("video_vae")?;

        let mut keyframes = Vec::new();
        if req.first_frame.is_some() || req.last_frame.is_some() {
            // Single-frame 3D CNN keyframe encode needs ~0.7 GiB; keep resident DiT warm when possible.
            self.evict_cached_dit_if_tight(1_200_000_000)?;
            self.emit(
                on_progress,
                started,
                ProgressStage::EncodingImages,
                0,
                req.steps,
                "Keyframe VAE",
                None,
            );
            let vvae = MiniMaxH3VideoVae::open(vvae_cfg.clone(), &vvae_weights)?;
            if let Some(first) = &req.first_frame {
                check_cancelled(cancel)?;
                let aligned = resize_image(first, req.width, req.height)?;
                let lat =
                    vvae.encode_single_frame(&self.ops, &self.linear, &self.stream, &aligned)?;
                keyframes.push(KeyframeCond {
                    frame_index: 0,
                    patches_f32: patchify_2x2(&lat, 24, lh, lw),
                });
            }
            if let Some(last) = &req.last_frame {
                check_cancelled(cancel)?;
                let aligned = resize_image(last, req.width, req.height)?;
                let lat =
                    vvae.encode_single_frame(&self.ops, &self.linear, &self.stream, &aligned)?;
                keyframes.push(KeyframeCond {
                    frame_index: (req.frames as usize).saturating_sub(1),
                    patches_f32: patchify_2x2(&lat, 24, lh, lw),
                });
            }
            drop(vvae);
            self.ctx.synchronize()?;
        }

        // Stage 3: Load (or reuse warm resident) MiniMax-H3 DiT and denoise with 2M + True CFG.
        check_cancelled(cancel)?;
        let dit_weights = self.manifest.component_weight_paths("transformer")?;
        let lora_ref = lora_path.as_deref().map(|p| (p, req.lora_strength));
        let dit_key: DitCacheKey = (lora_path.clone(), req.lora_strength.to_bits());
        if self.cached_dit.as_ref().is_some_and(|(k, _)| *k != dit_key) {
            self.cached_dit = None;
            self.ctx.synchronize()?;
        }
        let mut dit = if self.cached_dit.is_some() && self.free_vram_bytes() >= 1_200_000_000 {
            self.emit(
                on_progress,
                started,
                ProgressStage::LoadingTransformer,
                0,
                req.steps,
                "MiniMax-H3 NVFP4 (warm)",
                None,
            );
            self.cached_dit.take().unwrap().1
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
                "MiniMax-H3 NVFP4",
                None,
            );
            MiniMaxH3DiT::open(dit_cfg, &dit_weights, lora_ref, &self.ctx)?
        };
        let sched_comp = self.manifest.components.get("scheduler");
        let v_shift = sched_comp.and_then(|c| c.video_shift).unwrap_or(12.0);
        let a_shift = sched_comp.and_then(|c| c.audio_shift).unwrap_or(3.0);
        let audio_scale = if a_shift > 0.0 {
            v_shift / a_shift
        } else {
            1.0
        };
        let v_sched = FlowMatchEulerScheduler::new(FlowMatchConfig::fixed_shift(v_shift));
        let a_sched = FlowMatchEulerScheduler::new(FlowMatchConfig::fixed_shift(a_shift));

        let audio_steps = if req.generate_audio {
            (u64::from(req.frames) * u64::from(AUDIO_LATENT_HZ)).div_ceil(u64::from(req.fps))
                as usize
        } else {
            0
        };
        let audio_elements = audio_steps * 2 * 32;
        let audio = (audio_steps > 0)
            .then(|| {
                sample_noise_gpu(
                    &self.ops,
                    &self.stream,
                    audio_elements,
                    req.seed.wrapping_add(1),
                )
            })
            .transpose()?;
        let positive_audio = audio
            .as_ref()
            .map(|_| GpuBuffer::alloc(audio_elements * 4))
            .transpose()?;
        let negative_audio = (audio.is_some() && neg_cond.is_some())
            .then(|| GpuBuffer::alloc(audio_elements * 4))
            .transpose()?;
        let max_text_len = pos_cond
            .seq_len
            .max(neg_cond.as_ref().map_or(0, |neg| neg.seq_len));
        let workspace = dit.workspace(
            &self.stream,
            max_text_len,
            lt,
            lh,
            lw,
            &keyframes,
            audio_steps,
        )?;
        let make_conditioning = |cond: &crate::media::qwen3_vl::Qwen3VlOutput| {
            dit.conditioning(
                &self.ops,
                &self.linear,
                &self.stream,
                &cond.hidden_bf16,
                cond.seq_len,
                lt,
                lh,
                lw,
                &keyframes,
                timing,
                audio_steps,
                &workspace,
            )
        };
        let positive = make_conditioning(&pos_cond)?;
        let negative = neg_cond.as_ref().map(make_conditioning).transpose()?;

        let v_traj = v_sched.build_schedule(req.steps as usize, lt * ph * pw);
        let a_traj = a_sched.build_schedule(req.steps as usize, lt * ph * pw);
        let curves = dit.curve_inputs(&v_traj.sigmas, &a_traj.sigmas)?;
        let use_2m = lora_path.is_none() && v_traj.steps() >= 10;
        let video_tokens = lt * ph * pw;
        let video = sample_noise_gpu(&self.ops, &self.stream, video_tokens * 96, req.seed)?;
        let kernels = MediaStep::load()?;
        let mut sampler = GpuFlowSampler::new(
            video,
            video_tokens,
            96,
            negative.is_some(),
            use_2m,
            on_progress.is_some(),
        )?;
        self.emit(
            on_progress,
            started,
            ProgressStage::Denoising,
            0,
            req.steps,
            "MiniMax-H3",
            None,
        );
        for step_idx in 0..v_traj.steps() {
            check_cancelled(cancel)?;
            let step_t0 = Instant::now();
            let sigma_v = v_traj.sigmas[step_idx];
            let sigma_a = a_traj.sigmas[step_idx];
            let dt_v = -v_traj.dt(step_idx);
            let scaled_audio = (audio_scale - 1.0).abs() > 1e-6;
            let carry = if scaled_audio {
                sigma_a / sigma_v.max(1e-6)
            } else {
                1.0
            };
            let input = H3StepInput {
                video: sampler.sample.ptr(),
                audio: audio.as_ref().map(GpuBuffer::ptr),
                video_velocity: sampler.positive.ptr(),
                audio_velocity: positive_audio.as_ref().map(GpuBuffer::ptr),
                curves: curves.ptr().offset(step_idx * 256),
                carry,
            };
            dit.forward_step(
                &self.ops,
                &self.linear,
                &kernels,
                &self.stream,
                &positive,
                &workspace,
                input,
            )?;
            if let Some((negative, output)) = negative.as_ref().zip(sampler.negative.as_ref()) {
                dit.forward_step(
                    &self.ops,
                    &self.linear,
                    &kernels,
                    &self.stream,
                    negative,
                    &workspace,
                    H3StepInput {
                        video_velocity: output.ptr(),
                        audio_velocity: negative_audio.as_ref().map(GpuBuffer::ptr),
                        ..input
                    },
                )?;
            }
            if let Some((audio, velocity)) = audio.as_ref().zip(positive_audio.as_ref()) {
                unsafe {
                    if let Some(negative) = &negative_audio {
                        kernels.true_cfg(
                            &self.stream,
                            velocity.ptr(),
                            negative.ptr(),
                            audio_steps * 2,
                            32,
                            req.guidance_scale,
                        )?;
                    }
                    kernels.audio_update(
                        &self.stream,
                        MediaAudioStepArgs {
                            sample: audio.ptr(),
                            velocity: velocity.ptr(),
                            count: audio_elements,
                            dt: dt_v,
                            carry,
                            audio_scale: if scaled_audio { audio_scale } else { 1.0 },
                            sigma: sigma_a,
                        },
                    )?;
                }
            }
            let preview_b64 = sampler
                .update(
                    &kernels,
                    &self.stream,
                    req.guidance_scale,
                    dt_v,
                    sigma_v,
                    step_idx + 1 == v_traj.steps(),
                )?
                .and_then(|preview| {
                    encode_video_latent_filmstrip_png(&preview, lt, lh, lw, 24, 180)
                })
                .map(|png| BASE64.encode(png));
            let step_ms = step_t0.elapsed().as_millis() as u64;
            self.emit(
                on_progress,
                started,
                ProgressStage::Denoising,
                (step_idx + 1) as u32,
                req.steps,
                format!("MiniMax-H3 ({step_ms} ms/step)"),
                preview_b64,
            );
        }

        let vid_patches = sampler.read_sample()?;
        let aud_latents = audio
            .map(|audio| audio.read_f32(audio_elements))
            .transpose()?;
        drop((
            sampler,
            workspace,
            positive,
            negative,
            positive_audio,
            negative_audio,
            kernels,
            curves,
        ));
        self.ops.release_scratch(&self.stream)?;
        // Keep resident MiniMax-H3 DiT warm across small clips (<= 6 ViT3D tiles),
        // or drop it before multi-tile HD decode so all 36 ViT3D blocks stay VRAM-resident.
        let vae_tiles = count_latent_tiles(lh, 16, 4) * count_latent_tiles(lw, 16, 4);
        if vae_tiles <= 6 && self.free_vram_bytes() >= 1_800_000_000 {
            self.cached_dit = Some((dit_key, dit));
        } else {
            drop(dit);
            self.ctx.synchronize()?;
        }

        // Stage 4: Decode video frames via 36-layer ViT3D Video VAE.
        check_cancelled(cancel)?;
        self.emit(
            on_progress,
            started,
            ProgressStage::DecodingVideo,
            req.steps,
            req.steps,
            "ViT3D Video VAE",
            None,
        );
        let latents_thwc = unpatchify_2x2(&vid_patches, lt, lh, lw, 24);
        let free_vram = self.ctx.memory_info().map(|(f, _)| f as u64).unwrap_or(0);
        let vvae = MiniMaxH3VideoVae::open(vvae_cfg, &vvae_weights)?;
        let mut frames = vvae.decode_clip(
            &self.ops,
            &self.linear,
            &self.stream,
            &latents_thwc,
            lt,
            lh,
            lw,
            free_vram,
        )?;
        if frames.len() < req.frames as usize {
            return Err(EngineError::InvalidMediaRequest(format!(
                "MiniMax-H3 decoded {} of {} requested frames",
                frames.len(),
                req.frames,
            )));
        }
        frames.truncate(req.frames as usize);
        drop(vvae);
        self.ctx.synchronize()?;

        // Stage 5: Optional stereo audio decode via BigVGAN Audio VAE.
        check_cancelled(cancel)?;
        let audio = if let Some(mut aud_latents) = aud_latents {
            self.emit(
                on_progress,
                started,
                ProgressStage::DecodingAudio,
                req.steps,
                req.steps,
                "BigVGAN Stereo Audio",
                None,
            );
            if (audio_scale - 1.0).abs() > 1e-6 {
                let inv = 1.0 / audio_scale;
                for v in &mut aud_latents {
                    *v *= inv;
                }
            }
            let avae_weights = self.manifest.component_weight_paths("audio_vae")?;
            let avae = MiniMaxH3AudioVae::open(avae_cfg, &avae_weights)?;
            let half = audio_steps * 32;
            let mut buf = avae.decode_stereo(
                &self.ops,
                &self.stream,
                &aud_latents[..half],
                &aud_latents[half..],
                audio_steps,
            )?;
            let fps = u64::from(req.fps);
            let target_frames =
                (u64::from(req.frames) * u64::from(buf.sample_rate) + fps / 2) / fps;
            let target_samples = target_frames as usize * usize::from(buf.channels);
            buf.samples.resize(target_samples, 0.0);
            drop(avae);
            self.ctx.synchronize()?;
            Some(buf)
        } else {
            None
        };

        self.sample_vram_bytes();
        check_cancelled(cancel)?;
        Ok(VideoOutput {
            frames,
            fps: req.fps,
            audio,
            seed: req.seed,
            steps: req.steps,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }
}

fn count_latent_tiles(size: usize, tile: usize, overlap: usize) -> usize {
    if size <= tile {
        return 1;
    }
    let stride = (tile - overlap).max(1);
    (size - overlap).div_ceil(stride)
}

fn sample_noise_gpu(ops: &KernelOps, stream: &Stream, n: usize, seed: u64) -> Result<GpuBuffer> {
    let buf = GpuBuffer::alloc(n * 4)?;
    unsafe {
        ops.philox_randn_f32(stream, buf.ptr(), n as u64, seed)?;
    }
    stream.synchronize()?;
    Ok(buf)
}

fn patchify_2x2(chw: &[f32], c: usize, lh: usize, lw: usize) -> Vec<f32> {
    let ph = lh / 2;
    let pw = lw / 2;
    let mut out = vec![0f32; ph * pw * c * 4];
    for py in 0..ph {
        for px in 0..pw {
            let dst = (py * pw + px) * c * 4;
            let mut k = 0;
            for ch in 0..c {
                for dy in 0..2 {
                    for dx in 0..2 {
                        out[dst + k] = chw[ch * (lh * lw) + (py * 2 + dy) * lw + (px * 2 + dx)];
                        k += 1;
                    }
                }
            }
        }
    }
    out
}

fn unpatchify_2x2(patches: &[f32], lt: usize, lh: usize, lw: usize, c: usize) -> Vec<f32> {
    let ph = lh / 2;
    let pw = lw / 2;
    let mut out = vec![0f32; lt * lh * lw * c];
    for t in 0..lt {
        for py in 0..ph {
            for px in 0..pw {
                let src = ((t * ph + py) * pw + px) * c * 4;
                let mut k = 0;
                for ch in 0..c {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let idx = ((t * lh + py * 2 + dy) * lw + px * 2 + dx) * c + ch;
                            out[idx] = patches[src + k];
                            k += 1;
                        }
                    }
                }
            }
        }
    }
    out
}
