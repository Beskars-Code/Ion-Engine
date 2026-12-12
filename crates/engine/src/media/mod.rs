//! Media generation seams (`MediaPipeline`, `NoiseScheduler`, `WorkflowStage`)
//! for pure Rust + CUDA image, video, and 3D mesh models.

pub mod birefnet;
pub mod blip3d;
pub mod codec;
pub mod dinov3;
pub mod factory;
pub mod flux2;
pub mod mesh;
pub mod minimax_h3;
pub mod qwen3_vl;
pub mod qwen_image21;
pub mod resample;
pub mod scheduler;
pub mod streaming;
pub mod workflow;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ion_model::{ModelCapability, ModelKind, ModelManifest};
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, Result};

pub use mesh::{MeshOutput, MeshRequest, MeshSampling, StageSampling};
pub use scheduler::{FlowMatchConfig, FlowMatchEulerScheduler, NoiseScheduler, SigmaSchedule};
pub use workflow::{WorkflowArtifact, WorkflowGraph, WorkflowNode, WorkflowStage};

/// Maximum decoded input image dimension on either axis.
pub const MAX_INPUT_IMAGE_DIM: u32 = 4096;
/// Maximum aggregate pixels across all input images on one request (32 MP).
pub const MAX_AGGREGATE_INPUT_PIXELS: u64 = 33_554_432;
/// Maximum prompt byte length accepted at the boundary.
pub const MAX_PROMPT_BYTES: usize = 16_384;
/// Maximum input reference images for image editing.
pub const MAX_IMAGE_INPUTS: usize = 10;
/// Maximum extra reference images for video generation.
pub const MAX_VIDEO_REFERENCES: usize = 4;
/// Maximum output image pixel area (`4096 x 4096`, 16.8 MP).
pub const MAX_IMAGE_OUTPUT_PIXELS: u64 = 16_777_216;
/// Maximum MiniMax-H3 latent patch tokens (`1280 x 768 x 97` = 24,000 tokens).
pub const MAX_VIDEO_LATENT_TOKENS: u64 = 24_576;

/// Uncompressed image pixels (8-bit RGBA, row-major).
#[derive(Clone, Debug)]
pub struct ImageBuffer {
    pub width: u32,
    pub height: u32,
    /// Tightly packed `width * height * 4` RGBA bytes.
    pub rgba: Vec<u8>,
}

impl ImageBuffer {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidMediaRequest("image dimensions overflow".into()))?;
        if width == 0 || height == 0 || rgba.len() != expected {
            return Err(EngineError::InvalidMediaRequest(format!(
                "image buffer len {} does not match {width}x{height}x4",
                rgba.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }
}

/// Interleaved floating-point PCM audio (`[-1.0, 1.0]`).
#[derive(Clone, Debug)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

/// Validated image generation or editing request.
#[derive(Clone, Debug)]
pub struct ImageRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    /// Optional reference / source images for editing (empty for pure T2I).
    pub input_images: Vec<ImageBuffer>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance_scale: f32,
    pub seed: u64,
    /// Optional LoRA name or path (such as `"turbo-4step"`).
    pub lora: Option<String>,
    pub lora_strength: f32,
}

impl ImageRequest {
    pub fn validate(&self, manifest: &ModelManifest) -> Result<()> {
        if self.prompt.len() > MAX_PROMPT_BYTES {
            return Err(EngineError::InvalidMediaRequest(format!(
                "prompt exceeds {MAX_PROMPT_BYTES} bytes"
            )));
        }
        if let Some(neg) = &self.negative_prompt
            && neg.len() > MAX_PROMPT_BYTES
        {
            return Err(EngineError::InvalidMediaRequest(format!(
                "negative_prompt exceeds {MAX_PROMPT_BYTES} bytes"
            )));
        }
        if self.width < 64 || self.height < 64 || self.width > 4096 || self.height > 4096 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "image size {}x{} must be within 64..=4096",
                self.width, self.height
            )));
        }
        if (self.width as u64) * (self.height as u64) > MAX_IMAGE_OUTPUT_PIXELS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "image area {}x{} exceeds {} pixels",
                self.width, self.height, MAX_IMAGE_OUTPUT_PIXELS
            )));
        }
        if self.width % 16 != 0 || self.height % 16 != 0 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "image size {}x{} must be divisible by 16",
                self.width, self.height
            )));
        }
        if self.steps == 0 || self.steps > 200 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "steps {} must be within 1..=200",
                self.steps
            )));
        }
        if !self.guidance_scale.is_finite() || !(0.0..=30.0).contains(&self.guidance_scale) {
            return Err(EngineError::InvalidMediaRequest(format!(
                "guidance_scale {} must be finite within 0.0..=30.0",
                self.guidance_scale
            )));
        }
        if !self.lora_strength.is_finite() || !(0.0..=4.0).contains(&self.lora_strength) {
            return Err(EngineError::InvalidMediaRequest(format!(
                "lora_strength {} must be finite within 0.0..=4.0",
                self.lora_strength
            )));
        }
        let _ = resolve_registered_lora(manifest, self.lora.as_deref())?;
        if !self.input_images.is_empty() && !manifest.has_capability(ModelCapability::ImageEdit) {
            return Err(EngineError::UnsupportedCapability {
                model: manifest.id.clone(),
                capability: "image_edit".into(),
            });
        }
        validate_input_image_extents(&self.input_images)?;
        factory::validate_family_image_request(manifest, self)?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ImageOutput {
    pub image: ImageBuffer,
    pub seed: u64,
    pub steps: u32,
    pub elapsed_ms: u64,
}

/// Validated video (+ optional stereo audio) generation request.
#[derive(Clone, Debug)]
pub struct VideoRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub first_frame: Option<ImageBuffer>,
    pub last_frame: Option<ImageBuffer>,
    pub reference_images: Vec<ImageBuffer>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub guidance_scale: f32,
    pub seed: u64,
    pub generate_audio: bool,
    pub lora: Option<String>,
    pub lora_strength: f32,
}

impl VideoRequest {
    pub fn validate(&self, manifest: &ModelManifest) -> Result<()> {
        if self.prompt.len() > MAX_PROMPT_BYTES {
            return Err(EngineError::InvalidMediaRequest(format!(
                "prompt exceeds {MAX_PROMPT_BYTES} bytes"
            )));
        }
        if self.width < 128 || self.height < 128 || self.width > 2048 || self.height > 2048 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "video size {}x{} must be within 128..=2048",
                self.width, self.height
            )));
        }
        if self.width % 32 != 0 || self.height % 32 != 0 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "video size {}x{} must be divisible by 32",
                self.width, self.height
            )));
        }
        if self.frames == 0 || self.frames > 361 || self.steps == 0 || self.steps > 200 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "frames ({}) must be 1..=361 and steps ({}) must be 1..=200",
                self.frames, self.steps
            )));
        }
        if self.fps == 0 || self.fps > 60 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "fps ({}) must be within 1..=60",
                self.fps
            )));
        }
        if !self.guidance_scale.is_finite() || !(0.0..=30.0).contains(&self.guidance_scale) {
            return Err(EngineError::InvalidMediaRequest(format!(
                "guidance_scale {} must be finite within 0.0..=30.0",
                self.guidance_scale
            )));
        }
        if !self.lora_strength.is_finite() || !(0.0..=4.0).contains(&self.lora_strength) {
            return Err(EngineError::InvalidMediaRequest(format!(
                "lora_strength {} must be finite within 0.0..=4.0",
                self.lora_strength
            )));
        }
        let _ = resolve_registered_lora(manifest, self.lora.as_deref())?;
        let has_frame_cond = self.first_frame.is_some()
            || self.last_frame.is_some()
            || !self.reference_images.is_empty();
        if has_frame_cond && !manifest.has_capability(ModelCapability::ImageToVideo) {
            return Err(EngineError::UnsupportedCapability {
                model: manifest.id.clone(),
                capability: "image_to_video".into(),
            });
        }
        if self.last_frame.is_some() && !manifest.has_capability(ModelCapability::FirstLastFrame) {
            return Err(EngineError::UnsupportedCapability {
                model: manifest.id.clone(),
                capability: "first_last_frame".into(),
            });
        }
        let all_imgs: Vec<ImageBuffer> = self
            .first_frame
            .iter()
            .chain(self.last_frame.iter())
            .chain(self.reference_images.iter())
            .cloned()
            .collect();
        validate_input_image_extents(&all_imgs)?;
        if self.generate_audio && !manifest.has_capability(ModelCapability::Audio) {
            return Err(EngineError::UnsupportedCapability {
                model: manifest.id.clone(),
                capability: "audio".into(),
            });
        }
        factory::validate_family_video_request(manifest, self)?;
        Ok(())
    }
}

/// Resolves an optional LoRA selector exclusively against manifest-registered
/// LoRAs (or explicit `"none"` / empty to disable). Rejects arbitrary paths or
/// misspelled names at the boundary.
pub fn resolve_registered_lora(
    manifest: &ModelManifest,
    requested: Option<&str>,
) -> Result<Option<PathBuf>> {
    let Some(wanted) = requested.or(manifest.defaults.lora.as_deref()) else {
        return Ok(None);
    };
    let trimmed = wanted.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    if let Some(found) = manifest
        .loras
        .iter()
        .find(|l| l.name == trimmed || l.path == trimmed)
    {
        return Ok(Some(manifest.resolve_path(&found.path)));
    }
    let available: Vec<&str> = manifest.loras.iter().map(|l| l.name.as_str()).collect();
    Err(EngineError::InvalidMediaRequest(format!(
        "unknown lora `{trimmed}` for model `{}` (available: [{}], or `none`)",
        manifest.id,
        available.join(", ")
    )))
}

pub fn validate_input_image_extents(images: &[ImageBuffer]) -> Result<()> {
    let mut total_pixels = 0u64;
    for img in images {
        if img.width == 0 || img.height == 0 || img.width > MAX_INPUT_IMAGE_DIM || img.height > MAX_INPUT_IMAGE_DIM {
            return Err(EngineError::InvalidMediaRequest(format!(
                "input image {}x{} exceeds maximum 1..={MAX_INPUT_IMAGE_DIM}",
                img.width, img.height
            )));
        }
        total_pixels = total_pixels.saturating_add((img.width as u64) * (img.height as u64));
        if total_pixels > MAX_AGGREGATE_INPUT_PIXELS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "aggregate input image area exceeds {MAX_AGGREGATE_INPUT_PIXELS} pixels"
            )));
        }
    }
    Ok(())
}

pub fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(EngineError::Cancelled);
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct VideoOutput {
    pub frames: Vec<ImageBuffer>,
    pub fps: u32,
    pub audio: Option<AudioBuffer>,
    pub seed: u64,
    pub steps: u32,
    pub elapsed_ms: u64,
}

/// Lifecycle phase emitted while a multi-stage media generation runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgressStage {
    Switching,
    LoadingEncoder,
    EncodingPrompt,
    EncodingImages,
    RemovingBackground,
    LoadingTransformer,
    Denoising,
    LoadingVae,
    DecodingVideo,
    DecodingAudio,
    Saving,
    SamplingStructure,
    DecodingStructure,
    SamplingShape,
    DecodingShape,
    SamplingTexture,
    DecodingTexture,
    BuildingMesh,
    BakingTexture,
}

/// Live telemetry event streamed over SSE to CLI and GPUI clients.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub stage: ProgressStage,
    pub step: u32,
    pub total_steps: u32,
    pub vram_used_mib: u64,
    #[serde(default)]
    pub vram_total_mib: u64,
    #[serde(default)]
    pub elapsed_ms: u64,
    pub message: String,
    /// Optional base64-encoded PNG preview of the live `x0_hat` latent estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_b64: Option<String>,
}

pub type ProgressCallback = Arc<dyn Fn(ProgressEvent) + Send + Sync>;

/// Core execution seam for image, video, and mesh pipelines.
///
/// Pipelines live on the dedicated CUDA worker thread (CUDA streams and contexts
/// are thread-bound, matching `Qwen4Runtime`).
pub trait MediaPipeline {
    fn manifest(&self) -> &ModelManifest;

    fn kind(&self) -> ModelKind {
        self.manifest().kind
    }

    fn active_vram_bytes(&self) -> u64;

    fn generate_image(
        &mut self,
        _req: &ImageRequest,
        _on_progress: Option<&ProgressCallback>,
        _cancel: Option<&AtomicBool>,
    ) -> Result<ImageOutput> {
        Err(EngineError::UnsupportedCapability {
            model: self.manifest().id.clone(),
            capability: "text_to_image".into(),
        })
    }

    fn generate_video(
        &mut self,
        _req: &VideoRequest,
        _on_progress: Option<&ProgressCallback>,
        _cancel: Option<&AtomicBool>,
    ) -> Result<VideoOutput> {
        Err(EngineError::UnsupportedCapability {
            model: self.manifest().id.clone(),
            capability: "text_to_video".into(),
        })
    }

    fn generate_mesh(
        &mut self,
        _req: &MeshRequest,
        _on_progress: Option<&ProgressCallback>,
        _cancel: Option<&AtomicBool>,
    ) -> Result<MeshOutput> {
        Err(EngineError::UnsupportedCapability {
            model: self.manifest().id.clone(),
            capability: "text_to_3d".into(),
        })
    }
}
