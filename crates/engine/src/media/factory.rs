//! Media model family seam (`MediaFamily`) and registry.
//!
//! Adding a new image or video model family (for example FLUX.2 or Wan2.2)
//! implements [`MediaFamily`] and adds one entry to [`MEDIA_FAMILIES`] without
//! editing manifest discovery, HTTP validation, `ResidencyManager`, or `ion serve`.

use std::sync::Arc;

use ion_hal::Context;
use ion_model::{ModelCapability, ModelKind, ModelManifest};

use super::flux2::Flux2KleinPipeline;
use super::ideogram46::Ideogram46Pipeline;
use super::minimax_h3::MiniMaxH3Pipeline;
use super::qwen_image21::{QwenImage21Pipeline, estimate_edit_prefix_kv_bytes};
use super::{
    ImageRequest, MAX_AGGREGATE_INPUT_PIXELS, MAX_IMAGE_INPUTS, MAX_INPUT_IMAGE_DIM,
    MAX_VIDEO_LATENT_TOKENS, MAX_VIDEO_REFERENCES, MediaPipeline, VideoRequest,
};
use crate::error::{EngineError, Result};
use crate::registry::MediaPipelineLoader;

/// Maximum prefix K/V cache bytes admitted for Qwen-Image-2.1 image editing on a
/// 16 GB discrete GPU (leaves room for block-streamed DiT, scratch, and activations).
const MAX_QWEN_IMAGE_EDIT_PREFIX_KV_BYTES: u64 = 6_000_000_000;

/// Maximum output pixel area for Qwen-Image-2.1 (`4096 x 4096`, 16.8 MP;
/// spatial VAE tiling and 4096-token chunked DiT MLP keep VRAM bounded on 16 GB).
const MAX_QWEN_IMAGE_OUTPUT_DIM: u64 = 4096;
const MAX_QWEN_IMAGE_OUTPUT_PIXELS: u64 = MAX_QWEN_IMAGE_OUTPUT_DIM * MAX_QWEN_IMAGE_OUTPUT_DIM;

/// Extension seam owning one media model family's manifest normalization,
/// component requirements, request constraints, and GPU pipeline construction.
pub trait MediaFamily: Send + Sync {
    fn family(&self) -> &'static str;

    /// Optional Diffusers `model_index.json` `_class_name` handled by this family.
    fn diffusers_class_name(&self) -> Option<&'static str> {
        None
    }

    /// Normalizes a raw Diffusers `model_index.json` manifest into canonical
    /// family ID, [`ModelKind`], and capabilities when loaded without `ion_pipeline.json`.
    fn normalize_manifest(&self, _manifest: &mut ModelManifest) {}

    fn validate_manifest(&self, manifest: &ModelManifest) -> Result<()>;

    fn validate_image_input_headers(
        &self,
        _dims: &[(u32, u32)],
        _guidance_scale: f32,
    ) -> Result<()> {
        Ok(())
    }

    fn validate_image_request(&self, _manifest: &ModelManifest, _req: &ImageRequest) -> Result<()> {
        Ok(())
    }

    fn validate_video_request(&self, _manifest: &ModelManifest, _req: &VideoRequest) -> Result<()> {
        Ok(())
    }

    fn load(&self, manifest: &ModelManifest, ctx: &Arc<Context>) -> Result<Box<dyn MediaPipeline>>;
}

struct QwenImage21Family;

impl MediaFamily for QwenImage21Family {
    fn family(&self) -> &'static str {
        "qwen_image_21"
    }

    fn diffusers_class_name(&self) -> Option<&'static str> {
        Some("QwenImage21Pipeline")
    }

    fn normalize_manifest(&self, manifest: &mut ModelManifest) {
        manifest.family = self.family().to_owned();
        manifest.kind = ModelKind::Image;
        if manifest.capabilities.is_empty() {
            manifest.capabilities = vec![ModelCapability::TextToImage, ModelCapability::ImageEdit];
        }
    }

    fn validate_manifest(&self, manifest: &ModelManifest) -> Result<()> {
        require_weighted_component(manifest, "transformer")?;
        require_weighted_component(manifest, "vae")?;
        require_weighted_component(manifest, "text_encoder")?;
        require_path_component(manifest, "tokenizer")?;
        Ok(())
    }

    fn validate_image_input_headers(&self, dims: &[(u32, u32)], guidance_scale: f32) -> Result<()> {
        if dims.len() > MAX_IMAGE_INPUTS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "at most {MAX_IMAGE_INPUTS} input reference images are supported"
            )));
        }
        if !dims.is_empty() {
            let cfg_enabled = guidance_scale > 1.0;
            let kv_bytes = estimate_edit_prefix_kv_bytes(dims, cfg_enabled);
            if kv_bytes > MAX_QWEN_IMAGE_EDIT_PREFIX_KV_BYTES {
                return Err(EngineError::InvalidMediaRequest(format!(
                    "image edit conditioning ({} input images, estimated {:.2} GiB prefix K/V cache) exceeds the {:.2} GiB single-GPU cache budget; reduce input count, resolution, or guidance_scale",
                    dims.len(),
                    kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    MAX_QWEN_IMAGE_EDIT_PREFIX_KV_BYTES as f64 / (1024.0 * 1024.0 * 1024.0),
                )));
            }
        }
        Ok(())
    }

    fn validate_image_request(&self, _manifest: &ModelManifest, req: &ImageRequest) -> Result<()> {
        let area = (req.width as u64).saturating_mul(req.height as u64);
        if area > MAX_QWEN_IMAGE_OUTPUT_PIXELS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "Qwen-Image-2.1 output {}x{} ({area} px) exceeds the 16 GB single-GPU VAE decode limit ({MAX_QWEN_IMAGE_OUTPUT_PIXELS} px, e.g. {MAX_QWEN_IMAGE_OUTPUT_DIM}x{MAX_QWEN_IMAGE_OUTPUT_DIM})",
                req.width, req.height
            )));
        }
        let dims: Vec<(u32, u32)> = req
            .input_images
            .iter()
            .map(|img| (img.width, img.height))
            .collect();
        self.validate_image_input_headers(&dims, req.guidance_scale)
    }

    fn load(&self, manifest: &ModelManifest, ctx: &Arc<Context>) -> Result<Box<dyn MediaPipeline>> {
        Ok(Box::new(QwenImage21Pipeline::open(
            manifest.clone(),
            Arc::clone(ctx),
        )?))
    }
}

struct MiniMaxH3Family;

impl MediaFamily for MiniMaxH3Family {
    fn family(&self) -> &'static str {
        "minimax_h3"
    }

    fn diffusers_class_name(&self) -> Option<&'static str> {
        Some("MiniMaxH3Pipeline")
    }

    fn normalize_manifest(&self, manifest: &mut ModelManifest) {
        manifest.family = self.family().to_owned();
        manifest.kind = ModelKind::Video;
        if manifest.capabilities.is_empty() {
            manifest.capabilities = vec![
                ModelCapability::TextToVideo,
                ModelCapability::ImageToVideo,
                ModelCapability::FirstLastFrame,
                ModelCapability::Audio,
            ];
        }
    }

    fn validate_manifest(&self, manifest: &ModelManifest) -> Result<()> {
        require_weighted_component(manifest, "transformer")?;
        require_weighted_component(manifest, "video_vae")?;
        require_weighted_component(manifest, "audio_vae")?;
        require_weighted_component(manifest, "text_encoder")?;
        require_path_component(manifest, "tokenizer")?;
        Ok(())
    }

    fn validate_video_request(&self, _manifest: &ModelManifest, req: &VideoRequest) -> Result<()> {
        let lt = ((req.frames as u64) + 3).div_ceil(4).max(1);
        let tokens = lt * ((req.height as u64) / 32) * ((req.width as u64) / 32);
        if tokens > MAX_VIDEO_LATENT_TOKENS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "video work ({}x{}x{}, {tokens} latent patches) exceeds {MAX_VIDEO_LATENT_TOKENS}",
                req.width, req.height, req.frames
            )));
        }
        if req.reference_images.len() > MAX_VIDEO_REFERENCES {
            return Err(EngineError::InvalidMediaRequest(format!(
                "at most {MAX_VIDEO_REFERENCES} video reference images are supported"
            )));
        }
        Ok(())
    }

    fn load(&self, manifest: &ModelManifest, ctx: &Arc<Context>) -> Result<Box<dyn MediaPipeline>> {
        Ok(Box::new(MiniMaxH3Pipeline::open(
            manifest.clone(),
            Arc::clone(ctx),
        )?))
    }
}

struct Flux2KleinFamily;

impl MediaFamily for Flux2KleinFamily {
    fn family(&self) -> &'static str {
        "flux2_klein"
    }

    fn diffusers_class_name(&self) -> Option<&'static str> {
        Some("Flux2KleinPipeline")
    }

    fn normalize_manifest(&self, manifest: &mut ModelManifest) {
        manifest.family = self.family().to_owned();
        manifest.kind = ModelKind::Image;
        if manifest.capabilities.is_empty() {
            manifest.capabilities = vec![ModelCapability::TextToImage, ModelCapability::ImageEdit];
        }
    }

    fn validate_manifest(&self, manifest: &ModelManifest) -> Result<()> {
        require_weighted_component(manifest, "transformer")?;
        require_weighted_component(manifest, "vae")?;
        require_weighted_component(manifest, "text_encoder")?;
        require_path_component(manifest, "tokenizer")?;
        Ok(())
    }

    fn validate_image_input_headers(
        &self,
        dims: &[(u32, u32)],
        _guidance_scale: f32,
    ) -> Result<()> {
        if dims.len() > MAX_IMAGE_INPUTS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "at most {MAX_IMAGE_INPUTS} input reference images are supported"
            )));
        }
        Ok(())
    }

    fn validate_image_request(&self, _manifest: &ModelManifest, req: &ImageRequest) -> Result<()> {
        let dims: Vec<(u32, u32)> = req
            .input_images
            .iter()
            .map(|img| (img.width, img.height))
            .collect();
        self.validate_image_input_headers(&dims, req.guidance_scale)
    }

    fn load(&self, manifest: &ModelManifest, ctx: &Arc<Context>) -> Result<Box<dyn MediaPipeline>> {
        Ok(Box::new(Flux2KleinPipeline::open(
            manifest.clone(),
            Arc::clone(ctx),
        )?))
    }
}

struct Ideogram46Family;

impl MediaFamily for Ideogram46Family {
    fn family(&self) -> &'static str {
        "ideogram46"
    }

    fn diffusers_class_name(&self) -> Option<&'static str> {
        Some("Ideogram46Pipeline")
    }

    fn normalize_manifest(&self, manifest: &mut ModelManifest) {
        manifest.family = self.family().to_owned();
        manifest.kind = ModelKind::Image;
        if manifest.capabilities.is_empty() {
            manifest.capabilities = vec![ModelCapability::TextToImage, ModelCapability::ImageEdit];
        }
    }

    fn validate_manifest(&self, manifest: &ModelManifest) -> Result<()> {
        require_weighted_component(manifest, "transformer")?;
        require_weighted_component(manifest, "vae")?;
        require_weighted_component(manifest, "text_encoder")?;
        require_path_component(manifest, "tokenizer")?;
        Ok(())
    }

    fn validate_image_input_headers(
        &self,
        dims: &[(u32, u32)],
        _guidance_scale: f32,
    ) -> Result<()> {
        if dims.len() > MAX_IMAGE_INPUTS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "at most {MAX_IMAGE_INPUTS} input reference images are supported"
            )));
        }
        Ok(())
    }

    fn validate_image_request(&self, _manifest: &ModelManifest, req: &ImageRequest) -> Result<()> {
        if req.width < 256 || req.height < 256 {
            return Err(EngineError::InvalidMediaRequest(format!(
                "Ideogram-4.6 output {}x{} requires each side >= 256",
                req.width, req.height
            )));
        }
        let dims: Vec<(u32, u32)> = req
            .input_images
            .iter()
            .map(|img| (img.width, img.height))
            .collect();
        self.validate_image_input_headers(&dims, req.guidance_scale)
    }

    fn load(&self, manifest: &ModelManifest, ctx: &Arc<Context>) -> Result<Box<dyn MediaPipeline>> {
        Ok(Box::new(Ideogram46Pipeline::open(
            manifest.clone(),
            Arc::clone(ctx),
        )?))
    }
}

static MEDIA_FAMILIES: &[&dyn MediaFamily] = &[
    &QwenImage21Family,
    &MiniMaxH3Family,
    &Flux2KleinFamily,
    &Ideogram46Family,
];

pub fn find_media_family(family_or_class: &str) -> Result<&'static dyn MediaFamily> {
    MEDIA_FAMILIES
        .iter()
        .copied()
        .find(|spec| {
            spec.family() == family_or_class || spec.diffusers_class_name() == Some(family_or_class)
        })
        .ok_or_else(|| {
            let supported: Vec<&str> = MEDIA_FAMILIES.iter().map(|s| s.family()).collect();
            EngineError::InvalidMediaRequest(format!(
                "unsupported media model family `{family_or_class}` (supported: {})",
                supported.join(", ")
            ))
        })
}

pub fn normalize_and_validate_manifest(manifest: &mut ModelManifest) -> Result<()> {
    let spec = find_media_family(&manifest.family)?;
    spec.normalize_manifest(manifest);
    spec.validate_manifest(manifest)
}

pub fn validate_family_image_headers(
    manifest: &ModelManifest,
    dims: &[(u32, u32)],
    guidance_scale: f32,
) -> Result<()> {
    find_media_family(&manifest.family)?.validate_image_input_headers(dims, guidance_scale)
}

/// Validates input image header dimensions against both global single-image /
/// aggregate pixel ceilings and the active media family's cache budget (used by
/// both HTTP admission and `ion-ui` pre-flight checks).
pub fn validate_image_attachments_for_family(
    family: &str,
    dims: &[(u32, u32)],
    guidance_scale: f32,
) -> Result<()> {
    let mut total_pixels = 0u64;
    for &(w, h) in dims {
        if w == 0 || h == 0 || w > MAX_INPUT_IMAGE_DIM || h > MAX_INPUT_IMAGE_DIM {
            return Err(EngineError::InvalidMediaRequest(format!(
                "input image {w}x{h} exceeds maximum 1..={MAX_INPUT_IMAGE_DIM}"
            )));
        }
        total_pixels = total_pixels.saturating_add((w as u64).saturating_mul(h as u64));
        if total_pixels > MAX_AGGREGATE_INPUT_PIXELS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "aggregate input image area exceeds {MAX_AGGREGATE_INPUT_PIXELS} pixels"
            )));
        }
    }
    if let Ok(spec) = find_media_family(family) {
        spec.validate_image_input_headers(dims, guidance_scale)?;
    }
    Ok(())
}

pub fn validate_family_image_request(manifest: &ModelManifest, req: &ImageRequest) -> Result<()> {
    find_media_family(&manifest.family)?.validate_image_request(manifest, req)
}

pub fn validate_family_video_request(manifest: &ModelManifest, req: &VideoRequest) -> Result<()> {
    find_media_family(&manifest.family)?.validate_video_request(manifest, req)
}

/// Instantiates the concrete [`MediaPipeline`] for `manifest.family`.
pub fn load_media_pipeline(
    manifest: &ModelManifest,
    ctx: &Arc<Context>,
) -> Result<Box<dyn MediaPipeline>> {
    let spec = find_media_family(&manifest.family)?;
    spec.validate_manifest(manifest)?;
    spec.load(manifest, ctx)
}

/// Returns the default [`MediaPipelineLoader`] for [`crate::ResidencyManager`].
pub fn default_media_loader() -> MediaPipelineLoader {
    Arc::new(load_media_pipeline)
}

fn require_weighted_component(manifest: &ModelManifest, name: &str) -> Result<()> {
    let comp = manifest.component(name)?;
    let cfg = comp.config.as_deref().ok_or_else(|| {
        EngineError::InvalidMediaRequest(format!(
            "model `{}` component `{name}` is missing a config path",
            manifest.id
        ))
    })?;
    if !manifest.resolve_path(cfg).is_file() {
        return Err(EngineError::InvalidMediaRequest(format!(
            "model `{}` component `{name}` config not found: {cfg}",
            manifest.id
        )));
    }
    if comp.weights.is_empty() {
        return Err(EngineError::InvalidMediaRequest(format!(
            "model `{}` component `{name}` has no weight files",
            manifest.id
        )));
    }
    for w in &comp.weights {
        if !manifest.resolve_path(w).is_file() {
            return Err(EngineError::InvalidMediaRequest(format!(
                "model `{}` component `{name}` weight not found: {w}",
                manifest.id
            )));
        }
    }
    Ok(())
}

fn require_path_component(manifest: &ModelManifest, name: &str) -> Result<()> {
    let comp = manifest.component(name)?;
    let rel = comp.path.as_deref().ok_or_else(|| {
        EngineError::InvalidMediaRequest(format!(
            "model `{}` component `{name}` is missing a file path",
            manifest.id
        ))
    })?;
    if !manifest.resolve_path(rel).is_file() {
        return Err(EngineError::InvalidMediaRequest(format!(
            "model `{}` component `{name}` file not found: {rel}",
            manifest.id
        )));
    }
    Ok(())
}
