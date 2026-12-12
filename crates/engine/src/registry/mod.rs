//! Multi-model registry and GPU residency manager.
//!
//! Enforces Rule 2: only one active heavy GPU pipeline resides in VRAM at a
//! time on a 16 GB discrete GPU. Switching models drops the previous pipeline
//! and synchronizes the CUDA context before loading the replacement.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use ion_hal::Context;
use ion_model::{
    MediaDefaults, ModelCapability, ModelKind, ModelManifest, discover_models,
};
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, Result};
use crate::media::{
    ImageOutput, ImageRequest, MediaPipeline, MeshOutput, MeshRequest, ProgressCallback,
    VideoOutput, VideoRequest,
};

/// Public model summary served by `GET /v1/models` and `GET /v1/status`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub kind: ModelKind,
    pub family: String,
    pub capabilities: Vec<ModelCapability>,
    pub defaults: MediaDefaults,
    pub loras: Vec<String>,
    pub active: bool,
}

/// Catalog of registered text, image, video, and mesh checkpoints.
#[derive(Clone, Debug)]
pub struct ModelRegistry {
    manifests: BTreeMap<String, ModelManifest>,
    default_id: String,
}

impl ModelRegistry {
    /// Builds a registry from an explicit list of checkpoint paths and/or model
    /// root directories (such as `Z:/models`).
    ///
    /// When a single direct checkpoint path is passed (legacy `ion serve <model>`),
    /// the exact CLI string is preserved as the model's canonical ID so existing
    /// single-model OpenAI clients continue working unchanged (Rule 1).
    pub fn from_specs(specs: &[String]) -> Result<Self> {
        let mut manifests = BTreeMap::new();
        let mut first_id: Option<String> = None;
        let single_direct = specs.len() == 1 && is_direct_checkpoint_spec(&specs[0]);

        for spec in specs {
            let discovered = discover_spec(spec)?;
            for mut manifest in discovered {
                if manifest.kind != ModelKind::Text {
                    if let Err(err) =
                        crate::media::factory::normalize_and_validate_manifest(&mut manifest)
                    {
                        if specs.len() == 1 && is_direct_checkpoint_spec(spec) {
                            return Err(err);
                        }
                        continue;
                    }
                }
                if single_direct && manifest.kind == ModelKind::Text {
                    manifest.id = spec.clone();
                }
                if first_id.is_none() {
                    first_id = Some(manifest.id.clone());
                }
                manifests.insert(manifest.id.clone(), manifest);
            }
        }
        let default_id = first_id.ok_or_else(|| {
            EngineError::InvalidMediaRequest("no valid models discovered".into())
        })?;
        Ok(Self {
            manifests,
            default_id,
        })
    }

    pub fn default_id(&self) -> &str {
        &self.default_id
    }

    pub fn get(&self, id: &str) -> Result<&ModelManifest> {
        self.manifests
            .get(id)
            .ok_or_else(|| EngineError::UnknownModel(id.to_owned()))
    }

    pub fn descriptors(&self, active_id: Option<&str>) -> Vec<ModelDescriptor> {
        self.manifests
            .values()
            .map(|m| ModelDescriptor {
                id: m.id.clone(),
                kind: m.kind,
                family: m.family.clone(),
                capabilities: m.capabilities.clone(),
                defaults: m.defaults.clone(),
                loras: m.loras.iter().map(|l| l.name.clone()).collect(),
                active: active_id == Some(m.id.as_str()),
            })
            .collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = &ModelManifest> {
        self.manifests.values()
    }
}

fn is_direct_checkpoint_spec(spec: &str) -> bool {
    let p = Path::new(spec);
    if !p.exists() {
        return true;
    }
    p.join("config.json").is_file()
        || p.join("ion_pipeline.json").is_file()
        || p.join("model_index.json").is_file()
}

fn discover_spec(spec: &str) -> Result<Vec<ModelManifest>> {
    let path = Path::new(spec);
    if path.exists() {
        return Ok(discover_models(path)?);
    }
    Ok(vec![ModelManifest::open(spec)?])
}

/// Factory callback that instantiates a [`MediaPipeline`] on the GPU worker thread.
pub type MediaPipelineLoader =
    Arc<dyn Fn(&ModelManifest, &Arc<Context>) -> Result<Box<dyn MediaPipeline>>>;

/// Owns the currently resident media pipeline and guarantees deterministic VRAM
/// release before loading another model.
pub struct ResidencyManager {
    ctx: Arc<Context>,
    registry: ModelRegistry,
    loader: MediaPipelineLoader,
    active_id: Option<String>,
    active_media: Option<Box<dyn MediaPipeline>>,
}

impl ResidencyManager {
    pub fn new(ctx: Arc<Context>, registry: ModelRegistry, loader: MediaPipelineLoader) -> Self {
        Self {
            ctx,
            registry,
            loader,
            active_id: None,
            active_media: None,
        }
    }

    pub fn registry(&self) -> &ModelRegistry {
        &self.registry
    }

    pub fn active_id(&self) -> Option<&str> {
        self.active_id.as_deref()
    }

    pub fn active_vram_bytes(&self) -> u64 {
        self.active_media
            .as_ref()
            .map_or(0, |pipe| pipe.active_vram_bytes())
    }

    /// Drops the currently resident media pipeline and synchronizes the GPU
    /// before allocating any replacement model.
    pub fn unload_active(&mut self) -> Result<()> {
        if self.active_media.take().is_some() {
            self.ctx.synchronize()?;
        }
        self.active_id = None;
        Ok(())
    }

    /// Ensures `model_id` is resident as the active media pipeline.
    pub fn ensure_media_active(&mut self, model_id: &str) -> Result<&mut (dyn MediaPipeline + '_)> {
        if self.active_id.as_deref() != Some(model_id) || self.active_media.is_none() {
            self.unload_active()?;
            let manifest = self.registry.get(model_id)?.clone();
            let pipeline = (self.loader)(&manifest, &self.ctx)?;
            self.active_id = Some(manifest.id);
            self.active_media = Some(pipeline);
        }
        match self.active_media.as_mut() {
            Some(pipe) => Ok(pipe.as_mut()),
            None => Err(EngineError::UnknownModel(model_id.to_owned())),
        }
    }

    pub fn generate_image(
        &mut self,
        model_id: &str,
        req: &ImageRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<ImageOutput> {
        let manifest = self.registry.get(model_id)?.clone();
        req.validate(&manifest)?;
        let pipeline = self.ensure_media_active(model_id)?;
        pipeline.generate_image(req, on_progress, cancel)
    }

    pub fn generate_video(
        &mut self,
        model_id: &str,
        req: &VideoRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<VideoOutput> {
        let manifest = self.registry.get(model_id)?.clone();
        req.validate(&manifest)?;
        let pipeline = self.ensure_media_active(model_id)?;
        pipeline.generate_video(req, on_progress, cancel)
    }

    pub fn generate_mesh(
        &mut self,
        model_id: &str,
        req: &MeshRequest,
        on_progress: Option<&ProgressCallback>,
        cancel: Option<&AtomicBool>,
    ) -> Result<MeshOutput> {
        let manifest = self.registry.get(model_id)?.clone();
        req.validate(&manifest)?;
        let pipeline = self.ensure_media_active(model_id)?;
        pipeline.generate_mesh(req, on_progress, cancel)
    }
}
