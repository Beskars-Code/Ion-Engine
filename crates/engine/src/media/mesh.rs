//! Request and output types for text or image to 3D mesh generation.

use ion_model::{Blip3dStage, ModelCapability, ModelManifest};
use serde::{Deserialize, Serialize};

use super::{ImageBuffer, MAX_PROMPT_BYTES, factory, validate_input_image_extents};
use crate::error::{EngineError, Result};

pub const DEFAULT_MESH_TEXTURE_SIZE: u32 = 2048;
pub const DEFAULT_MESH_FACES: u32 = 200_000;
/// Maximum number of views in a reconstruction request.
pub const MAX_MESH_VIEWS: usize = 4;
/// Texture atlas edge lengths a mesh request may ask for.
pub const MESH_TEXTURE_SIZES: [u32; 3] = [1024, 2048, 4096];
/// Accepted range for the target triangle count of the exported mesh.
pub const MESH_TARGET_FACES: std::ops::RangeInclusive<u32> = 10_000..=1_000_000;
/// Accepted range for a flow stage's step count.
pub const MESH_SAMPLER_STEPS: std::ops::RangeInclusive<u32> = 4..=64;
/// Accepted range for a flow stage's guidance scale; 1 turns guidance off.
pub const MESH_SAMPLER_GUIDANCE: std::ops::RangeInclusive<f64> = 1.0..=15.0;

/// Overrides of one flow stage's sampler. `None` keeps the model's default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StageSampling {
    pub steps: Option<u32>,
    pub guidance: Option<f64>,
}

/// Sampler overrides for the three flow stages of a mesh request, also its wire shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeshSampling {
    pub structure: StageSampling,
    pub shape: StageSampling,
    pub texture: StageSampling,
}

impl MeshSampling {
    pub fn stage(&self, stage: Blip3dStage) -> StageSampling {
        match stage {
            Blip3dStage::Structure => self.structure,
            Blip3dStage::Shape => self.shape,
            Blip3dStage::Texture => self.texture,
        }
    }

    pub fn stage_mut(&mut self, stage: Blip3dStage) -> &mut StageSampling {
        match stage {
            Blip3dStage::Structure => &mut self.structure,
            Blip3dStage::Shape => &mut self.shape,
            Blip3dStage::Texture => &mut self.texture,
        }
    }

    fn validate(&self) -> Result<()> {
        let stages = [
            ("structure", self.structure),
            ("shape", self.shape),
            ("texture", self.texture),
        ];
        for (name, stage) in stages {
            if let Some(steps) = stage.steps
                && !MESH_SAMPLER_STEPS.contains(&steps)
            {
                return Err(EngineError::InvalidMediaRequest(format!(
                    "sampler.{name}.steps {steps} must be within {MESH_SAMPLER_STEPS:?}"
                )));
            }
            if let Some(guidance) = stage.guidance
                && !MESH_SAMPLER_GUIDANCE.contains(&guidance)
            {
                return Err(EngineError::InvalidMediaRequest(format!(
                    "sampler.{name}.guidance {guidance} must be within {MESH_SAMPLER_GUIDANCE:?}"
                )));
            }
        }
        Ok(())
    }
}

/// Validated 3D asset generation request: a text prompt, or one or more views of an object.
#[derive(Clone, Debug)]
pub struct MeshRequest {
    pub prompt: String,
    /// Views of the object to reconstruct (empty for text to 3D).
    pub input_images: Vec<ImageBuffer>,
    pub seed: u64,
    /// Edge length in pixels of the baked material textures.
    pub texture_size: u32,
    /// Triangle budget of the exported mesh.
    pub target_faces: u32,
    pub sampler: MeshSampling,
}

impl MeshRequest {
    pub fn validate(&self, manifest: &ModelManifest) -> Result<()> {
        if self.prompt.len() > MAX_PROMPT_BYTES {
            return Err(EngineError::InvalidMediaRequest(format!(
                "prompt exceeds {MAX_PROMPT_BYTES} bytes"
            )));
        }
        if self.prompt.trim().is_empty() && self.input_images.is_empty() {
            return Err(EngineError::InvalidMediaRequest(
                "a mesh request needs a prompt or at least one input image".into(),
            ));
        }
        if self.input_images.len() > MAX_MESH_VIEWS {
            return Err(EngineError::InvalidMediaRequest(format!(
                "at most {MAX_MESH_VIEWS} input views are supported"
            )));
        }
        if !MESH_TEXTURE_SIZES.contains(&self.texture_size) {
            return Err(EngineError::InvalidMediaRequest(format!(
                "texture_size {} must be one of {MESH_TEXTURE_SIZES:?}",
                self.texture_size
            )));
        }
        if !MESH_TARGET_FACES.contains(&self.target_faces) {
            return Err(EngineError::InvalidMediaRequest(format!(
                "target_faces {} must be within {MESH_TARGET_FACES:?}",
                self.target_faces
            )));
        }
        self.sampler.validate()?;
        let capability = self.required_capability();
        if !manifest.has_capability(capability.0) {
            return Err(EngineError::UnsupportedCapability {
                model: manifest.id.clone(),
                capability: capability.1.into(),
            });
        }
        validate_input_image_extents(&self.input_images)?;
        factory::validate_family_mesh_request(manifest, self)
    }

    fn required_capability(&self) -> (ModelCapability, &'static str) {
        if self.input_images.is_empty() {
            (ModelCapability::TextTo3d, "text_to_3d")
        } else {
            (ModelCapability::ImageTo3d, "image_to_3d")
        }
    }
}

/// A finished 3D asset as a binary glTF file.
#[derive(Clone, Debug)]
pub struct MeshOutput {
    pub glb: Vec<u8>,
    pub vertex_count: u32,
    pub face_count: u32,
    pub seed: u64,
    pub elapsed_ms: u64,
}
