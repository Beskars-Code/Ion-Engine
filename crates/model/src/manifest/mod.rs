//! Unified model manifest covering text, image, video, and 3D mesh checkpoints.
//!
//! Reads Ion's `ion_pipeline.json` (multi-component media models), Diffusers
//! `model_index.json`, or standard HuggingFace `config.json` (text LLMs) into
//! one strongly typed [`ModelManifest`].

mod discovery;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{ModelError, Result};
use crate::hf::ModelDir;

pub use discovery::discover_models;

/// High-level execution family for a registered checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Text,
    Image,
    Video,
    Mesh,
}

/// Concrete actions a served model supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCapability {
    TextChat,
    TextCompletion,
    TextToImage,
    ImageEdit,
    TextToVideo,
    ImageToVideo,
    FirstLastFrame,
    Audio,
    #[serde(rename = "text_to_3d")]
    TextTo3d,
    #[serde(rename = "image_to_3d")]
    ImageTo3d,
}

/// Default generation knobs advertised by `/v1/models` and `/v1/status`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MediaDefaults {
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub frames: Option<u32>,
    #[serde(default)]
    pub fps: Option<u32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    #[serde(default)]
    pub audio: Option<bool>,
    #[serde(default)]
    pub lora: Option<String>,
}

/// One neural component inside a multi-stage checkpoint (transformer, encoder, VAE, etc.).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ComponentSpec {
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub config: Option<String>,
    #[serde(default)]
    pub source_config: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub weights: Vec<String>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub num_layers_override: Option<usize>,
    #[serde(default)]
    pub video_shift: Option<f32>,
    #[serde(default)]
    pub audio_shift: Option<f32>,
}

/// Named LoRA adapter bundled with a checkpoint (for example 4-step Turbo LoRAs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoraSpec {
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub default_steps: Option<u32>,
    #[serde(default)]
    pub default_guidance: Option<f32>,
}

/// Resolved checkpoint metadata used by `ModelRegistry`, `ion serve`, and clients.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelManifest {
    pub id: String,
    pub root: PathBuf,
    pub kind: ModelKind,
    pub family: String,
    pub capabilities: Vec<ModelCapability>,
    #[serde(default)]
    pub defaults: MediaDefaults,
    #[serde(default)]
    pub components: BTreeMap<String, ComponentSpec>,
    #[serde(default)]
    pub loras: Vec<LoraSpec>,
}

#[derive(Deserialize)]
struct RawIonPipeline {
    #[serde(default)]
    id: Option<String>,
    kind: ModelKind,
    family: String,
    #[serde(default)]
    capabilities: Vec<ModelCapability>,
    #[serde(default)]
    defaults: MediaDefaults,
    #[serde(default)]
    components: BTreeMap<String, ComponentSpec>,
    #[serde(default)]
    loras: Vec<LoraSpec>,
}

impl ModelManifest {
    /// Opens a checkpoint specification (directory path or local HF cache id)
    /// and determines whether it is a text, image, video, or mesh model.
    pub fn open(spec: &str) -> Result<Self> {
        let dir = ModelDir::resolve(spec)?;
        Self::from_dir(dir.root())
    }

    /// Parses a checkpoint directory from `ion_pipeline.json`, `model_index.json`,
    /// or `config.json`.
    pub fn from_dir(root: &Path) -> Result<Self> {
        let ion_path = root.join("ion_pipeline.json");
        if ion_path.is_file() {
            return parse_ion_pipeline(root, &ion_path);
        }
        let diffusers_path = root.join("model_index.json");
        if diffusers_path.is_file() {
            return parse_diffusers_index(root, &diffusers_path);
        }
        let config_path = root.join("config.json");
        if config_path.is_file() {
            return parse_text_config(root, &config_path);
        }
        Err(ModelError::InvalidConfig(format!(
            "{} contains none of ion_pipeline.json, model_index.json, or config.json",
            root.display()
        )))
    }

    pub fn has_capability(&self, cap: ModelCapability) -> bool {
        self.capabilities.contains(&cap)
    }

    /// Resolves a relative path declared inside this manifest against `self.root`.
    pub fn resolve_path(&self, rel: &str) -> PathBuf {
        let p = Path::new(rel);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        }
    }

    pub fn component(&self, name: &str) -> Result<&ComponentSpec> {
        self.components.get(name).ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "model `{}` manifest missing component `{name}`",
                self.id
            ))
        })
    }

    pub fn read_component_json(&self, name: &str) -> Result<serde_json::Value> {
        let comp = self.component(name)?;
        let rel = comp.config.as_deref().ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "model `{}` component `{name}` has no config path",
                self.id
            ))
        })?;
        read_json(&self.resolve_path(rel))
    }

    pub fn component_weight_paths(&self, name: &str) -> Result<Vec<PathBuf>> {
        let comp = self.component(name)?;
        if comp.weights.is_empty() {
            return Err(ModelError::NoWeights(self.root.clone()));
        }
        Ok(comp.weights.iter().map(|w| self.resolve_path(w)).collect())
    }
}

fn parse_ion_pipeline(root: &Path, path: &Path) -> Result<ModelManifest> {
    let text = fs::read_to_string(path).map_err(|source| ModelError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let raw: RawIonPipeline = serde_json::from_str(&text).map_err(|source| ModelError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    let manifest = ModelManifest {
        id: raw.id.unwrap_or_else(|| default_model_id(root)),
        root: root.to_path_buf(),
        kind: raw.kind,
        family: raw.family,
        capabilities: raw.capabilities,
        defaults: raw.defaults,
        components: raw.components,
        loras: raw.loras,
    };
    validate_media_manifest(&manifest)?;
    Ok(manifest)
}

fn validate_media_manifest(manifest: &ModelManifest) -> Result<()> {
    if manifest.components.is_empty() {
        return Err(ModelError::InvalidConfig(format!(
            "model `{}` declares zero components",
            manifest.id
        )));
    }
    for (name, comp) in &manifest.components {
        let has_artifact = comp.config.is_some()
            || comp.path.is_some()
            || !comp.weights.is_empty()
            || comp.video_shift.is_some()
            || comp.audio_shift.is_some();
        if !has_artifact {
            return Err(ModelError::InvalidConfig(format!(
                "model `{}` component `{name}` has no config, path, weights, or parameters",
                manifest.id
            )));
        }
        if let Some(cfg) = &comp.config {
            let p = manifest.resolve_path(cfg);
            if !p.is_file() {
                return Err(ModelError::InvalidConfig(format!(
                    "model `{}` component `{name}` config not found: {}",
                    manifest.id,
                    p.display()
                )));
            }
        }
        if let Some(rel) = &comp.path {
            let p = manifest.resolve_path(rel);
            if !p.is_file() {
                return Err(ModelError::InvalidConfig(format!(
                    "model `{}` component `{name}` path not found: {}",
                    manifest.id,
                    p.display()
                )));
            }
        }
        for w in &comp.weights {
            let p = manifest.resolve_path(w);
            if !p.is_file() {
                return Err(ModelError::InvalidConfig(format!(
                    "model `{}` component `{name}` weight not found: {}",
                    manifest.id,
                    p.display()
                )));
            }
        }
    }
    for lora in &manifest.loras {
        let p = manifest.resolve_path(&lora.path);
        if !p.is_file() {
            return Err(ModelError::InvalidConfig(format!(
                "model `{}` LoRA `{}` not found: {}",
                manifest.id,
                lora.name,
                p.display()
            )));
        }
    }
    Ok(())
}

fn parse_diffusers_index(root: &Path, path: &Path) -> Result<ModelManifest> {
    let value = read_json(path)?;
    let obj = value.as_object().ok_or_else(|| {
        ModelError::InvalidConfig(format!(
            "diffusers model_index.json {} is not a JSON object",
            path.display()
        ))
    })?;
    let class_name = obj
        .get("_class_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "diffusers model_index.json {} missing `_class_name`",
                path.display()
            ))
        })?;

    // Discover every component subdirectory listed in `model_index.json` generically;
    // family-specific kind, capabilities, and required component validation live on
    // the registered `MediaFamily` collaborator in `ion-engine`.
    let mut components: BTreeMap<String, ComponentSpec> = BTreeMap::new();
    for (comp_name, _) in obj {
        if comp_name.starts_with('_') {
            continue;
        }
        let dir = root.join(comp_name);
        if !dir.is_dir() {
            continue;
        }
        let tok_file = dir.join("tokenizer.json");
        if tok_file.is_file() {
            let entry = components.entry("tokenizer".to_owned()).or_default();
            if entry.path.is_none() {
                entry.path = Some(format!("{comp_name}/tokenizer.json"));
            }
        }
        let cfg = dir.join("config.json");
        let mut weights = Vec::new();
        if let Ok(rd) = fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                    && let Some(fname) = p.file_name().and_then(|s| s.to_str())
                {
                    weights.push(format!("{comp_name}/{fname}"));
                }
            }
        }
        weights.sort();
        if cfg.is_file() || !weights.is_empty() {
            let entry = components.entry(comp_name.clone()).or_default();
            if cfg.is_file() {
                entry.config = Some(format!("{comp_name}/config.json"));
            }
            if !weights.is_empty() {
                entry.weights = weights;
            }
        }
    }

    let manifest = ModelManifest {
        id: default_model_id(root),
        root: root.to_path_buf(),
        kind: ModelKind::Image,
        family: class_name.to_owned(),
        capabilities: Vec::new(),
        defaults: MediaDefaults::default(),
        components,
        loras: Vec::new(),
    };
    validate_media_manifest(&manifest)?;
    Ok(manifest)
}

fn parse_text_config(root: &Path, path: &Path) -> Result<ModelManifest> {
    let value = read_json(path)?;
    let arch_name = value
        .get("architectures")
        .and_then(|a| a.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    // Validate through the existing text architecture registry so draft models
    // or unknown configs fail cleanly.
    let _ = crate::arch::from_config(&value)?;
    Ok(ModelManifest {
        id: default_model_id(root),
        root: root.to_path_buf(),
        kind: ModelKind::Text,
        family: arch_name.to_owned(),
        capabilities: vec![ModelCapability::TextChat, ModelCapability::TextCompletion],
        defaults: MediaDefaults::default(),
        components: BTreeMap::new(),
        loras: Vec::new(),
    })
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let text = fs::read_to_string(path).map_err(|source| ModelError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&text).map_err(|source| ModelError::Json {
        path: path.to_path_buf(),
        source,
    })
}

fn default_model_id(root: &Path) -> String {
    let leaf = root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let parent = root
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str());
    match parent {
        Some(p) if !p.is_empty() && !p.eq_ignore_ascii_case("models") => format!("{p}/{leaf}"),
        _ => leaf.to_owned(),
    }
}
