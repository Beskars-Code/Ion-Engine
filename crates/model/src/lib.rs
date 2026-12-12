//! Model definitions and native HuggingFace loading.
//!
//! [`Model::open`] takes what a user types after `ion serve` (a local
//! directory or a HuggingFace id already in the local hub cache), parses
//! `config.json` into an [`Architecture`], and memory-maps every safetensors
//! shard without copying.

pub mod arch;
pub mod diffusion;
mod error;
mod hf;
pub mod manifest;
pub mod state;
pub mod tokenizer;

pub use arch::{Architecture, FfnSpec, LayerSpec, MixerSpec, ModelConfig, WeightClass};
pub use diffusion::{
    BLIP3D_CONNECTOR_PREFIX, BLIP3D_PIPELINE_FILE, Blip3dConnectorConfig, Blip3dFlowConfig,
    Blip3dLatentNormalization, Blip3dSparseDecoderConfig, Blip3dStage,
    Blip3dStructureDecoderConfig, DinoV3Config, Flux2TransformerConfig, Flux2VaeConfig, LoraAdapter, LoraLayer, LoraTargetMapping,
    MiniMaxH3AudioVaeConfig, MiniMaxH3DiTConfig, MiniMaxH3VideoVaeConfig, Qwen3VlConfig,
    Qwen3VlTextConfig, Qwen3VlVisionConfig, QwenImage21Config, QwenImage21VaeConfig,
};
pub use error::{ModelError, Result};
pub use hf::{
    Dtype, ModelDir, QuantScheme, SafetensorsFile, TensorInfo, WeightIndex, WeightInventory,
    parse_comfy_quant, scheme_from_metadata, tensor_quant_scheme,
};
pub use manifest::{
    ComponentSpec, LoraSpec, MediaDefaults, ModelCapability, ModelKind, ModelManifest,
    discover_models,
};
pub use tokenizer::{ChatMessage, Tokenizer};

/// A resolved checkpoint: where it lives, what it is, and its mapped weights.
pub struct Model {
    pub dir: ModelDir,
    pub architecture: Box<dyn Architecture>,
    pub weights: WeightIndex,
}

impl Model {
    pub fn open(spec: &str) -> Result<Self> {
        let dir = ModelDir::resolve(spec)?;
        let architecture = arch::from_config(&dir.read_config()?)?;
        let weights = WeightIndex::open(&dir)?;
        arch::ggml_experts::validate(&weights, architecture.as_ref())?;
        Ok(Self {
            dir,
            architecture,
            weights,
        })
    }

    /// Checkpoint bytes per [`WeightClass`], read from shard headers.
    pub fn inventory(&self) -> WeightInventory {
        WeightInventory::tally(&self.weights, self.architecture.as_ref())
    }

    /// Loads the checkpoint's `tokenizer.json`.
    pub fn load_tokenizer(&self) -> Result<Tokenizer> {
        Tokenizer::from_file(&self.dir.tokenizer_path())
    }
}
