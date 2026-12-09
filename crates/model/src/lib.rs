//! Model definitions and native HuggingFace loading.
//!
//! [`Model::open`] takes what a user types after `ion serve` (a local
//! directory or a HuggingFace id already in the local hub cache), parses
//! `config.json` into an [`Architecture`], and memory-maps every safetensors
//! shard without copying.

pub mod arch;
mod error;
mod hf;
pub mod state;
pub mod tokenizer;

pub use arch::{Architecture, FfnSpec, LayerSpec, MixerSpec, ModelConfig, WeightClass};
pub use error::{ModelError, Result};
pub use hf::{Dtype, ModelDir, SafetensorsFile, TensorInfo, WeightIndex, WeightInventory};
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
