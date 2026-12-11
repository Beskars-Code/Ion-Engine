//! Configuration struct for `Ideogram-4.6-dev` (`Ideogram4_6Transformer`).

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};

/// Schema matching `Ideogram4_6Config` (`transformer/config.json`).
#[derive(Clone, Debug, Deserialize)]
pub struct Ideogram46Config {
    #[serde(default = "default_emb_dim", alias = "hidden_size")]
    pub emb_dim: usize,
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_num_heads", alias = "num_attention_heads")]
    pub num_heads: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_adanln_dim")]
    pub adanln_dim: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_ref_in_channels")]
    pub ref_in_channels: usize,
    #[serde(default = "default_llm_features_dim")]
    pub llm_features_dim: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
}

fn default_emb_dim() -> usize {
    4608
}
fn default_num_layers() -> usize {
    34
}
fn default_num_heads() -> usize {
    18
}
fn default_intermediate_size() -> usize {
    12288
}
fn default_adanln_dim() -> usize {
    512
}
fn default_in_channels() -> usize {
    128
}
fn default_ref_in_channels() -> usize {
    512
}
fn default_llm_features_dim() -> usize {
    4096 * 13
}
fn default_rope_theta() -> f64 {
    5_000_000.0
}
fn default_mrope_section() -> [usize; 3] {
    [24, 20, 20]
}
fn default_norm_eps() -> f32 {
    1e-5
}

impl Default for Ideogram46Config {
    fn default() -> Self {
        Self {
            emb_dim: default_emb_dim(),
            num_layers: default_num_layers(),
            num_heads: default_num_heads(),
            intermediate_size: default_intermediate_size(),
            adanln_dim: default_adanln_dim(),
            in_channels: default_in_channels(),
            ref_in_channels: default_ref_in_channels(),
            llm_features_dim: default_llm_features_dim(),
            rope_theta: default_rope_theta(),
            mrope_section: default_mrope_section(),
            norm_eps: default_norm_eps(),
        }
    }
}

impl Ideogram46Config {
    pub fn from_json(value: &Value) -> Result<Self> {
        serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("Ideogram46Config: {e}")))
    }

    pub fn head_dim(&self) -> usize {
        self.emb_dim / self.num_heads.max(1)
    }
}
