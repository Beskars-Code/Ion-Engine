//! Qwen3-VL multimodal encoder configuration shared by `Qwen-Image-2.1` (8B,
//! 36 layers) and `MiniMax-H3` (32B, 50 truncated layers).

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};

#[derive(Clone, Debug, Deserialize)]
pub struct Qwen3VlRopeScaling {
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
}

fn default_mrope_section() -> [usize; 3] {
    [24, 20, 20]
}

#[derive(Clone, Debug, Deserialize)]
pub struct Qwen3VlTextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_scaling: Option<Qwen3VlRopeScaling>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Qwen3VlVisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default)]
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Qwen3VlConfig {
    pub text_config: Qwen3VlTextConfig,
    pub vision_config: Qwen3VlVisionConfig,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: u32,
    #[serde(default = "default_vision_start_id")]
    pub vision_start_token_id: u32,
    #[serde(default = "default_vision_end_id")]
    pub vision_end_token_id: u32,
}

fn default_rms_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f64 {
    5_000_000.0
}
fn default_in_channels() -> usize {
    3
}
fn default_image_token_id() -> u32 {
    151_655
}
fn default_video_token_id() -> u32 {
    151_656
}
fn default_vision_start_id() -> u32 {
    151_652
}
fn default_vision_end_id() -> u32 {
    151_653
}

impl Qwen3VlTextConfig {
    /// Parses a standalone flat `Qwen3ForCausalLM` `config.json` (used by FLUX.2-klein).
    pub fn from_json(value: &Value) -> Result<Self> {
        serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("Qwen3VlTextConfig: {e}")))
    }
}

impl Qwen3VlConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("Qwen3VlConfig: {e}")))
    }

    pub fn effective_text_layers(&self, override_layers: Option<usize>) -> usize {
        override_layers
            .unwrap_or(self.text_config.num_hidden_layers)
            .min(self.text_config.num_hidden_layers)
    }
}
