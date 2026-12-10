//! `Qwen-Image-2.1` DiT and RGBA VAE architecture configurations.

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};

/// `QwenImage21Transformer2DModel` (7B single-stream DiT, 32 blocks).
#[derive(Clone, Debug, Deserialize)]
pub struct QwenImage21Config {
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub context_in_dim: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: usize,
    #[serde(default = "default_eps")]
    pub eps: f32,
    #[serde(default = "default_causal_condition")]
    pub causal_condition: bool,
    #[serde(default = "default_axes_dims_rope")]
    pub axes_dims_rope: [usize; 3],
}

fn default_patch_size() -> usize {
    1
}
fn default_mlp_ratio() -> usize {
    3
}
fn default_eps() -> f32 {
    1e-6
}
fn default_causal_condition() -> bool {
    true
}
fn default_axes_dims_rope() -> [usize; 3] {
    [16, 56, 56]
}

impl QwenImage21Config {
    pub fn from_json(value: &Value) -> Result<Self> {
        serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("QwenImage21Config: {e}")))
    }

    pub fn hidden_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn mlp_hidden_dim(&self) -> usize {
        self.hidden_dim() * self.mlp_ratio
    }
}

/// `AutoencoderKLQwenImage21` (native 4-channel RGBA, 64 latent channels, 16x spatial).
#[derive(Clone, Debug, Deserialize)]
pub struct QwenImage21VaeConfig {
    pub base_dim: usize,
    pub decoder_base_dim: usize,
    pub dim_mult: Vec<usize>,
    pub in_channels: usize,
    pub out_channels: usize,
    pub z_dim: usize,
    pub num_res_blocks: usize,
    pub scale_factor_spatial: usize,
    pub scale_factor_temporal: usize,
    #[serde(default)]
    pub is_residual: bool,
    #[serde(default)]
    pub temperal_downsample: Vec<bool>,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl QwenImage21VaeConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        let cfg: Self = serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("QwenImage21VaeConfig: {e}")))?;
        if cfg.latents_mean.len() != cfg.z_dim || cfg.latents_std.len() != cfg.z_dim {
            return Err(ModelError::InvalidConfig(format!(
                "QwenImage21VaeConfig latents_mean/std length must equal z_dim ({})",
                cfg.z_dim
            )));
        }
        Ok(cfg)
    }
}
