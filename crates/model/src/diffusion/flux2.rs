//! Configuration structs for `FLUX.2` / `FLUX.2-klein` (`Flux2Transformer2DModel`
//! and `AutoencoderKLFlux2`).

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};

/// Schema matching `transformer/config.json` for `Flux2Transformer2DModel`.
#[derive(Clone, Debug, Deserialize)]
pub struct Flux2TransformerConfig {
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default)]
    pub out_channels: Option<usize>,
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_num_single_layers")]
    pub num_single_layers: usize,
    #[serde(default = "default_head_dim")]
    pub attention_head_dim: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_joint_attention_dim")]
    pub joint_attention_dim: usize,
    #[serde(default = "default_timestep_channels")]
    pub timestep_guidance_channels: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f32,
    #[serde(default = "default_axes_dims_rope")]
    pub axes_dims_rope: [usize; 4],
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_eps")]
    pub eps: f32,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default)]
    pub guidance_embeds: bool,
}

fn default_in_channels() -> usize {
    128
}
fn default_num_layers() -> usize {
    8
}
fn default_num_single_layers() -> usize {
    24
}
fn default_head_dim() -> usize {
    128
}
fn default_num_heads() -> usize {
    32
}
fn default_joint_attention_dim() -> usize {
    12288
}
fn default_timestep_channels() -> usize {
    256
}
fn default_mlp_ratio() -> f32 {
    3.0
}
fn default_axes_dims_rope() -> [usize; 4] {
    [32, 32, 32, 32]
}
fn default_rope_theta() -> f64 {
    2000.0
}
fn default_eps() -> f32 {
    1e-6
}
fn default_patch_size() -> usize {
    1
}

impl Flux2TransformerConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("Flux2TransformerConfig: {e}")))
    }

    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn effective_out_channels(&self) -> usize {
        self.out_channels.unwrap_or(self.in_channels)
    }

    pub fn mlp_hidden_dim(&self) -> usize {
        ((self.inner_dim() as f32) * self.mlp_ratio).round() as usize
    }
}

/// Schema matching `vae/config.json` for `AutoencoderKLFlux2`.
#[derive(Clone, Debug, Deserialize)]
pub struct Flux2VaeConfig {
    #[serde(default = "default_rgb")]
    pub in_channels: usize,
    #[serde(default = "default_rgb")]
    pub out_channels: usize,
    #[serde(default = "default_latent_channels")]
    pub latent_channels: usize,
    #[serde(default = "default_block_out_channels")]
    pub block_out_channels: Vec<usize>,
    #[serde(default = "default_layers_per_block")]
    pub layers_per_block: usize,
    #[serde(default = "default_norm_groups")]
    pub norm_num_groups: usize,
    #[serde(default = "default_vae_patch_size")]
    pub patch_size: [usize; 2],
    #[serde(default = "default_bn_eps")]
    pub batch_norm_eps: f32,
    #[serde(default = "default_true")]
    pub use_quant_conv: bool,
    #[serde(default = "default_true")]
    pub use_post_quant_conv: bool,
    #[serde(default = "default_true")]
    pub mid_block_add_attention: bool,
}

fn default_rgb() -> usize {
    3
}
fn default_latent_channels() -> usize {
    32
}
fn default_block_out_channels() -> Vec<usize> {
    vec![128, 256, 512, 512]
}
fn default_layers_per_block() -> usize {
    2
}
fn default_norm_groups() -> usize {
    32
}
fn default_vae_patch_size() -> [usize; 2] {
    [2, 2]
}
fn default_bn_eps() -> f32 {
    1e-4
}
fn default_true() -> bool {
    true
}

impl Flux2VaeConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("Flux2VaeConfig: {e}")))
    }

    /// Packed channel count fed into `Flux2Transformer2DModel` (`latent_channels * ph * pw`, 128).
    pub fn patch_channels(&self) -> usize {
        self.latent_channels * self.patch_size[0] * self.patch_size[1]
    }

    /// Spatial compression from pixels to VAE latents before 2x2 patchification (`8`).
    pub fn vae_scale_factor(&self) -> usize {
        1usize << self.block_out_channels.len().saturating_sub(1)
    }

    /// Total spatial compression from pixels to packed DiT latent grid (`16`).
    pub fn total_scale_factor(&self) -> usize {
        self.vae_scale_factor() * self.patch_size[0]
    }
}
