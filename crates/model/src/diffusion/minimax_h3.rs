//! `MiniMax-H3` DiT, 3D ViT/CNN Video VAE, and DAC/BigVGAN Audio VAE configs.

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};

/// `MiniMaxH3DiTModel` (50 Omni-Transformer blocks + 2 BF16 token refiner blocks).
#[derive(Clone, Debug, Deserialize)]
pub struct MiniMaxH3DiTConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    #[serde(default = "default_refiner_layers")]
    pub token_refiner_num_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub ffn_hidden_size: usize,
    pub latents_dim: usize,
    pub audio_latents_dim: usize,
    #[serde(default = "default_patch_size_3d")]
    pub patch_size: [usize; 3],
    pub text_dim: usize,
    #[serde(default = "default_timestep_dim")]
    pub timestep_input_dim: usize,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    #[serde(default = "default_norm_eps")]
    pub qk_norm_eps: f32,
    #[serde(default = "default_norm_eps")]
    pub final_norm_eps: f32,
    #[serde(default = "default_rope_inv_freq_len")]
    pub rope_inv_freq_len: usize,
}

fn default_refiner_layers() -> usize {
    2
}
fn default_patch_size_3d() -> [usize; 3] {
    [1, 2, 2]
}
fn default_timestep_dim() -> usize {
    256
}
fn default_norm_eps() -> f32 {
    1e-5
}
fn default_rope_inv_freq_len() -> usize {
    16
}

impl MiniMaxH3DiTConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("MiniMaxH3DiTConfig: {e}")))
    }

    pub fn attn_inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn video_patch_dim(&self) -> usize {
        self.latents_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }
}

/// `MiniMaxH3VideoVAE` (3D Causal CNN encoder + 36-layer ViT3D decoder).
#[derive(Clone, Debug, Deserialize)]
pub struct MiniMaxH3VideoVaeConfig {
    pub latent_channels: usize,
    #[serde(default = "default_clip_len")]
    pub vae_clip_length: usize,
    #[serde(default = "default_token_drop")]
    pub vae_token_drop: usize,
    #[serde(default = "default_tile_size")]
    pub vae_tile_size: usize,
    #[serde(default = "default_tile_overlap")]
    pub vae_tile_overlap_min: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

fn default_clip_len() -> usize {
    17
}
fn default_token_drop() -> usize {
    3
}
fn default_tile_size() -> usize {
    256
}
fn default_tile_overlap() -> usize {
    64
}

impl MiniMaxH3VideoVaeConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        let cfg: Self = serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("MiniMaxH3VideoVaeConfig: {e}")))?;
        if cfg.latents_mean.len() != cfg.latent_channels
            || cfg.latents_std.len() != cfg.latent_channels
        {
            return Err(ModelError::InvalidConfig(format!(
                "MiniMaxH3VideoVaeConfig mean/std length must equal latent_channels ({})",
                cfg.latent_channels
            )));
        }
        Ok(cfg)
    }
}

/// `MiniMaxH3AudioVAE` (32-channel 40 Hz latent -> 32 kHz stereo BigVGAN decoder).
#[derive(Clone, Debug, Deserialize)]
pub struct MiniMaxH3AudioVaeConfig {
    pub output_channel: usize,
    pub sample_rate: u32,
    pub latent_channels: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl MiniMaxH3AudioVaeConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        let cfg: Self = serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("MiniMaxH3AudioVaeConfig: {e}")))?;
        if cfg.latents_mean.len() != cfg.latent_channels
            || cfg.latents_std.len() != cfg.latent_channels
        {
            return Err(ModelError::InvalidConfig(format!(
                "MiniMaxH3AudioVaeConfig mean/std length must equal latent_channels ({})",
                cfg.latent_channels
            )));
        }
        Ok(cfg)
    }
}
