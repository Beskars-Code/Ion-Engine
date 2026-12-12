//! `DINOv3` vision transformer configuration (`config.json` of the checkpoint).

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};

#[derive(Clone, Debug, Deserialize)]
pub struct DinoV3Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub num_register_tokens: usize,
    pub rope_theta: f64,
    pub layer_norm_eps: f32,
    hidden_act: String,
    #[serde(default)]
    use_gated_mlp: bool,
}

impl DinoV3Config {
    /// Refuses the variants the encoder does not run (gated MLP, other activations).
    pub fn from_json(value: &Value) -> Result<Self> {
        let cfg: Self = serde_json::from_value(value.clone())
            .map_err(|e| ModelError::InvalidConfig(format!("DinoV3Config: {e}")))?;
        if cfg.use_gated_mlp || cfg.hidden_act != "gelu" {
            return Err(ModelError::InvalidConfig(format!(
                "DinoV3Config: only the plain GELU MLP is supported (hidden_act {}, use_gated_mlp {})",
                cfg.hidden_act, cfg.use_gated_mlp
            )));
        }
        if cfg.num_attention_heads == 0 || cfg.hidden_size % (4 * cfg.num_attention_heads) != 0 {
            return Err(ModelError::InvalidConfig(format!(
                "DinoV3Config: hidden_size {} does not split into {} heads of 4n channels",
                cfg.hidden_size, cfg.num_attention_heads
            )));
        }
        Ok(cfg)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Class token plus register tokens, the rows in front of the patch rows.
    pub fn prefix_tokens(&self) -> usize {
        1 + self.num_register_tokens
    }
}
