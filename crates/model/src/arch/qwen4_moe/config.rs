//! `config.json` for Qwen4 MoE.
//!
//! Core keys follow the Qwen3-Next / Qwen3.5 naming. Keys for the sparse
//! indexer, PLE table and MTP head are provisional: their defaults are the
//! published Qwen4-35B-A3B values, so a checkpoint that names them
//! differently still loads with the right shapes. Verify against the real
//! `config.json` in M1.

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};

#[derive(Clone, Debug, Deserialize)]
pub struct Qwen4MoeConfig {
    /// Use two block-scaled FP4 components for eight-row, wide NVFP4 projections.
    #[serde(default)]
    pub ion_dense_fp4_residual_m8: bool,
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub vocab_size: u32,
    pub max_position_embeddings: u64,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "d::full_attention_interval")]
    pub full_attention_interval: u32,

    // Gated DeltaNet
    pub linear_num_key_heads: u32,
    pub linear_num_value_heads: u32,
    pub linear_key_head_dim: u32,
    #[serde(default = "d::conv_kernel")]
    pub linear_conv_kernel_dim: u32,
    /// Optional GDN output gate activation (`"sigmoid"` in official Qwen4-35B-A3B, default `"silu"`).
    #[serde(default)]
    pub output_gate_type: Option<String>,

    // Qwen Sparse Attention
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    #[serde(default = "d::partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(alias = "indexer_n_heads", default = "d::index_n_heads")]
    pub index_n_heads: u32,
    #[serde(alias = "indexer_head_dim", default = "d::index_head_dim")]
    pub index_head_dim: u32,
    #[serde(alias = "indexer_compress_ratio", default = "d::index_block_size")]
    pub index_block_size: u32,
    #[serde(default = "d::index_topk_blocks")]
    pub index_topk_blocks: u32,

    // MoE
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    #[serde(default)]
    pub shared_expert_intermediate_size: u32,

    // PLE / Engram table
    #[serde(default = "d::ple_layer")]
    pub ple_layer: u32,
    #[serde(default = "d::ple_num_entries")]
    pub ple_num_entries: u64,
    #[serde(alias = "ple_embed_dim", default = "d::ple_dim")]
    pub ple_dim: u32,
    #[serde(alias = "heads_per_ngram", default = "d::ple_rows_per_token")]
    pub ple_rows_per_token: u32,
    #[serde(default = "d::ngram_size")]
    pub ngram_size: u32,
    #[serde(default = "d::ple_conv_kernel_size")]
    pub ple_conv_kernel_size: u32,

    // Core numerics and HyperConnections
    #[serde(default = "d::rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "d::rope_theta")]
    pub rope_theta: f64,
    #[serde(alias = "hc_count", default = "d::hyper_branches")]
    pub hyper_branches: u32,
    #[serde(alias = "hc_lowrank", default = "d::hyper_rank")]
    pub hyper_rank: u32,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,

    // Multi-token prediction
    #[serde(default = "d::mtp_num_hidden_layers")]
    pub mtp_num_hidden_layers: u32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenId {
    pub fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![id],
            Self::Multiple(ids) => ids,
        }
    }
}

impl Qwen4MoeConfig {
    /// Parses the text model config, which `ForConditionalGeneration`
    /// checkpoints nest under `text_config`, and validates invariants that
    /// kernels depend on.
    pub fn parse(raw: &Value) -> Result<Self> {
        let mut text = raw.get("text_config").unwrap_or(raw).clone();
        normalize_qwen4_config(&mut text);
        let parsed: Self = serde_json::from_value(text)
            .map_err(|error| ModelError::InvalidConfig(format!("Qwen4 MoE config: {error}")))?;
        parsed.validate()?;
        Ok(parsed)
    }

    fn validate(&self) -> Result<()> {
        let check = |cond: bool, msg: &str| -> Result<()> {
            if cond {
                Ok(())
            } else {
                Err(ModelError::InvalidConfig(msg.to_owned()))
            }
        };
        check(self.hidden_size > 0, "hidden_size must be > 0")?;
        check(self.num_hidden_layers > 0, "num_hidden_layers must be > 0")?;
        check(self.vocab_size > 0, "vocab_size must be > 0")?;
        check(
            self.max_position_embeddings > 0,
            "max_position_embeddings must be > 0",
        )?;
        check(self.hyper_branches > 0, "hyper_branches must be > 0")?;
        check(self.hyper_rank > 0, "hyper_rank must be > 0")?;
        check(
            self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0,
            "rms_norm_eps must be finite and > 0",
        )?;
        check(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "rope_theta must be finite and > 0",
        )?;
        self.validate_mixers()?;
        self.validate_ffn_and_ple()?;
        Ok(())
    }

    fn validate_mixers(&self) -> Result<()> {
        let check = |cond: bool, msg: &str| -> Result<()> {
            if cond {
                Ok(())
            } else {
                Err(ModelError::InvalidConfig(msg.to_owned()))
            }
        };
        check(
            self.linear_num_key_heads > 0
                && self.linear_num_value_heads > 0
                && self.linear_num_value_heads % self.linear_num_key_heads == 0,
            "linear_num_value_heads must be a positive multiple of linear_num_key_heads",
        )?;
        check(
            self.linear_key_head_dim > 0 && self.linear_key_head_dim <= 256,
            "linear_key_head_dim must be in 1..=256",
        )?;
        check(
            self.linear_conv_kernel_dim >= 1,
            "linear_conv_kernel_dim must be >= 1",
        )?;
        if let Some(gate) = self.output_gate_type.as_deref() {
            check(
                gate == "sigmoid" || gate == "silu",
                "output_gate_type must be `sigmoid` or `silu`",
            )?;
        }
        check(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self.num_attention_heads % self.num_key_value_heads == 0,
            "num_attention_heads must be a positive multiple of num_key_value_heads",
        )?;
        check(
            self.head_dim > 0 && self.head_dim <= 256,
            "head_dim must be in 1..=256",
        )?;
        let rope_dim = (self.head_dim as f64 * self.partial_rotary_factor) as u32;
        check(
            self.partial_rotary_factor.is_finite()
                && (0.0..=1.0).contains(&self.partial_rotary_factor)
                && rope_dim <= self.head_dim
                && rope_dim % 2 == 0,
            "partial_rotary_factor must produce an even rope_dim <= head_dim",
        )?;
        check(
            self.index_n_heads > 0
                && self.index_head_dim > 0
                && self.index_head_dim <= 2048
                && self.index_block_size > 0
                && self.index_topk_blocks > 0,
            "QSA indexer heads, block_size, and topk_blocks must be > 0, and index_head_dim must be in 1..=2048",
        )?;
        Ok(())
    }

    fn validate_ffn_and_ple(&self) -> Result<()> {
        let check = |cond: bool, msg: &str| -> Result<()> {
            if cond {
                Ok(())
            } else {
                Err(ModelError::InvalidConfig(msg.to_owned()))
            }
        };
        check(
            self.num_experts > 0
                && self.num_experts_per_tok > 0
                && self.num_experts_per_tok <= self.num_experts,
            "num_experts_per_tok must be in 1..=num_experts",
        )?;
        check(
            self.moe_intermediate_size > 0,
            "moe_intermediate_size must be > 0",
        )?;
        if self.ple_num_entries > 0 {
            check(
                self.ple_dim > 0 && self.ple_rows_per_token > 0,
                "ple_dim and ple_rows_per_token must be > 0 when PLE is enabled",
            )?;
            check(
                self.ple_layer < self.num_hidden_layers,
                "ple_layer must be < num_hidden_layers",
            )?;
        }
        Ok(())
    }

    /// Returns `true` when Gated DeltaNet applies `sigmoid(z)` instead of `silu(z)` to its output gate.
    pub fn gdn_sigmoid_gate(&self) -> bool {
        self.output_gate_type.as_deref() == Some("sigmoid")
    }

    /// QSA layers sit at every `full_attention_interval`-th position (the
    /// 3:1 pattern) unless `layer_types` lists them explicitly.
    pub fn is_attention_layer(&self, index: u32) -> bool {
        match self.layer_types.get(index as usize) {
            Some(kind) => kind != "linear_attention",
            None => (index + 1) % self.full_attention_interval.max(1) == 0,
        }
    }
}

/// Translates official HuggingFace Qwen4 nested/derived config keys into the
/// flat fields of [`Qwen4MoeConfig`].
fn normalize_qwen4_config(text: &mut Value) {
    let Some(map) = text.as_object_mut() else {
        return;
    };
    if !map.contains_key("index_topk_blocks")
        && let Some(budget) = map.get("indexer_budget").and_then(Value::as_u64)
    {
        let block = map
            .get("index_block_size")
            .or_else(|| map.get("indexer_compress_ratio"))
            .and_then(Value::as_u64)
            .filter(|&v| v > 0)
            .unwrap_or(u64::from(d::index_block_size()));
        map.insert(
            "index_topk_blocks".to_owned(),
            Value::from(budget.div_ceil(block).max(1)),
        );
    }
    if !map.contains_key("rope_theta")
        && let Some(theta) = map
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::as_f64)
    {
        map.insert("rope_theta".to_owned(), Value::from(theta));
    }
    if let Some(moe) = map.get("moe_config").and_then(Value::as_object).cloned() {
        for (src, dst) in [
            ("num_experts", "num_experts"),
            ("num_experts_per_tok", "num_experts_per_tok"),
            ("intermediate_size", "moe_intermediate_size"),
        ] {
            if !map.contains_key(dst)
                && let Some(val) = moe.get(src)
            {
                map.insert(dst.to_owned(), val.clone());
            }
        }
    }
    // Official HF Qwen4 uses 1-indexed `ple_layer_ids: [2]` -> 0-indexed `ple_layer = 1` (F17).
    if !map.contains_key("ple_layer")
        && let Some(arr) = map.get("ple_layer_ids").and_then(Value::as_array)
    {
        if let Some(first_id) = arr.first().and_then(Value::as_u64) {
            map.insert(
                "ple_layer".to_owned(),
                Value::from(first_id.saturating_sub(1)),
            );
        } else {
            map.insert("ple_num_entries".to_owned(), Value::from(0u64));
        }
    }
    if !map.contains_key("ple_rows_per_token")
        && let (Some(ng), Some(hpn)) = (
            map.get("ngram_size").and_then(Value::as_u64),
            map.get("heads_per_ngram").and_then(Value::as_u64),
        )
    {
        map.remove("heads_per_ngram");
        let total_heads = ng.saturating_sub(1).max(1) * hpn.max(1);
        map.insert("ple_rows_per_token".to_owned(), Value::from(total_heads));
    }
    if !map.contains_key("ple_num_entries")
        && let Some(base) = map.get("ngram_vocab_size_base").and_then(Value::as_u64)
    {
        let total_heads = map
            .get("ple_rows_per_token")
            .and_then(Value::as_u64)
            .unwrap_or(u64::from(d::ple_rows_per_token()));
        map.insert(
            "ple_num_entries".to_owned(),
            Value::from(base.saturating_mul(total_heads)),
        );
    }
}

/// Defaults: published Qwen4-35B-A3B values for provisional keys.
mod d {
    pub fn full_attention_interval() -> u32 {
        4
    }
    pub fn conv_kernel() -> u32 {
        4
    }
    pub fn partial_rotary_factor() -> f64 {
        0.25
    }
    pub fn index_n_heads() -> u32 {
        4
    }
    pub fn index_head_dim() -> u32 {
        128
    }
    pub fn index_block_size() -> u32 {
        4
    }
    pub fn index_topk_blocks() -> u32 {
        512
    }
    pub fn ple_layer() -> u32 {
        2
    }
    pub fn ple_num_entries() -> u64 {
        10_000_000
    }
    pub fn ple_dim() -> u32 {
        2048
    }
    pub fn ple_rows_per_token() -> u32 {
        16
    }
    pub fn ngram_size() -> u32 {
        3
    }
    pub fn ple_conv_kernel_size() -> u32 {
        4
    }
    pub fn mtp_num_hidden_layers() -> u32 {
        1
    }
    pub fn rms_norm_eps() -> f32 {
        1e-6
    }
    pub fn rope_theta() -> f64 {
        1_000_000.0
    }
    pub fn hyper_branches() -> u32 {
        4
    }
    pub fn hyper_rank() -> u32 {
        256
    }
}
