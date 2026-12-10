//! The `Architecture` seam. The engine and server only see [`ModelConfig`] and
//! [`WeightClass`]; supporting Qwen3, Qwen3.5, or Llama is one new module plus
//! one [`REGISTRY`] line, with no caller edited.

pub(crate) mod ggml_experts;
mod qwen4_moe;
pub use ggml_experts::{
    IqFormat, IqProjections, NEURON_SPLIT_MAX_CHUNKS, RoutedLayerFormat, fp8_scale_shape,
    neuron_split_bank_bytes,
};

pub use qwen4_moe::{Qwen4Moe, Qwen4MoeConfig};

use ion_kernels::linear::WeightFormat;
use serde_json::Value;

use crate::error::{ModelError, Result};
use crate::state::{HybridLayerState, HybridStateLayout, PagedKvSpec, PleTable, RecurrentSpec};

/// How a decoder layer mixes information across the sequence.
#[derive(Clone, Debug, PartialEq)]
pub enum MixerSpec {
    /// Linear recurrence with a fixed-size state per head.
    GatedDeltaNet {
        qk_heads: u32,
        v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
        sigmoid_gate: bool,
    },
    /// Attention over a learned subset of KV blocks chosen by a light indexer.
    SparseAttention {
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        rope_dim: u32,
        indexer: SparseIndexerSpec,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct SparseIndexerSpec {
    pub heads: u32,
    pub head_dim: u32,
    pub block_tokens: u32,
    pub max_blocks: u32,
}

/// The per-token feed-forward block.
#[derive(Clone, Debug, PartialEq)]
pub enum FfnSpec {
    Moe {
        routed_experts: u32,
        active_experts: u32,
        expert_intermediate: u32,
        shared_intermediate: u32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    pub mixer: MixerSpec,
    pub ffn: FfnSpec,
}

/// Architecture-neutral description the planner and engine consume.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub architecture: &'static str,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub max_context: u64,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub hyper_branches: u32,
    pub hyper_rank: u32,
    pub eos_token_ids: Vec<u32>,
    pub layers: Vec<LayerSpec>,
    pub ple: Option<PleTable>,
    /// Native multi-token-prediction draft depth; 0 when the model has none.
    pub mtp_depth: u32,
    pub checkpoint_format: WeightFormat,
    pub dense_fp4_residual_m8: bool,
    /// Declared routed layout per target layer, when the checkpoint has a packing manifest.
    pub iq_experts: Option<Vec<RoutedLayerFormat>>,
}

impl ModelConfig {
    pub fn w3_routed_residual_verify(&self) -> Option<bool> {
        let mut w3 = self
            .iq_experts
            .iter()
            .flatten()
            .filter_map(|format| format.packed())
            .filter(|format| format.is_w3());
        let first = w3.next()?;
        Some(first.w3_residual_verify || w3.any(|format| format.w3_residual_verify))
    }

    /// Per-layer cache shape, derived from the mixers.
    pub fn state_layout(&self) -> HybridStateLayout {
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                MixerSpec::GatedDeltaNet {
                    qk_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    ..
                } => HybridLayerState::Recurrent(RecurrentSpec {
                    heads: *v_heads,
                    key_dim: *head_dim,
                    value_dim: *head_dim,
                    conv_channels: (2 * qk_heads + v_heads) * head_dim,
                    conv_kernel: *conv_kernel,
                }),
                MixerSpec::SparseAttention {
                    kv_heads,
                    head_dim,
                    indexer,
                    ..
                } => HybridLayerState::PagedKv(PagedKvSpec {
                    kv_heads: *kv_heads,
                    head_dim: *head_dim,
                    indexer_key_dim: indexer.head_dim,
                }),
            })
            .collect();
        HybridStateLayout { layers }
    }
}

/// Where a checkpoint tensor belongs for placement purposes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WeightClass {
    /// Token embedding table: one row read per token.
    Embedding,
    /// Read every token: mixers, norms, routers, shared experts, residual gates.
    Dense,
    /// Routed MoE experts: only the top-k per layer are read per token.
    RoutedExpert,
    LmHead,
    /// Sparse per-layer embedding table: a few rows per token.
    Ple,
    /// Multi-token-prediction head: read only when speculating.
    Mtp,
    /// Present in the checkpoint but not used for text generation (vision tower).
    Unused,
}

pub trait Architecture: Send + Sync {
    fn config(&self) -> &ModelConfig;
    fn classify_tensor(&self, name: &str) -> WeightClass;
}

type Constructor = fn(&Value) -> Result<Box<dyn Architecture>>;

/// `config.json` `architectures[0]` value to constructor.
const REGISTRY: &[(&str, Constructor)] = &[
    ("Qwen4MoeForConditionalGeneration", Qwen4Moe::from_config),
    ("Qwen4ForConditionalGeneration", Qwen4Moe::from_config),
    ("Qwen4MoeForCausalLM", Qwen4Moe::from_config),
];

pub fn from_config(config: &Value) -> Result<Box<dyn Architecture>> {
    let name = config["architectures"][0]
        .as_str()
        .ok_or_else(|| ModelError::InvalidConfig("missing `architectures`".into()))?;
    let (_, construct) = REGISTRY
        .iter()
        .find(|(registered, _)| *registered == name)
        .ok_or_else(|| {
            let supported = REGISTRY.iter().map(|(n, _)| *n).collect::<Vec<_>>();
            ModelError::UnsupportedArchitecture(name.to_owned(), supported.join(", "))
        })?;
    construct(config)
}

/// Weight format declared by `quantization_config`, or BF16 when absent.
pub(crate) fn checkpoint_format(config: &Value) -> Result<WeightFormat> {
    let quant = config
        .get("quantization_config")
        .filter(|v| !v.is_null())
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|t| t.get("quantization_config"))
                .filter(|v| !v.is_null())
        });
    let Some(quant) = quant else {
        return Ok(WeightFormat::Bf16);
    };
    let method = quant["quant_method"].as_str().unwrap_or_default();
    let algo = quant["quant_algo"].as_str().unwrap_or_default();
    let fmt = quant["format"].as_str().unwrap_or_default();
    match (method, algo, fmt) {
        ("fp8", _, _) => Ok(WeightFormat::Fp8Block128),
        (_, "NVFP4", _) | ("nvfp4", _, _) | (_, _, "nvfp4-pack-quantized") => {
            Ok(WeightFormat::Nvfp4)
        }
        _ if has_nvfp4_config_group(quant) => Ok(WeightFormat::Nvfp4),
        ("awq", _, _) => {
            if let Some(v) = quant.get("bits").filter(|v| !v.is_null())
                && v.as_u64() != Some(4)
            {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported AWQ bits `{v}` (only 4-bit AWQ is supported)"
                )));
            }
            if let Some(v) = quant.get("group_size").filter(|v| !v.is_null())
                && v.as_u64() != Some(128)
            {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported AWQ group_size `{v}` (only group_size 128 is supported)"
                )));
            }
            if let Some(v) = quant.get("version").filter(|v| !v.is_null())
                && !v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("gemm"))
            {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported AWQ packing version `{v}` (only `gemm` is supported)"
                )));
            }
            Ok(WeightFormat::Int4Awq)
        }
        _ => Err(ModelError::InvalidConfig(format!(
            "unsupported quantization_config (quant_method `{method}`, quant_algo `{algo}`, format `{fmt}`)"
        ))),
    }
}

/// Detects ModelOpt or compressed-tensors mixed-precision NVFP4 configs whose
/// `config_groups` declare 4-bit float group-16 weights.
fn has_nvfp4_config_group(quant: &Value) -> bool {
    let Some(groups) = quant.get("config_groups").and_then(Value::as_object) else {
        return false;
    };
    groups.values().any(|group| {
        if group.get("format").and_then(Value::as_str) == Some("nvfp4-pack-quantized") {
            return true;
        }
        let Some(w) = group.get("weights") else {
            return false;
        };
        w.get("num_bits").and_then(Value::as_u64) == Some(4)
            && w.get("type").and_then(Value::as_str) == Some("float")
            && w.get("group_size").and_then(Value::as_u64) == Some(16)
    })
}
