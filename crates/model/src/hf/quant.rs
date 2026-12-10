//! Quantization scheme detection for HuggingFace, ComfyUI, and Sfumato safetensors.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::index::WeightIndex;

/// Quantization scheme carried by a tensor or checkpoint shard.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantScheme {
    Bf16,
    Fp16,
    Fp32,
    /// Per-tensor FP8 E4M3 with scalar `weight_scale` (ComfyUI `float8_e4m3fn`).
    Fp8Tensorwise,
    /// Blockwise FP8 E4M3 (128x128 blocks, Ion LLM format).
    Fp8Block128,
    /// Native Blackwell NVFP4 (`E2M1` + `UE4M3` block-16 + `weight_scale_2`) with
    /// optional SmoothQuant `smooth_scale` and rank-R BF16 SVDQuant `lora_down`/`lora_up`.
    Nvfp4SvdQuant {
        block_size: usize,
        svd_rank: usize,
    },
    /// ComfyUI NVFP4-AWQ (`E2M1` + `UE4M3` block-16 + `weight_scale_2` + optional `pre_quant_scale`).
    Nvfp4Awq {
        block_size: usize,
    },
    /// Per-channel INT8 with optional Walsh-Hadamard `convrot` input rotation.
    Int8Tensorwise {
        convrot_group_size: Option<usize>,
    },
    /// Hybrid asymmetric W4A8 (`comfy_quant` `asym_w4a8_int8`).
    AsymW4A8 {
        group_size: usize,
        convrot_group_size: Option<usize>,
    },
}

#[derive(Deserialize)]
struct ComfyQuantJson {
    format: String,
    #[serde(default)]
    group_size: Option<usize>,
    #[serde(default)]
    convrot: Option<bool>,
    #[serde(default)]
    convrot_groupsize: Option<usize>,
}

/// Parses a `*.comfy_quant` raw U8 JSON tensor into a [`QuantScheme`].
pub fn parse_comfy_quant(bytes: &[u8]) -> Option<QuantScheme> {
    let parsed: ComfyQuantJson = serde_json::from_slice(bytes).ok()?;
    let convrot = parsed
        .convrot
        .filter(|&on| on)
        .map(|_| parsed.convrot_groupsize.unwrap_or(256));
    match parsed.format.as_str() {
        "float8_e4m3fn" => Some(QuantScheme::Fp8Tensorwise),
        "nvfp4" => Some(QuantScheme::Nvfp4Awq {
            block_size: parsed.group_size.unwrap_or(16),
        }),
        "int8_tensorwise" => Some(QuantScheme::Int8Tensorwise {
            convrot_group_size: convrot,
        }),
        "asym_w4a8_int8" => Some(QuantScheme::AsymW4A8 {
            group_size: parsed.group_size.unwrap_or(16),
            convrot_group_size: convrot,
        }),
        _ => None,
    }
}

/// Inspects a shard's `__metadata__` map for Sfumato or ComfyUI quantization tags.
pub fn scheme_from_metadata(meta: &BTreeMap<String, String>) -> Option<QuantScheme> {
    if meta.get("format").map(String::as_str) == Some("nvfp4") {
        let block_size = meta
            .get("block_size")
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let svd_rank = meta
            .get("svd_rank")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        return Some(QuantScheme::Nvfp4SvdQuant {
            block_size,
            svd_rank,
        });
    }
    if meta.get("quant").map(String::as_str) == Some("fp8") {
        return Some(QuantScheme::Fp8Tensorwise);
    }
    None
}

/// Resolves the quantization scheme of a named linear weight prefix (such as
/// `transformer_blocks.0.attn.to_q`), checking its `.comfy_quant` tensor first
/// and falling back to shard metadata.
pub fn tensor_quant_scheme(weights: &WeightIndex, prefix: &str) -> QuantScheme {
    let comfy_key = format!("{prefix}.comfy_quant");
    if let Some((_, bytes)) = weights.tensor(&comfy_key) {
        if let Some(scheme) = parse_comfy_quant(bytes) {
            return scheme;
        }
    }
    let svd_key = format!("{prefix}.lora_down");
    let scale2_key = format!("{prefix}.weight_scale_2");
    if weights.contains(&scale2_key) && weights.contains(&svd_key) {
        let rank = weights
            .tensor(&svd_key)
            .and_then(|(info, _)| info.shape.first().copied())
            .unwrap_or(32) as usize;
        return QuantScheme::Nvfp4SvdQuant {
            block_size: 16,
            svd_rank: rank,
        };
    }
    if weights.contains(&scale2_key) {
        return QuantScheme::Nvfp4Awq { block_size: 16 };
    }
    let scale_key = format!("{prefix}.weight_scale");
    if let Some((info, _)) = weights.tensor(&format!("{prefix}.weight")) {
        return infer_from_weight_dtype(&info.dtype, weights.contains(&scale_key));
    }
    scheme_from_metadata(&weights.metadata()).unwrap_or(QuantScheme::Bf16)
}

fn infer_from_weight_dtype(dtype: &super::safetensors::Dtype, has_scale: bool) -> QuantScheme {
    use super::safetensors::Dtype;
    match dtype {
        Dtype::F8E4M3 if has_scale => QuantScheme::Fp8Tensorwise,
        Dtype::I8 if has_scale => QuantScheme::Int8Tensorwise {
            convrot_group_size: None,
        },
        Dtype::F16 => QuantScheme::Fp16,
        Dtype::F32 => QuantScheme::Fp32,
        _ => QuantScheme::Bf16,
    }
}
