//! LoRA adapter metadata and tensor indexing for runtime low-rank deltas
//! (including 4-step Turbo LoRAs on quantized FP8/NVFP4 DiT weights).

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{ModelError, Result};
use crate::hf::{Dtype, SafetensorsFile, TensorInfo};

/// One low-rank adapter pair `delta = (alpha / rank) * (lora_B @ lora_A)`.
#[derive(Clone, Debug)]
pub struct LoraLayer {
    pub target_prefix: String,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scale: f32,
    pub lora_a_key: String,
    pub lora_b_key: String,
    pub dtype: Dtype,
}

/// Strategy for translating Diffusers/ComfyUI LoRA keys to a model's weight keys
/// (for example split `gate_layer`/`proj` targeting fused `gate_up`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraTargetMapping {
    Identity,
    /// Strips leading `transformer.` / `diffusion_model.` prefixes.
    StripModelPrefix,
}

/// Memory-mapped LoRA safetensors file with indexed target layers.
pub struct LoraAdapter {
    file: SafetensorsFile,
    layers: BTreeMap<String, LoraLayer>,
    strength: f32,
}

impl LoraAdapter {
    pub fn open(path: &Path, strength: f32, mapping: LoraTargetMapping) -> Result<Self> {
        let file = SafetensorsFile::open(path)?;
        let mut layers = BTreeMap::new();
        for (name, a_info) in file.tensors() {
            let Some(base) = name.strip_suffix(".lora_A.weight") else {
                continue;
            };
            let b_key = format!("{base}.lora_B.weight");
            let Some(b_info) = file.tensors().get(&b_key) else {
                continue;
            };
            let layer = build_layer(&file, base, a_info, b_info, mapping)?;
            layers.insert(layer.target_prefix.clone(), layer);
        }
        Ok(Self {
            file,
            layers,
            strength,
        })
    }

    pub fn strength(&self) -> f32 {
        self.strength
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn layer(&self, target_prefix: &str) -> Option<&LoraLayer> {
        self.layers.get(target_prefix)
    }

    pub fn layers(&self) -> &BTreeMap<String, LoraLayer> {
        &self.layers
    }

    pub fn tensor_bytes(&self, key: &str) -> Option<(&TensorInfo, &[u8])> {
        let info = self.file.tensors().get(key)?;
        Some((info, self.file.data(info)))
    }
}

fn build_layer(
    file: &SafetensorsFile,
    base: &str,
    a_info: &TensorInfo,
    b_info: &TensorInfo,
    mapping: LoraTargetMapping,
) -> Result<LoraLayer> {
    if a_info.shape.len() != 2 || b_info.shape.len() != 2 {
        return Err(ModelError::InvalidConfig(format!(
            "LoRA `{base}` must be 2D matrices, got {:?} and {:?}",
            a_info.shape, b_info.shape
        )));
    }
    if a_info.dtype != b_info.dtype {
        return Err(ModelError::InvalidConfig(format!(
            "LoRA `{base}` dtype mismatch: A={:?}, B={:?}",
            a_info.dtype, b_info.dtype
        )));
    }
    let elem_bytes = match a_info.dtype {
        Dtype::Bf16 | Dtype::F16 => 2usize,
        Dtype::F32 => 4usize,
        ref other => {
            return Err(ModelError::InvalidConfig(format!(
                "LoRA `{base}` unsupported dtype {other:?}"
            )));
        }
    };
    let rank = a_info.shape[0] as usize;
    let in_features = a_info.shape[1] as usize;
    let out_features = b_info.shape[0] as usize;
    if b_info.shape[1] as usize != rank || rank == 0 || in_features == 0 || out_features == 0 {
        return Err(ModelError::InvalidConfig(format!(
            "LoRA `{base}` invalid shape: A={:?}, B={:?}",
            a_info.shape, b_info.shape
        )));
    }
    let expected_a = rank
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| ModelError::InvalidConfig(format!("LoRA `{base}` A byte overflow")))?;
    let expected_b = out_features
        .checked_mul(rank)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| ModelError::InvalidConfig(format!("LoRA `{base}` B byte overflow")))?;
    if file.data(a_info).len() != expected_a || file.data(b_info).len() != expected_b {
        return Err(ModelError::InvalidConfig(format!(
            "LoRA `{base}` byte length mismatch: A={} (expected {expected_a}), B={} (expected {expected_b})",
            file.data(a_info).len(),
            file.data(b_info).len()
        )));
    }
    let alpha = read_alpha(file, base).unwrap_or(rank as f32);
    let target_prefix = normalize_target(base, mapping);
    Ok(LoraLayer {
        target_prefix,
        rank,
        in_features,
        out_features,
        scale: alpha / rank as f32,
        lora_a_key: format!("{base}.lora_A.weight"),
        lora_b_key: format!("{base}.lora_B.weight"),
        dtype: a_info.dtype.clone(),
    })
}

fn read_alpha(file: &SafetensorsFile, base: &str) -> Option<f32> {
    let key = format!("{base}.alpha");
    let info = file.tensors().get(&key)?;
    let bytes = file.data(info);
    match info.dtype {
        Dtype::F32 => Some(f32::from_le_bytes(bytes.try_into().ok()?)),
        Dtype::Bf16 => {
            let bits = u16::from_le_bytes(bytes.try_into().ok()?);
            Some(f32::from_bits(u32::from(bits) << 16))
        }
        Dtype::F16 => {
            let bits = u32::from(u16::from_le_bytes(bytes.try_into().ok()?));
            let sign = (bits & 0x8000) << 16;
            let exponent = (bits >> 10) & 0x1f;
            let fraction = bits & 0x03ff;
            let magnitude = match exponent {
                0 => (fraction as f32 * (1.0 / 16_777_216.0)).to_bits(),
                31 => 0x7f80_0000 | (fraction << 13),
                _ => ((exponent + 112) << 23) | (fraction << 13),
            };
            Some(f32::from_bits(sign | magnitude))
        }
        _ => None,
    }
}

fn normalize_target(base: &str, mapping: LoraTargetMapping) -> String {
    if mapping == LoraTargetMapping::Identity {
        return base.to_owned();
    }
    base.strip_prefix("transformer.")
        .or_else(|| base.strip_prefix("diffusion_model."))
        .unwrap_or(base)
        .to_owned()
}
