use std::collections::BTreeMap;
use std::path::Path;

use ion_kernels::linear::LoraBranch;
use ion_model::{LoraAdapter, LoraTargetMapping, QuantScheme, WeightIndex, tensor_quant_scheme};

use crate::error::{EngineError, Result};
use crate::media::streaming::{GpuBuffer, tensor_to_bf16_bytes};

#[derive(Default)]
pub(crate) struct DiTLora {
    branches: BTreeMap<String, LoraBranch>,
    buffers: Vec<GpuBuffer>,
}

pub(crate) struct BlockLora<'a> {
    adapter: &'a DiTLora,
    prefix: Option<String>,
}

impl BlockLora<'_> {
    pub(crate) fn branches(&self, suffix: &str) -> &[LoraBranch] {
        self.prefix.as_ref().map_or(&[], |prefix| {
            self.adapter.branches(&format!("{prefix}.{suffix}"))
        })
    }
}

impl DiTLora {
    pub(crate) fn load(weights: &WeightIndex, selection: Option<(&Path, f32)>) -> Result<Self> {
        let mut loaded = Self::default();
        let Some((path, strength)) = selection else {
            return Ok(loaded);
        };
        let adapter = LoraAdapter::open(path, strength, LoraTargetMapping::StripModelPrefix)?;
        if adapter.is_empty() {
            return Err(EngineError::InvalidMediaRequest(format!(
                "LoRA {} has no paired projection weights",
                path.display()
            )));
        }
        for (target, layer) in adapter.layers() {
            let key = format!("{target}.weight");
            let (info, _) = weights
                .tensor(&key)
                .ok_or_else(|| EngineError::MissingWeight(key.clone()))?;
            let input_multiplier = match tensor_quant_scheme(weights, target) {
                QuantScheme::Nvfp4SvdQuant { .. } | QuantScheme::Nvfp4Awq { .. } => 2,
                _ => 1,
            };
            if info.shape.len() != 2
                || info.shape[0] as usize != layer.out_features
                || (info.shape[1] as usize).checked_mul(input_multiplier) != Some(layer.in_features)
            {
                return Err(EngineError::InvalidWeight {
                    name: key,
                    detail: format!(
                        "LoRA projection [{}x{}] does not match checkpoint shape {:?}",
                        layer.out_features, layer.in_features, info.shape
                    ),
                });
            }
            let (a_info, a_raw) = adapter
                .tensor_bytes(&layer.lora_a_key)
                .ok_or_else(|| EngineError::MissingWeight(layer.lora_a_key.clone()))?;
            let (b_info, b_raw) = adapter
                .tensor_bytes(&layer.lora_b_key)
                .ok_or_else(|| EngineError::MissingWeight(layer.lora_b_key.clone()))?;
            let a = GpuBuffer::from_bytes(&tensor_to_bf16_bytes(
                &layer.lora_a_key,
                &a_info.dtype,
                a_raw,
            )?)?;
            let b = GpuBuffer::from_bytes(&tensor_to_bf16_bytes(
                &layer.lora_b_key,
                &b_info.dtype,
                b_raw,
            )?)?;
            loaded.branches.insert(
                target.clone(),
                LoraBranch {
                    a: a.ptr(),
                    b: b.ptr(),
                    rank: layer.rank,
                    in_features: layer.in_features,
                    out_features: layer.out_features,
                    col_offset: 0,
                    scale: layer.scale * adapter.strength(),
                },
            );
            loaded.buffers.extend([a, b]);
        }
        Ok(loaded)
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        self.buffers
            .iter()
            .map(|buffer| buffer.bytes() as u64)
            .sum()
    }

    pub(crate) fn branches(&self, target: &str) -> &[LoraBranch] {
        self.branches.get(target).map_or(&[], std::slice::from_ref)
    }

    pub(crate) fn block(&self, group: &str, index: usize) -> BlockLora<'_> {
        BlockLora {
            adapter: self,
            prefix: (!self.branches.is_empty()).then(|| format!("{group}.{index}")),
        }
    }
}
