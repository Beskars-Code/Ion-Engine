use std::borrow::Cow;

use ion_hal::{DevicePtr, DiscreteVramArena, MemoryBackend, Region, TieredHostOffload};
use ion_kernels::linear::{LinearLayout, LinearWeights, WeightFormat};
use ion_model::{Dtype, ModelDir, ModelError, WeightIndex};
use serde_json::json;

use super::{BLOCK, HIDDEN, INTER, KV, LAYERS, MAX_POSITION, RANK, TAPS, VOCAB, WINDOW};
use crate::error::{EngineError, Result};
use crate::runtime::weights::nvfp4_tile;

/// Check every checkpoint setting that the specialized GPU block relies on.
pub(super) fn checkpoint(spec: &str) -> Result<(WeightIndex, WeightFormat)> {
    let dir = ModelDir::resolve(spec)?;
    let config = dir.read_config()?;
    let expected = [
        ("/architectures", json!(["DFlash2DraftModel"])),
        ("/hidden_size", json!(HIDDEN)),
        ("/intermediate_size", json!(INTER)),
        ("/vocab_size", json!(VOCAB)),
        ("/draft_vocab_size", json!(VOCAB)),
        ("/max_position_embeddings", json!(MAX_POSITION)),
        ("/num_hidden_layers", json!(LAYERS)),
        ("/num_attention_heads", json!(16)),
        ("/num_key_value_heads", json!(2)),
        ("/head_dim", json!(128)),
        ("/block_size", json!(BLOCK)),
        ("/hidden_act", json!("silu")),
        ("/rms_norm_eps", json!(1e-6)),
        ("/use_gemma_norm", json!(false)),
        ("/is_causal", json!(true)),
        ("/attention_bias", json!(false)),
        ("/attention_sink_bias", json!(false)),
        ("/has_embed_tokens", json!(false)),
        ("/use_sliding_window", json!(true)),
        ("/sliding_window", json!(WINDOW)),
        ("/rope_is_neox_style", json!(true)),
        ("/rope_theta", json!(10_000_000)),
        ("/partial_rotary_factor", json!(1.0)),
        ("/layer_types", json!(vec!["sliding_attention"; LAYERS])),
        ("/dflash_config/target_layer_ids", json!(TAPS)),
        ("/dflash_config/block_size", json!(BLOCK)),
        ("/dflash_config/mask_token_id", json!(248077)),
        ("/dflash_config/attention_mode", json!("gqa")),
        ("/dflash_config/conv_kernel_size", json!(2)),
        ("/dflash_config/conv_group_size", json!(16)),
        ("/dflash_config/selector_rank", json!(RANK)),
        ("/dflash_config/selector_top_k", json!(16)),
        ("/dflash_config/output_multiplier", json!(1.0)),
        ("/dflash_config/final_logit_softcapping", json!(null)),
        ("/dflash_config/projector_type", json!(null)),
        ("/dflash_config/attention_sink_bias", json!(false)),
        ("/dflash_config/attention_value_scale", json!(null)),
    ];
    for (field, value) in expected {
        if config.pointer(field) != Some(&value) {
            return Err(
                ModelError::InvalidConfig(format!("DFlash2 requires {field} = {value}")).into(),
            );
        }
    }
    for field in ["rope_parameters", "rope_scaling"] {
        let rope = &config[field];
        if rope["rope_type"] != "default"
            || rope["use_fope"] != false
            || rope["partial_rotary_factor"] != 1.0
            || rope["rope_theta"] != 10_000_000
        {
            return Err(
                ModelError::InvalidConfig(format!("unsupported DFlash2 {field}: {rope}")).into(),
            );
        }
    }
    let format = match config.pointer("/dflash_config/projection_format") {
        None => WeightFormat::Bf16,
        Some(value) if value.as_str() == Some("ion-nvfp4-v1") => WeightFormat::Nvfp4,
        Some(value) => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported DFlash2 projection format {value}"
            ))
            .into());
        }
    };
    Ok((WeightIndex::open(&dir)?, format))
}

/// Matrix data and optional per-16 group scales in the device slab. A packed
/// projection has a single FP32 multiplier, also shared by its KV suffix.
#[derive(Clone, Copy)]
pub(super) struct Matrix {
    data: usize,
    scales: Option<(usize, f32)>,
}
impl Matrix {
    fn bf16(data: usize) -> Self {
        Self { data, scales: None }
    }

    fn skip_rows(self, rows: usize, cols: usize) -> Self {
        let elements = rows * cols;
        match self.scales {
            Some((offset, multiplier)) => Self {
                data: self.data + elements / 2,
                scales: Some((offset + elements / 16, multiplier)),
            },
            None => Self::bf16(self.data + elements * 2),
        }
    }
}
pub(super) struct Conv {
    pub base: usize,
    pub projection: Matrix,
}
pub(super) struct Layer {
    pub input_norm: usize,
    pub post_norm: usize,
    pub q_norm: usize,
    pub k_norm: usize,
    pub qkv: Matrix,
    pub kv: Matrix,
    pub output: Matrix,
    pub gate_up: Matrix,
    pub down: Matrix,
    pub attention_conv: Conv,
    pub mlp_conv: Conv,
}
pub(super) struct Weights {
    pub fc: Matrix,
    pub hidden_norm: usize,
    pub norm: usize,
    pub selector: Matrix,
    pub layers: Vec<Layer>,
}

#[derive(Default)]
struct Blob<'a> {
    tensors: Vec<Cow<'a, [u8]>>,
    bytes: usize,
}

fn tensor_bytes<'a>(
    index: &'a WeightIndex,
    name: &str,
    dtype: Dtype,
    shape: &[usize],
) -> Result<&'a [u8]> {
    let (info, bytes) = index
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.into()))?;
    if info.dtype != dtype
        || !info
            .shape
            .iter()
            .copied()
            .eq(shape.iter().map(|&d| d as u64))
        || bytes.len()
            != shape.iter().product::<usize>() * dtype.byte_size().expect("fixed-size tensor")
    {
        return Err(EngineError::InvalidWeight {
            name: name.into(),
            detail: format!(
                "expected {dtype:?} {shape:?}, got {:?} {:?} ({} bytes)",
                info.dtype,
                info.shape,
                bytes.len()
            ),
        });
    }
    Ok(bytes)
}

impl<'a> Blob<'a> {
    fn append(&mut self, index: &'a WeightIndex, name: &str, shape: &[usize]) -> Result<usize> {
        self.append_typed(index, name, Dtype::Bf16, shape)
    }

    fn append_typed(
        &mut self,
        index: &'a WeightIndex,
        name: &str,
        dtype: Dtype,
        shape: &[usize],
    ) -> Result<usize> {
        let bytes = tensor_bytes(index, name, dtype, shape)?;
        let offset = self.bytes;
        self.tensors.push(Cow::Borrowed(bytes));
        self.bytes += bytes.len();
        Ok(offset)
    }

    fn append_owned(&mut self, bytes: Vec<u8>) -> usize {
        let offset = self.bytes;
        self.bytes += bytes.len();
        self.tensors.push(Cow::Owned(bytes));
        offset
    }

    fn matrix(
        &mut self,
        index: &'a WeightIndex,
        prefix: &str,
        packed: &str,
        parts: &[(&str, usize)],
        cols: usize,
        format: WeightFormat,
    ) -> Result<Matrix> {
        if format == WeightFormat::Bf16 {
            let data = self.bytes;
            for &(name, rows) in parts {
                self.append(index, &format!("{prefix}{name}.weight"), &[rows, cols])?;
            }
            return Ok(Matrix::bf16(data));
        }
        let name = format!("{prefix}{packed}");
        let rows: usize = parts.iter().map(|p| p.1).sum();
        let raw_data = tensor_bytes(
            index,
            &format!("{name}.weight_packed"),
            Dtype::U8,
            &[rows, cols / 2],
        )?;
        let raw_scales = tensor_bytes(
            index,
            &format!("{name}.weight_scale"),
            Dtype::F8E4M3,
            &[rows, cols / 16],
        )?;
        let scalar_name = format!("{name}.weight_scale_2");
        let bytes = tensor_bytes(index, &scalar_name, Dtype::F32, &[1])?;
        let multiplier = f32::from_le_bytes(bytes.try_into().expect("validated scalar size"));
        if !multiplier.is_finite() || multiplier <= 0.0 {
            return Err(EngineError::InvalidWeight {
                name: scalar_name,
                detail: "expected a finite positive NVFP4 multiplier".into(),
            });
        }
        let (data, scales) = if rows % 16 == 0 && cols % 32 == 0 {
            let (tiled_data, tiled_scales) =
                nvfp4_tile::pack_planes(raw_data, raw_scales, rows, cols);
            (
                self.append_owned(tiled_data),
                self.append_owned(tiled_scales),
            )
        } else {
            let d = self.bytes;
            self.tensors.push(Cow::Borrowed(raw_data));
            self.bytes += raw_data.len();
            let s = self.bytes;
            self.tensors.push(Cow::Borrowed(raw_scales));
            self.bytes += raw_scales.len();
            (d, s)
        };
        Ok(Matrix {
            data,
            scales: Some((scales, multiplier)),
        })
    }

    fn upload(self, arena: &mut impl MemoryBackend) -> Result<Region> {
        let region = arena.reserve(self.bytes, 256)?;
        let mut offset = 0;
        for tensor in self.tensors {
            region
                .subregion(offset, tensor.len())?
                .write_from_host(&tensor)?;
            offset += tensor.len();
        }
        Ok(region)
    }
}

pub(super) struct Layout<'a> {
    device: Blob<'a>,
    host: Blob<'a>,
    weights: Weights,
}

impl<'a> Layout<'a> {
    pub fn read(index: &'a WeightIndex, format: WeightFormat) -> Result<Self> {
        let mut device = Blob::default();
        let mut host = Blob::default();
        let fc = device.matrix(
            index,
            "",
            "fc",
            &[("fc", HIDDEN)],
            TAPS.len() * HIDDEN,
            format,
        )?;
        let hidden_norm = device.append(index, "hidden_norm.weight", &[HIDDEN])?;
        let norm = device.append(index, "norm.weight", &[HIDDEN])?;
        let selector_prefix = "candidate_selector.hidden_projection";
        let selector = device.matrix(
            index,
            "",
            selector_prefix,
            &[(selector_prefix, RANK)],
            HIDDEN,
            format,
        )?;
        for name in [
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ] {
            host.append(index, name, &[VOCAB, RANK])?;
        }
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let prefix = format!("layers.{l}.");
            let mut matrix = |packed, parts: &[(&str, usize)], cols| {
                device.matrix(index, &prefix, packed, parts, cols, format)
            };
            let qkv = matrix(
                "self_attn.qkv_proj",
                &[
                    ("self_attn.q_proj", HIDDEN),
                    ("self_attn.k_proj", KV),
                    ("self_attn.v_proj", KV),
                ],
                HIDDEN,
            )?;
            let kv = qkv.skip_rows(HIDDEN, HIDDEN);
            let gate_up = matrix(
                "mlp.gate_up_proj",
                &[("mlp.gate_proj", INTER), ("mlp.up_proj", INTER)],
                HIDDEN,
            )?;
            let down = matrix("mlp.down_proj", &[("mlp.down_proj", HIDDEN)], INTER)?;
            let output = matrix("self_attn.o_proj", &[("self_attn.o_proj", HIDDEN)], HIDDEN)?;
            let mut tensor = |name: &str, shape: &[usize]| {
                device.append(index, &format!("{prefix}{name}"), shape)
            };
            layers.push(Layer {
                qkv,
                kv,
                gate_up,
                down,
                output,
                q_norm: tensor("self_attn.q_norm.weight", &[128])?,
                k_norm: tensor("self_attn.k_norm.weight", &[128])?,
                input_norm: tensor("input_layernorm.weight", &[HIDDEN])?,
                post_norm: tensor("post_attention_layernorm.weight", &[HIDDEN])?,
                attention_conv: Conv {
                    base: tensor("attention_conv.base_kernel", &[2, 2, HIDDEN])?,
                    projection: Matrix::bf16(tensor(
                        "attention_conv.kernel_projection.weight",
                        &[512, HIDDEN],
                    )?),
                },
                mlp_conv: Conv {
                    base: tensor("mlp_conv.base_kernel", &[2, 2, HIDDEN])?,
                    projection: Matrix::bf16(tensor(
                        "mlp_conv.kernel_projection.weight",
                        &[512, HIDDEN],
                    )?),
                },
            });
        }
        Ok(Self {
            device,
            host,
            weights: Weights {
                fc,
                hidden_norm,
                norm,
                selector,
                layers,
            },
        })
    }
    pub fn device_bytes(&self) -> usize {
        self.device.bytes
    }
    pub fn pinned_bytes(&self) -> usize {
        self.host.bytes
    }
    pub fn upload(self) -> Result<Resident> {
        let mut device_slab = DiscreteVramArena::new(self.device.bytes)?;
        let mut pinned_slab = TieredHostOffload::new(self.host.bytes)?;
        let device = self.device.upload(&mut device_slab)?;
        let host = self.host.upload(&mut pinned_slab)?;
        Ok(Resident {
            device,
            host,
            layout: self.weights,
        })
    }
}

pub(super) struct Resident {
    device: Region,
    host: Region,
    pub layout: Weights,
}
impl Resident {
    pub fn at(&self, offset: usize) -> DevicePtr {
        self.device.device_ptr().offset(offset)
    }
    pub fn linear(&self, matrix: Matrix, input: usize, output: usize) -> LinearWeights {
        let multiplier = matrix.scales.map_or(1.0, |(_, scale)| scale);
        let tiled = matrix.scales.is_some() && output % 16 == 0 && input % 32 == 0;
        LinearWeights {
            layout: if tiled {
                LinearLayout::Nvfp4TilePlanes
            } else {
                LinearLayout::RowMajor
            },
            format: if matrix.scales.is_some() {
                WeightFormat::Nvfp4
            } else {
                WeightFormat::Bf16
            },
            in_features: input,
            out_features: output,
            data: self.at(matrix.data),
            scales: matrix.scales.map(|(offset, _)| self.at(offset)),
            zeros_or_meta: None,
            tensor_scale: multiplier,
            tensor_scale_hi: multiplier,
        }
    }
    pub fn predecessor(&self) -> DevicePtr {
        self.host.device_ptr()
    }
    pub fn successor(&self) -> DevicePtr {
        self.host.device_ptr().offset(VOCAB * RANK * 2)
    }
}
