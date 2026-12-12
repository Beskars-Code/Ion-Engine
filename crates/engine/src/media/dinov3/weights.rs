//! `DINOv3` checkpoint tensors on the GPU. The checkpoint is FP32; every tensor
//! is rounded to BF16 once here, with each block's layer scale folded into the
//! projection in front of it.

use ion_kernels::linear::{MediaLinearWeight, MediaWeightEncoding};
use ion_model::{DinoV3Config, WeightIndex};

use crate::error::Result;
use crate::media::streaming::{GpuBuffer, LoadedLinear, f32_to_bf16_bytes, read_tensor_f32};

pub struct AffineNorm {
    pub weight: GpuBuffer,
    pub bias: GpuBuffer,
}

impl AffineNorm {
    fn load(weights: &WeightIndex, prefix: &str, dim: usize) -> Result<Self> {
        let vector = |name: &str| -> Result<GpuBuffer> {
            let values = read_tensor_f32(weights, &format!("{prefix}.{name}"), dim)?;
            GpuBuffer::from_bytes(&f32_to_bf16_bytes(&values))
        };
        Ok(Self {
            weight: vector("weight")?,
            bias: vector("bias")?,
        })
    }
}

pub struct Block {
    pub norm1: AffineNorm,
    pub query: LoadedLinear,
    pub key: LoadedLinear,
    pub value: LoadedLinear,
    pub attn_out: LoadedLinear,
    pub norm2: AffineNorm,
    pub mlp_up: LoadedLinear,
    pub mlp_down: LoadedLinear,
}

impl Block {
    pub fn load(weights: &WeightIndex, cfg: &DinoV3Config, index: usize) -> Result<Self> {
        let (dim, wide) = (cfg.hidden_size, cfg.intermediate_size);
        let prefix = format!("layer.{index}");
        let scale = |name: &str| read_tensor_f32(weights, &format!("{prefix}.{name}.lambda1"), dim);
        let linear = |name: &str, out: usize, inp: usize, row_scale: Option<&[f32]>| {
            load_linear(weights, &format!("{prefix}.{name}"), out, inp, row_scale)
        };
        Ok(Self {
            norm1: AffineNorm::load(weights, &format!("{prefix}.norm1"), dim)?,
            query: linear("attention.q_proj", dim, dim, None)?,
            key: linear("attention.k_proj", dim, dim, None)?,
            value: linear("attention.v_proj", dim, dim, None)?,
            attn_out: linear("attention.o_proj", dim, dim, Some(&scale("layer_scale1")?))?,
            norm2: AffineNorm::load(weights, &format!("{prefix}.norm2"), dim)?,
            mlp_up: linear("mlp.up_proj", wide, dim, None)?,
            mlp_down: linear("mlp.down_proj", dim, wide, Some(&scale("layer_scale2")?))?,
        })
    }
}

/// Uploads `prefix.weight` `[out, inp]` and its bias when the checkpoint has one.
/// `row_scale` multiplies every output channel, which is how a layer scale
/// behind the projection is absorbed into it.
pub fn load_linear(
    weights: &WeightIndex,
    prefix: &str,
    out: usize,
    inp: usize,
    row_scale: Option<&[f32]>,
) -> Result<LoadedLinear> {
    let mut weight = read_tensor_f32(weights, &format!("{prefix}.weight"), out * inp)?;
    let bias_key = format!("{prefix}.bias");
    let mut bias = match weights.contains(&bias_key) {
        true => Some(read_tensor_f32(weights, &bias_key, out)?),
        false => None,
    };
    for (channel, factor) in row_scale.into_iter().flatten().enumerate() {
        weight[channel * inp..(channel + 1) * inp]
            .iter_mut()
            .for_each(|value| *value *= factor);
        if let Some(bias) = bias.as_mut() {
            bias[channel] *= factor;
        }
    }
    let weight_buf = GpuBuffer::from_bytes(&f32_to_bf16_bytes(&weight))?;
    let bias_buf = bias.map(|bias| GpuBuffer::from_f32(&bias)).transpose()?;
    let linear = MediaLinearWeight {
        out_features: out,
        in_features: inp,
        data: weight_buf.ptr(),
        bias_bf16: None,
        bias_f32: bias_buf.as_ref().map(GpuBuffer::ptr),
        encoding: MediaWeightEncoding::Bf16,
    };
    let buffers = std::iter::once(weight_buf).chain(bias_buf).collect();
    Ok(LoadedLinear::from_parts(linear, buffers))
}
