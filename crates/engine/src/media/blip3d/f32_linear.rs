//! A linear layer that keeps its weights and math in F32: the layers upstream
//! evaluates in fp32 around lower precision blocks (the connectors, and the
//! input and output layers of the sparse decoders).

use ion_kernels::ops::{Activation, MapRows};
use ion_model::WeightIndex;

use super::runtime::Blip3dRuntime;
use crate::error::Result;
use crate::media::streaming::{GpuBuffer, read_tensor_f32};

pub struct F32Linear {
    /// `[out_features, in_features]`.
    weight: GpuBuffer,
    bias: GpuBuffer,
    pub in_features: usize,
    pub out_features: usize,
}

impl F32Linear {
    /// Loads `prefix.weight` `[out, inp]` and `prefix.bias`, upcast from any float dtype.
    pub fn load(weights: &WeightIndex, prefix: &str, out: usize, inp: usize) -> Result<Self> {
        let weight = read_tensor_f32(weights, &format!("{prefix}.weight"), out * inp)?;
        let bias = read_tensor_f32(weights, &format!("{prefix}.bias"), out)?;
        Self::upload(&weight, &bias)
    }

    pub fn upload(weight: &[f32], bias: &[f32]) -> Result<Self> {
        Ok(Self {
            weight: GpuBuffer::from_f32(weight)?,
            bias: GpuBuffer::from_f32(bias)?,
            in_features: weight.len() / bias.len(),
            out_features: bias.len(),
        })
    }

    /// `y = act(x @ W^T + b)` over `rows` rows; with `accumulate`, `y += x @ W^T + b`.
    pub fn apply(
        &self,
        rt: &Blip3dRuntime,
        (x, y): (&GpuBuffer, &GpuBuffer),
        rows: usize,
        accumulate: bool,
        act: Activation,
    ) -> Result<()> {
        let out = MapRows {
            ptr: y.ptr(),
            rows: rows as u32,
            cols: self.out_features as u32,
            ld: self.out_features as u32,
        };
        // SAFETY: callers size `x` for `rows` rows of `in_features` and `y` of
        // `out_features` F32 values, and keep both alive until the stream syncs.
        unsafe {
            rt.linear.cublas().gemm_f32_tn(
                &rt.stream,
                self.out_features,
                rows,
                self.in_features,
                self.weight.ptr(),
                x.ptr(),
                y.ptr(),
                self.out_features,
                if accumulate { 1.0 } else { 0.0 },
            )?;
            rt.ops
                .fm_bias_act_f32(&rt.stream, out, Some(self.bias.ptr()), act)?;
        }
        Ok(())
    }
}
