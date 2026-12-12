//! BiRefNet layers with their checkpoint weights, F32 on the GPU (the checkpoint
//! is F16, which upcasts exactly). Batch norms are folded into the convolution in
//! front of them, and convolution weights are reordered tap-major,
//! `[out, ky, kx, in]`, the column layout of the im2col kernels.

use ion_hal::DevicePtr;
use ion_kernels::ops::{Activation, DeformIm2colArgs, Im2colArgs, MapRows};
use ion_model::WeightIndex;

use super::map::{Gpu, Map, Slot};
use crate::error::Result;
use crate::media::streaming::{GpuBuffer, read_tensor_f32};

const BATCH_NORM_EPS: f32 = 1e-5;
const LAYER_NORM_EPS: f32 = 1e-5;

/// `y = x @ W^T + b` over rows.
pub struct Linear {
    weight: GpuBuffer,
    bias: Option<GpuBuffer>,
    in_features: usize,
    out_features: usize,
}

impl Linear {
    /// Loads `prefix.weight` `[out, inp]` and, with `bias`, `prefix.bias`.
    pub fn load(
        weights: &WeightIndex,
        prefix: &str,
        out: usize,
        inp: usize,
        bias: bool,
    ) -> Result<Self> {
        let weight = read_tensor_f32(weights, &format!("{prefix}.weight"), out * inp)?;
        let bias = bias
            .then(|| read_tensor_f32(weights, &format!("{prefix}.bias"), out))
            .transpose()?;
        Self::upload(&weight, bias.as_deref(), inp)
    }

    fn upload(weight: &[f32], bias: Option<&[f32]>, in_features: usize) -> Result<Self> {
        Ok(Self {
            weight: GpuBuffer::from_f32(weight)?,
            bias: bias.map(GpuBuffer::from_f32).transpose()?,
            in_features,
            out_features: weight.len() / in_features,
        })
    }

    pub fn bias(&self) -> Option<DevicePtr> {
        self.bias.as_ref().map(GpuBuffer::ptr)
    }

    /// `out = act(x @ W^T + b)`; with `accumulate` the product is added to `out`.
    pub fn forward(
        &self,
        gpu: &Gpu,
        x: DevicePtr,
        out: MapRows,
        accumulate: bool,
        act: Activation,
    ) -> Result<()> {
        gpu.gemm(self.weight.ptr(), self.in_features, x, out, accumulate)?;
        gpu.bias_act(out, self.bias(), act)
    }
}

pub struct LayerNorm {
    weight: GpuBuffer,
    bias: GpuBuffer,
    dim: usize,
}

impl LayerNorm {
    pub fn load(weights: &WeightIndex, prefix: &str, dim: usize) -> Result<Self> {
        let vector = |name: &str| {
            GpuBuffer::from_f32(&read_tensor_f32(weights, &format!("{prefix}.{name}"), dim)?)
        };
        Ok(Self {
            weight: vector("weight")?,
            bias: vector("bias")?,
            dim,
        })
    }

    /// Normalizes `rows` rows of `x` into `out`, which may alias `x`.
    pub fn forward(&self, gpu: &Gpu, x: DevicePtr, out: DevicePtr, rows: usize) -> Result<()> {
        // SAFETY: both buffers hold `rows` rows of `dim` values.
        unsafe {
            gpu.ops.fm_layernorm_f32(
                gpu.stream,
                x,
                Some(self.weight.ptr()),
                Some(self.bias.ptr()),
                out,
                rows as u32,
                self.dim as u32,
                LAYER_NORM_EPS,
            )?;
        }
        Ok(())
    }
}

/// A stride 1 convolution with `k / 2` zero padding.
pub struct Conv {
    linear: Linear,
    k: usize,
    in_channels: usize,
}

impl Conv {
    /// Loads convolution `prefix` with the batch norm `bn` behind it folded in, when given.
    pub fn load(
        weights: &WeightIndex,
        prefix: &str,
        shape: [usize; 3],
        bn: Option<&str>,
    ) -> Result<Self> {
        let conv = HostConv::load(weights, prefix, shape)?;
        match bn {
            Some(bn) => conv.fold_batch_norm(weights, bn)?.upload(),
            None => conv.upload(),
        }
    }

    pub fn out_channels(&self) -> usize {
        self.linear.out_features
    }

    pub fn forward(&self, gpu: &Gpu, x: &Map, out: Slot, act: Activation) -> Result<()> {
        if self.k == 1 {
            return self.linear.forward(gpu, x.ptr(), out.rows(), false, act);
        }
        let row_len = self.k * self.k * self.in_channels;
        columns_gemm(
            gpu,
            &self.linear,
            out.rows(),
            row_len,
            |col, start, count| {
                let args = Im2colArgs {
                    x: x.ptr(),
                    col,
                    height: x.height as u32,
                    width: x.width as u32,
                    channels: x.channels as u32,
                    k: self.k as u32,
                    pix_offset: start as u32,
                    pix_count: count as u32,
                };
                // SAFETY: `x` is live and the column buffer holds `count` rows of `row_len`.
                unsafe { gpu.ops.fm_im2col_f32(gpu.stream, &args)? };
                Ok(())
            },
        )?;
        gpu.bias_act(out.rows(), self.linear.bias(), act)
    }
}

/// A modulated deformable convolution with its batch norm folded in and a ReLU behind.
pub struct DeformConv {
    /// Every tap's `(dy, dx)` offset, then every tap's modulator logit.
    offset_mask: Conv,
    conv: Conv,
}

impl DeformConv {
    /// `prefix` holds `offset_conv`, `modulator_conv` and `regular_conv`; `shape`
    /// is `[out, in, k]`.
    pub fn load(weights: &WeightIndex, prefix: &str, bn: &str, shape: [usize; 3]) -> Result<Self> {
        let [out, inp, k] = shape;
        let taps = k * k;
        let offsets = HostConv::load(
            weights,
            &format!("{prefix}.offset_conv"),
            [2 * taps, inp, k],
        )?;
        let modulators =
            HostConv::load(weights, &format!("{prefix}.modulator_conv"), [taps, inp, k])?;
        let regular = HostConv::load(weights, &format!("{prefix}.regular_conv"), [out, inp, k])?;
        Ok(Self {
            offset_mask: offsets.stacked(modulators).upload()?,
            conv: regular.fold_batch_norm(weights, bn)?.upload()?,
        })
    }

    pub fn forward(&self, gpu: &Gpu, x: &Map, out: Slot) -> Result<()> {
        let k = self.conv.k;
        let offset_mask = Map::alloc(x.height, x.width, 3 * k * k)?;
        self.offset_mask
            .forward(gpu, x, offset_mask.all(), Activation::None)?;
        let row_len = k * k * x.channels;
        columns_gemm(
            gpu,
            &self.conv.linear,
            out.rows(),
            row_len,
            |col, start, count| {
                let args = DeformIm2colArgs {
                    x: x.ptr(),
                    offset_mask: offset_mask.ptr(),
                    col,
                    height: x.height as u32,
                    width: x.width as u32,
                    channels: x.channels as u32,
                    k: k as u32,
                    pix_offset: start as u32,
                    pix_count: count as u32,
                };
                // SAFETY: the maps are live and the column buffer holds `count` rows of `row_len`.
                unsafe { gpu.ops.deform_im2col_f32(gpu.stream, &args)? };
                Ok(())
            },
        )?;
        gpu.bias_act(out.rows(), self.conv.linear.bias(), Activation::Relu)
    }
}

/// Multiplies `linear` with the columns `fill(col, start, count)` lays out for
/// every pixel of `out`, as many pixels at a time as the column buffer holds.
/// The bias is left to the caller.
fn columns_gemm(
    gpu: &Gpu,
    linear: &Linear,
    out: MapRows,
    row_len: usize,
    fill: impl Fn(DevicePtr, usize, usize) -> Result<()>,
) -> Result<()> {
    let pixels = out.rows as usize;
    let chunk = gpu.column_pixels(row_len);
    for start in (0..pixels).step_by(chunk) {
        let count = chunk.min(pixels - start);
        fill(gpu.columns.ptr(), start, count)?;
        let part = MapRows {
            ptr: out.ptr.offset(start * out.ld as usize * 4),
            rows: count as u32,
            ..out
        };
        gpu.gemm(linear.weight.ptr(), row_len, gpu.columns.ptr(), part, false)?;
    }
    Ok(())
}

/// A checkpoint convolution on the host: weight `[out, in, k, k]` and bias
/// (zero when the checkpoint has none).
pub struct HostConv {
    weight: Vec<f32>,
    bias: Vec<f32>,
    out: usize,
    inp: usize,
    k: usize,
}

impl HostConv {
    /// A convolution of `shape` `[out, in, k]` from its weight `[out, in, k, k]` and bias.
    pub fn new(weight: Vec<f32>, bias: Vec<f32>, shape: [usize; 3]) -> Self {
        let [out, inp, k] = shape;
        Self {
            weight,
            bias,
            out,
            inp,
            k,
        }
    }

    /// Loads `prefix.weight` of `shape` `[out, in, k]` and `prefix.bias` when present.
    pub fn load(weights: &WeightIndex, prefix: &str, shape: [usize; 3]) -> Result<Self> {
        let [out, inp, k] = shape;
        let bias_key = format!("{prefix}.bias");
        let bias = match weights.contains(&bias_key) {
            true => read_tensor_f32(weights, &bias_key, out)?,
            false => vec![0.0; out],
        };
        let weight = read_tensor_f32(weights, &format!("{prefix}.weight"), out * inp * k * k)?;
        Ok(Self::new(weight, bias, shape))
    }

    /// Folds the eval-mode batch norm `bn` over this convolution's outputs into it.
    pub fn fold_batch_norm(mut self, weights: &WeightIndex, bn: &str) -> Result<Self> {
        let vector = |name: &str| read_tensor_f32(weights, &format!("{bn}.{name}"), self.out);
        let (gamma, beta) = (vector("weight")?, vector("bias")?);
        let (mean, var) = (vector("running_mean")?, vector("running_var")?);
        let row = self.weight.len() / self.out;
        for o in 0..self.out {
            let scale = gamma[o] / (var[o] + BATCH_NORM_EPS).sqrt();
            self.weight[o * row..(o + 1) * row]
                .iter_mut()
                .for_each(|w| *w *= scale);
            self.bias[o] = (self.bias[o] - mean[o]) * scale + beta[o];
        }
        Ok(self)
    }

    /// This convolution followed by the 1x1 convolution `weight` `[out2, out]`
    /// plus `bias` `[out2]`, as one convolution.
    pub fn followed_by(self, weight: &[f32], bias: &[f32]) -> Self {
        let row = self.weight.len() / self.out;
        let out2 = bias.len();
        let mut fused = vec![0.0; out2 * row];
        let mut fused_bias = bias.to_vec();
        for (o2, mixed) in fused.chunks_exact_mut(row).enumerate() {
            for o in 0..self.out {
                let factor = weight[o2 * self.out + o];
                let source = &self.weight[o * row..(o + 1) * row];
                mixed
                    .iter_mut()
                    .zip(source)
                    .for_each(|(m, w)| *m += factor * w);
                fused_bias[o2] += factor * self.bias[o];
            }
        }
        Self {
            weight: fused,
            bias: fused_bias,
            out: out2,
            ..self
        }
    }

    /// The outputs of `self`, then those of `other`, over the same input.
    fn stacked(mut self, other: Self) -> Self {
        self.weight.extend(other.weight);
        self.bias.extend(other.bias);
        self.out += other.out;
        self
    }

    pub fn upload(self) -> Result<Conv> {
        let taps = self.k * self.k;
        let mut tap_major = vec![0.0; self.weight.len()];
        for (index, value) in self.weight.iter().enumerate() {
            let (o, rest) = (index / (self.inp * taps), index % (self.inp * taps));
            let (c, tap) = (rest / taps, rest % taps);
            tap_major[(o * taps + tap) * self.inp + c] = *value;
        }
        Ok(Conv {
            linear: Linear::upload(&tap_major, Some(&self.bias), taps * self.inp)?,
            k: self.k,
            in_channels: self.inp,
        })
    }
}
