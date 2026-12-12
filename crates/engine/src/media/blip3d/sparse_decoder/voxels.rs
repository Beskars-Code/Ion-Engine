//! The GPU side of a sparse decode: a level's voxel set, the layers over it, and
//! the kernel launches the blocks share. Features are `[rows, channels]` FP16,
//! the checkpoint's own precision; the decoder's F32 ends cross over here.

use ion_kernels::ops::{
    HalfLayerNormArgs, HalfLinearArgs, SPARSE_CONV_TAPS, SparseChildGatherArgs, SparseConvArgs,
    SparseNeighborArgs,
};
use ion_model::{Dtype, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::blip3d::runtime::Blip3dRuntime;
use crate::media::streaming::{GpuBuffer, fp16_bytes_to_f32};

/// Gathered neighbor rows of one convolution chunk. A level with more rows than
/// fit runs in several chunks, so this bounds the convolution's extra VRAM.
const GATHER_BYTES: usize = 256 << 20;

/// Uploads an FP16 checkpoint tensor of `elems` values as it is stored.
fn load_f16(weights: &WeightIndex, key: &str, elems: usize) -> Result<GpuBuffer> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    if info.dtype != Dtype::F16 || bytes.len() != elems * 2 {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected FP16[{elems}], got {:?} shape {:?}",
                info.dtype, info.shape
            ),
        });
    }
    GpuBuffer::from_bytes(bytes)
}

/// The voxels of one level in row order, as the neighbor map convolutions read.
pub struct VoxelLevel {
    pub rows: usize,
    pub resolution: usize,
    /// `[rows, 27]` u32 neighbor rows.
    neighbors: GpuBuffer,
}

impl VoxelLevel {
    pub fn new(rt: &Blip3dRuntime, coords: &[[u32; 3]], resolution: usize) -> Result<Self> {
        if coords.is_empty() || coords.iter().flatten().any(|c| *c as usize >= resolution) {
            return Err(EngineError::InvalidMediaRequest(format!(
                "a sparse level needs voxels inside its {resolution}^3 grid, got {}",
                coords.len()
            )));
        }
        let rows = coords.len();
        let device_coords = GpuBuffer::from_u32(coords.as_flattened())?;
        let grid = GpuBuffer::alloc(resolution.pow(3) * 4)?;
        let neighbors = GpuBuffer::alloc(rows * SPARSE_CONV_TAPS * 4)?;
        let args = SparseNeighborArgs {
            coords: device_coords.ptr(),
            grid: grid.ptr(),
            neighbors: neighbors.ptr(),
            rows: rows as u32,
            resolution: resolution as u32,
        };
        // SAFETY: the three buffers hold `[rows, 3]`, `resolution^3` and `[rows, 27]`
        // u32, and the sync keeps the scratch alive until the launches finished.
        unsafe { rt.ops.sparse_neighbor_map(&rt.stream, &args)? };
        rt.stream.synchronize()?;
        Ok(Self {
            rows,
            resolution,
            neighbors,
        })
    }
}

/// A 3x3x3 submanifold convolution: outputs sit on the input voxels.
pub struct SparseConv {
    /// `[cout, 27, cin]`, the checkpoint layout.
    weight: GpuBuffer,
    bias: GpuBuffer,
    cin: usize,
    cout: usize,
}

impl SparseConv {
    pub fn load(weights: &WeightIndex, prefix: &str, cout: usize, cin: usize) -> Result<Self> {
        let elems = cout * SPARSE_CONV_TAPS * cin;
        Ok(Self {
            weight: load_f16(weights, &format!("{prefix}.weight"), elems)?,
            bias: load_f16(weights, &format!("{prefix}.bias"), cout)?,
            cin,
            cout,
        })
    }
}

pub struct Linear {
    /// `[out_features, in_features]`.
    weight: GpuBuffer,
    bias: GpuBuffer,
    pub in_features: usize,
    pub out_features: usize,
}

impl Linear {
    pub fn load(
        weights: &WeightIndex,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: load_f16(
                weights,
                &format!("{prefix}.weight"),
                out_features * in_features,
            )?,
            bias: load_f16(weights, &format!("{prefix}.bias"), out_features)?,
            in_features,
            out_features,
        })
    }
}

/// LayerNorm weights of one block.
pub struct AffineNorm {
    weight: GpuBuffer,
    bias: GpuBuffer,
}

impl AffineNorm {
    pub fn load(weights: &WeightIndex, prefix: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            weight: load_f16(weights, &format!("{prefix}.weight"), dim)?,
            bias: load_f16(weights, &format!("{prefix}.bias"), dim)?,
        })
    }
}

/// Which channel group of its parent level each child voxel reads, on the GPU.
pub struct ChildGroups {
    /// `[count]` u32.
    rows: GpuBuffer,
    pub count: usize,
}

impl ChildGroups {
    pub fn upload(groups: &[u32]) -> Result<Self> {
        Ok(Self {
            rows: GpuBuffer::from_u32(groups)?,
            count: groups.len(),
        })
    }
}

/// One decode in flight: the kernel handles and the scratch its convolutions share.
///
/// Launches are asynchronous: call [`Self::finish`] before dropping a buffer a
/// launch used.
pub struct SparsePass<'a> {
    pub rt: &'a Blip3dRuntime,
    gather: GpuBuffer,
}

impl<'a> SparsePass<'a> {
    pub fn new(rt: &'a Blip3dRuntime) -> Result<Self> {
        Ok(Self {
            rt,
            gather: GpuBuffer::alloc(GATHER_BYTES)?,
        })
    }

    pub fn finish(&self) -> Result<()> {
        Ok(self.rt.stream.synchronize()?)
    }

    /// Uploads host values as FP16 features.
    pub fn upload(&self, values: &[f32]) -> Result<GpuBuffer> {
        self.to_half(&GpuBuffer::from_f32(values)?, values.len())
    }

    /// Rounds the first `values` F32 values of `x` to new FP16 features.
    pub fn to_half(&self, x: &GpuBuffer, values: usize) -> Result<GpuBuffer> {
        let features = GpuBuffer::alloc(values * 2)?;
        // SAFETY: `x` holds `values` F32 and `features` as many FP16 values; the
        // sync keeps `x` alive until the launch finished.
        unsafe {
            self.rt
                .ops
                .f32_to_f16(&self.rt.stream, x.ptr(), features.ptr(), values as u64)?;
        }
        self.finish()?;
        Ok(features)
    }

    /// Copies the first `values` FP16 features of `x` into a new F32 buffer.
    pub fn widen(&self, x: &GpuBuffer, values: usize) -> Result<GpuBuffer> {
        let wide = GpuBuffer::alloc(values * 4)?;
        // SAFETY: `x` holds `values` FP16 and `wide` as many F32 values; callers
        // sync before dropping `x`.
        unsafe {
            self.rt
                .ops
                .fp16_to_f32(&self.rt.stream, x.ptr(), wide.ptr(), values as u64)?;
        }
        Ok(wide)
    }

    /// Reads the first `values` features of `x` back to the host.
    pub fn download(&self, x: &GpuBuffer, values: usize) -> Result<Vec<f32>> {
        self.finish()?;
        Ok(fp16_bytes_to_f32(&x.read_to_vec(values * 2)?))
    }

    /// Convolves `x` (`[rows, cin]`) over `level` into a new `[rows, cout]` buffer.
    pub fn conv(&self, conv: &SparseConv, level: &VoxelLevel, x: &GpuBuffer) -> Result<GpuBuffer> {
        let out = GpuBuffer::alloc(level.rows * conv.cout * 2)?;
        let args = SparseConvArgs {
            x: x.ptr(),
            neighbors: level.neighbors.ptr(),
            weight: conv.weight.ptr(),
            bias: conv.bias.ptr(),
            out: out.ptr(),
            gather: self.gather.ptr(),
            gather_bytes: self.gather.bytes(),
            rows: level.rows,
            cin: conv.cin,
            cout: conv.cout,
        };
        // SAFETY: `x` and `out` hold `level.rows` rows of the convolution's widths,
        // the map belongs to `level`, and callers sync before dropping any of them.
        unsafe {
            self.rt
                .ops
                .sparse_conv3_f16(&self.rt.stream, self.rt.linear.cublas(), &args)?;
        }
        Ok(out)
    }

    /// Applies `linear` to `rows` rows of `x` into `out`.
    pub fn project_into(
        &self,
        linear: &Linear,
        x: &GpuBuffer,
        out: &GpuBuffer,
        rows: usize,
    ) -> Result<()> {
        let args = HalfLinearArgs {
            x: x.ptr(),
            weight: linear.weight.ptr(),
            bias: linear.bias.ptr(),
            out: out.ptr(),
            rows,
            in_features: linear.in_features,
            out_features: linear.out_features,
        };
        // SAFETY: callers size `x` and `out` for `rows` rows of the layer's widths.
        unsafe {
            self.rt
                .ops
                .linear_f16(&self.rt.stream, self.rt.linear.cublas(), &args)?;
        }
        Ok(())
    }

    /// Applies `linear` to `rows` rows of `x` into a new buffer.
    pub fn project(&self, linear: &Linear, x: &GpuBuffer, rows: usize) -> Result<GpuBuffer> {
        let out = GpuBuffer::alloc(rows * linear.out_features * 2)?;
        self.project_into(linear, x, &out, rows)?;
        Ok(out)
    }

    /// LayerNorm over the channels of `rows` rows of `x` into `out` (the two may alias).
    pub fn layer_norm(
        &self,
        x: &GpuBuffer,
        out: &GpuBuffer,
        affine: Option<&AffineNorm>,
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        let args = HalfLayerNormArgs {
            x: x.ptr(),
            weight: affine.map(|norm| norm.weight.ptr()),
            bias: affine.map(|norm| norm.bias.ptr()),
            out: out.ptr(),
            rows: rows as u32,
            dim: dim as u32,
            eps,
        };
        // SAFETY: callers size `x` and `out` for `rows` rows of `dim` values.
        unsafe { self.rt.ops.layernorm_f16(&self.rt.stream, &args)? };
        Ok(())
    }

    /// LayerNorm without affine over `rows` rows of `dim` F32 values of `x`, in place.
    pub fn layer_norm_f32(
        &self,
        x: &GpuBuffer,
        (rows, dim): (usize, usize),
        eps: f32,
    ) -> Result<()> {
        // SAFETY: callers size `x` for `rows` rows of `dim` F32 values.
        unsafe {
            self.rt.ops.fm_layernorm_f32(
                &self.rt.stream,
                x.ptr(),
                None,
                None,
                x.ptr(),
                rows as u32,
                dim as u32,
                eps,
            )?;
        }
        Ok(())
    }

    /// SiLU in place over the first `elems` values of `x`.
    pub fn silu(&self, x: &GpuBuffer, elems: usize) -> Result<()> {
        // SAFETY: callers size `x` for `elems` values.
        unsafe {
            self.rt
                .ops
                .silu_inplace_f16(&self.rt.stream, x.ptr(), elems as u64)?;
        }
        Ok(())
    }

    /// `acc += delta` over `elems` values.
    pub fn add(&self, acc: &GpuBuffer, delta: &GpuBuffer, elems: usize) -> Result<()> {
        // SAFETY: callers size both buffers for `elems` values.
        unsafe {
            self.rt
                .ops
                .add_inplace_f16(&self.rt.stream, acc.ptr(), delta.ptr(), elems as u64)?;
        }
        Ok(())
    }

    /// For each child, copies the channel group `groups[child]` of `src` into its
    /// row of `out`, each channel `repeat` times; `accumulate` adds instead.
    pub fn child_gather(
        &self,
        src: &GpuBuffer,
        groups: &ChildGroups,
        out: &GpuBuffer,
        (group_channels, repeat): (usize, usize),
        accumulate: bool,
    ) -> Result<()> {
        let args = SparseChildGatherArgs {
            src: src.ptr(),
            groups: groups.rows.ptr(),
            out: out.ptr(),
            rows: groups.count as u32,
            group_channels: group_channels as u32,
            repeat: repeat as u32,
            accumulate,
        };
        // SAFETY: `groups` indexes whole groups of `src`, and `out` holds one row of
        // `group_channels * repeat` values per entry of `groups`.
        unsafe {
            self.rt
                .ops
                .sparse_child_gather_f16(&self.rt.stream, &args)?
        };
        Ok(())
    }
}
