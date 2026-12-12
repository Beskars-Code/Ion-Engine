//! Kernel handles every `BLIP-3D` component runs on, with the launches its
//! flow transformers share.

use ion_hal::Stream;
use ion_kernels::KernelOps;
use ion_kernels::linear::{MediaLinearRunner, MediaLinearWeight};

use crate::error::Result;
use crate::media::streaming::GpuBuffer;

pub struct Blip3dRuntime {
    pub stream: Stream,
    pub ops: KernelOps,
    pub linear: MediaLinearRunner,
}

impl Blip3dRuntime {
    pub fn new() -> Result<Self> {
        Ok(Self {
            stream: Stream::new()?,
            ops: KernelOps::load()?,
            linear: MediaLinearRunner::new()?,
        })
    }

    /// `y[tokens, out] = x[tokens, in] @ W^T + bias` in BF16.
    pub fn project(
        &self,
        weight: &MediaLinearWeight,
        x: &GpuBuffer,
        y: &GpuBuffer,
        tokens: usize,
    ) -> Result<()> {
        // SAFETY: callers size `x` and `y` for `tokens` rows of the weight's widths,
        // and both outlive the next stream sync.
        unsafe {
            self.linear.forward(
                &self.ops,
                &self.stream,
                weight,
                x.ptr(),
                y.ptr(),
                tokens,
                &[],
            )?;
        }
        Ok(())
    }

    /// `acc += delta` over `elems` BF16 values.
    pub fn add_rows(&self, acc: &GpuBuffer, delta: &GpuBuffer, elems: usize) -> Result<()> {
        // SAFETY: both buffers hold at least `elems` BF16 values.
        unsafe {
            self.ops
                .add_inplace(&self.stream, acc.ptr(), delta.ptr(), elems as u32)?;
        }
        Ok(())
    }

    /// Tanh-approximated GELU in place over `elems` BF16 values.
    pub fn gelu(&self, x: &GpuBuffer, elems: usize) -> Result<()> {
        // SAFETY: `x` holds at least `elems` BF16 values.
        unsafe {
            self.ops
                .gelu_tanh_inplace_bf16(&self.stream, x.ptr(), elems as u64)?;
        }
        Ok(())
    }

    /// `count` standard-normal values, reproducible for a `seed`.
    pub fn gaussian_noise(&self, count: usize, seed: u64) -> Result<Vec<f32>> {
        let noise = GpuBuffer::alloc(count * 4)?;
        // SAFETY: `noise` holds `count` F32 values and outlives the sync below.
        unsafe {
            self.ops
                .philox_randn_f32(&self.stream, noise.ptr(), count as u64, seed)?;
        }
        self.stream.synchronize()?;
        noise.read_f32(count)
    }
}
