//! Launch wrapper for `deform_conv.cu`: the columns of a modulated deformable
//! convolution (DCNv2), multiplied by its weights in a GEMM afterwards.

use std::ffi::c_void;

use ion_hal::{DevicePtr, Stream};

use super::KernelOps;
use super::half::launch_1d;
use crate::error::Result;

pub struct DeformIm2colArgs {
    /// `[height * width, channels]` F32.
    pub x: DevicePtr,
    /// `[height * width, 3 * k * k]` F32: every tap's `(dy, dx)` offset, then
    /// every tap's modulator logit.
    pub offset_mask: DevicePtr,
    /// `[pix_count, k * k * channels]` F32, tap-major like `fm_im2col_f32`.
    pub col: DevicePtr,
    pub height: u32,
    pub width: u32,
    pub channels: u32,
    pub k: u32,
    pub pix_offset: u32,
    pub pix_count: u32,
}

impl KernelOps {
    /// Samples the deformable columns of a run of output pixels, each scaled
    /// by its tap's `2 * sigmoid` modulator.
    ///
    /// # Safety
    /// The buffers hold the layouts named in [`DeformIm2colArgs`] until `stream` completes.
    pub unsafe fn deform_im2col_f32(&self, stream: &Stream, args: &DeformIm2colArgs) -> Result<()> {
        let (mut x, mut om, mut col) = (args.x.0, args.offset_mask.0, args.col.0);
        let (mut height, mut width, mut channels, mut k, mut offset, mut count) = (
            args.height,
            args.width,
            args.channels,
            args.k,
            args.pix_offset,
            args.pix_count,
        );
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut om).cast::<c_void>(),
            (&raw mut col).cast::<c_void>(),
            (&raw mut height).cast::<c_void>(),
            (&raw mut width).cast::<c_void>(),
            (&raw mut channels).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
            (&raw mut offset).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
        ];
        let items = u64::from(args.pix_count) * u64::from(args.k * args.k * args.channels);
        let func = self.deform_conv.function(c"ion_deform_im2col_f32")?;
        unsafe { launch_1d(&func, stream, items, &mut params) }
    }
}
