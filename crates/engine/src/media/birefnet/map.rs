//! Feature maps on the GPU and the kernel handles one pass runs them on.

use ion_hal::{CublasLt, DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::ops::{Activation, MapRows, ResizeArgs};

use crate::error::Result;
use crate::media::streaming::GpuBuffer;

/// Floats of the column buffer the convolutions share, which bounds the VRAM
/// one convolution takes: larger ones run over pixel chunks.
const COLUMN_FLOATS: usize = 32 << 20;

/// Kernel handles of one pass and the column scratch of its convolutions.
pub struct Gpu<'a> {
    pub ops: &'a KernelOps,
    pub cublas: &'a CublasLt,
    pub stream: &'a Stream,
    pub columns: GpuBuffer,
}

impl<'a> Gpu<'a> {
    pub fn new(ops: &'a KernelOps, cublas: &'a CublasLt, stream: &'a Stream) -> Result<Self> {
        Ok(Self {
            ops,
            cublas,
            stream,
            columns: GpuBuffer::alloc(COLUMN_FLOATS * 4)?,
        })
    }

    /// Pixels whose columns of `row_len` values fit the column buffer at once.
    pub fn column_pixels(&self, row_len: usize) -> usize {
        (COLUMN_FLOATS / row_len).max(1)
    }

    /// `out = x @ w^T`, or `out += x @ w^T` with `accumulate`, where `x` holds
    /// `out.rows` rows of `in_features` and `w` is `[out.cols, in_features]`.
    pub fn gemm(
        &self,
        w: DevicePtr,
        in_features: usize,
        x: DevicePtr,
        out: MapRows,
        accumulate: bool,
    ) -> Result<()> {
        let beta = if accumulate { 1.0 } else { 0.0 };
        // SAFETY: callers size `w`, `x` and `out` as documented; all outlive the stream sync.
        unsafe {
            self.cublas.gemm_f32_tn(
                self.stream,
                out.cols as usize,
                out.rows as usize,
                in_features,
                w,
                x,
                out.ptr,
                out.ld as usize,
                beta,
            )?;
        }
        Ok(())
    }

    /// `out = act(out + bias)`.
    pub fn bias_act(&self, out: MapRows, bias: Option<DevicePtr>, act: Activation) -> Result<()> {
        if bias.is_none() && act == Activation::None {
            return Ok(());
        }
        // SAFETY: `out` names rows of a live map and `bias` holds `out.cols` values.
        unsafe { self.ops.fm_bias_act_f32(self.stream, out, bias, act)? };
        Ok(())
    }

    /// Bilinear resize with aligned corners of `src` to the size of `dst`'s
    /// map, written into (or with `accumulate` added to) `dst`.
    pub fn resize(&self, src: &Map, dst: Slot, accumulate: bool) -> Result<()> {
        let args = ResizeArgs {
            src: src.ptr(),
            in_h: src.height as u32,
            in_w: src.width as u32,
            channels: src.channels as u32,
            dst: dst.rows(),
            out_h: dst.map.height as u32,
            out_w: dst.map.width as u32,
            accumulate,
        };
        // SAFETY: both maps are live and `dst` has `src.channels` channels.
        unsafe { self.ops.fm_resize_f32(self.stream, &args)? };
        Ok(())
    }
}

/// A feature map: `[height * width, channels]` F32, pixel-major.
pub struct Map {
    buf: GpuBuffer,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
}

impl Map {
    pub fn alloc(height: usize, width: usize, channels: usize) -> Result<Self> {
        Ok(Self {
            buf: GpuBuffer::alloc(height * width * channels * 4)?,
            height,
            width,
            channels,
        })
    }

    pub fn upload(height: usize, width: usize, channels: usize, values: &[f32]) -> Result<Self> {
        Ok(Self {
            buf: GpuBuffer::from_f32(values)?,
            height,
            width,
            channels,
        })
    }

    pub fn pixels(&self) -> usize {
        self.height * self.width
    }

    pub fn ptr(&self) -> DevicePtr {
        self.buf.ptr()
    }

    pub fn all(&self) -> Slot<'_> {
        self.slot(0, self.channels)
    }

    /// Channels `[offset, offset + channels)` of every pixel.
    pub fn slot(&self, offset: usize, channels: usize) -> Slot<'_> {
        Slot {
            map: self,
            offset,
            channels,
        }
    }

    pub fn read(&self, stream: &Stream) -> Result<Vec<f32>> {
        stream.synchronize()?;
        self.buf.read_f32(self.pixels() * self.channels)
    }
}

/// Some channels of a map: where a layer writes its output.
#[derive(Clone, Copy)]
pub struct Slot<'a> {
    pub map: &'a Map,
    pub offset: usize,
    pub channels: usize,
}

impl Slot<'_> {
    pub fn rows(&self) -> MapRows {
        MapRows {
            ptr: self.map.ptr().offset(self.offset * 4),
            rows: self.map.pixels() as u32,
            cols: self.channels as u32,
            ld: self.map.channels as u32,
        }
    }
}
