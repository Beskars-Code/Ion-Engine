//! Launch wrappers for `feature_map.cu`: F32 maps `[height * width, channels]`
//! for convolution networks (im2col, bias and activation, bilinear resize, row
//! layer norm, column mean, sigmoid gate), and dense attention over F32 rows.

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::half::launch_1d;
use super::{AttentionMaskMode, DenseSdpaArgs, KernelOps, reduction_block};
use crate::error::{KernelError, Result};

/// Threads of one attention block (one query row of one head).
const ATTENTION_BLOCK: u32 = 128;
/// Default dynamic shared memory limit of a launch.
const SHARED_BYTES: u32 = 48 << 10;

/// Activation applied after a bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    None = 0,
    Relu = 1,
    /// Exact GELU (erf).
    Gelu = 2,
    /// Tanh-approximated GELU.
    GeluTanh = 3,
}

/// Rows of a map at a row stride, the destination of a layer that writes one
/// slot of a wider map.
#[derive(Clone, Copy, Debug)]
pub struct MapRows {
    pub ptr: DevicePtr,
    pub rows: u32,
    pub cols: u32,
    pub ld: u32,
}

pub struct Im2colArgs {
    /// `[height * width, channels]`.
    pub x: DevicePtr,
    /// `[pix_count, k * k * channels]`.
    pub col: DevicePtr,
    pub height: u32,
    pub width: u32,
    pub channels: u32,
    pub k: u32,
    pub pix_offset: u32,
    pub pix_count: u32,
}

pub struct ResizeArgs {
    /// `[in_h * in_w, channels]`.
    pub src: DevicePtr,
    pub in_h: u32,
    pub in_w: u32,
    pub channels: u32,
    /// `out_h * out_w` rows of `channels` values at row stride `dst.ld`.
    pub dst: MapRows,
    pub out_h: u32,
    pub out_w: u32,
    pub accumulate: bool,
}

impl KernelOps {
    /// Row layer norm with optional affine weight and bias; `out` may alias `x`.
    ///
    /// # Safety
    /// `x` and `out` hold `[rows, dim]`, `weight` and `bias` `[dim]` F32 until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fm_layernorm_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: Option<DevicePtr>,
        bias: Option<DevicePtr>,
        out: DevicePtr,
        rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        let (mut x, mut out) = (x.0, out.0);
        let (mut weight, mut bias) = (weight.map_or(0, |p| p.0), bias.map_or(0, |p| p.0));
        let (mut rows_v, mut dim_v, mut eps) = (rows, dim, eps);
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut weight).cast::<c_void>(),
            (&raw mut bias).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut rows_v).cast::<c_void>(),
            (&raw mut dim_v).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
        ];
        let block = reduction_block(dim);
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: block * 4,
        };
        let func = self.feature_map.function(c"ion_fm_layernorm_f32")?;
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// `x = act(x + bias)` row by row; without `bias` only the activation runs.
    ///
    /// # Safety
    /// `x` holds the rows it names and `bias` `[x.cols]` F32 until `stream` completes.
    pub unsafe fn fm_bias_act_f32(
        &self,
        stream: &Stream,
        x: MapRows,
        bias: Option<DevicePtr>,
        act: Activation,
    ) -> Result<()> {
        let (mut ptr, mut bias) = (x.ptr.0, bias.map_or(0, |b| b.0));
        let (mut rows, mut cols, mut ld, mut act_v) = (x.rows, x.cols, x.ld, act as u32);
        let mut params = [
            (&raw mut ptr).cast::<c_void>(),
            (&raw mut bias).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut cols).cast::<c_void>(),
            (&raw mut ld).cast::<c_void>(),
            (&raw mut act_v).cast::<c_void>(),
        ];
        let items = u64::from(x.rows) * u64::from(x.cols);
        let func = self.feature_map.function(c"ion_fm_bias_act_f32")?;
        unsafe { launch_1d(&func, stream, items, &mut params) }
    }

    /// Columns of a stride 1, `k / 2` padded convolution for a run of output pixels.
    ///
    /// # Safety
    /// The buffers hold the layouts named in [`Im2colArgs`] until `stream` completes.
    pub unsafe fn fm_im2col_f32(&self, stream: &Stream, args: &Im2colArgs) -> Result<()> {
        let (mut x, mut col) = (args.x.0, args.col.0);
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
            (&raw mut col).cast::<c_void>(),
            (&raw mut height).cast::<c_void>(),
            (&raw mut width).cast::<c_void>(),
            (&raw mut channels).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
            (&raw mut offset).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
        ];
        let items = u64::from(args.pix_count) * u64::from(args.k * args.k * args.channels);
        let func = self.feature_map.function(c"ion_fm_im2col_f32")?;
        unsafe { launch_1d(&func, stream, items, &mut params) }
    }

    /// Bilinear resize with aligned corners into rows of a (possibly wider) map.
    ///
    /// # Safety
    /// The buffers hold the layouts named in [`ResizeArgs`] until `stream` completes.
    pub unsafe fn fm_resize_f32(&self, stream: &Stream, args: &ResizeArgs) -> Result<()> {
        let (mut src, mut dst) = (args.src.0, args.dst.ptr.0);
        let (mut in_h, mut in_w, mut channels) = (args.in_h, args.in_w, args.channels);
        let (mut out_h, mut out_w, mut ld, mut accumulate) = (
            args.out_h,
            args.out_w,
            args.dst.ld,
            u32::from(args.accumulate),
        );
        let mut params = [
            (&raw mut src).cast::<c_void>(),
            (&raw mut in_h).cast::<c_void>(),
            (&raw mut in_w).cast::<c_void>(),
            (&raw mut channels).cast::<c_void>(),
            (&raw mut dst).cast::<c_void>(),
            (&raw mut out_h).cast::<c_void>(),
            (&raw mut out_w).cast::<c_void>(),
            (&raw mut ld).cast::<c_void>(),
            (&raw mut accumulate).cast::<c_void>(),
        ];
        let items = u64::from(args.out_h) * u64::from(args.out_w) * u64::from(args.channels);
        let func = self.feature_map.function(c"ion_fm_resize_f32")?;
        unsafe { launch_1d(&func, stream, items, &mut params) }
    }

    /// Mean of every column of `[rows, cols]` into `[cols]`.
    ///
    /// # Safety
    /// `x` holds `[rows, cols]` and `out` `[cols]` F32 until `stream` completes.
    pub unsafe fn fm_column_mean_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let (mut x, mut out, mut rows_v, mut cols_v) = (x.0, out.0, rows, cols);
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut rows_v).cast::<c_void>(),
            (&raw mut cols_v).cast::<c_void>(),
        ];
        let block = reduction_block(rows);
        let cfg = LaunchConfig {
            grid: [cols, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: block * 4,
        };
        let func = self.feature_map.function(c"ion_fm_column_mean_f32")?;
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// `x[r, :] *= sigmoid(gate[r])`.
    ///
    /// # Safety
    /// `x` holds `[rows, cols]` and `gate` `[rows]` F32 until `stream` completes.
    pub unsafe fn fm_gate_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        gate: DevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let (mut x, mut gate, mut rows_v, mut cols_v) = (x.0, gate.0, rows, cols);
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut gate).cast::<c_void>(),
            (&raw mut rows_v).cast::<c_void>(),
            (&raw mut cols_v).cast::<c_void>(),
        ];
        let items = u64::from(rows) * u64::from(cols);
        let func = self.feature_map.function(c"ion_fm_gate_f32")?;
        unsafe { launch_1d(&func, stream, items, &mut params) }
    }

    /// Softmax attention in F32, every query attending to every key: the
    /// [`DenseSdpaArgs`] layout with F32 rows. Only bidirectional masks.
    ///
    /// # Safety
    /// Q/K/V/O buffers must hold the `DenseSdpaArgs` shapes in F32 until `stream` completes.
    pub unsafe fn fm_attention_f32(&self, stream: &Stream, args: &DenseSdpaArgs) -> Result<()> {
        if args.q_len == 0 || args.q_heads == 0 {
            return Ok(());
        }
        let shared_bytes = (args.head_dim + args.kv_len + ATTENTION_BLOCK) * 4;
        if !matches!(args.mask, AttentionMaskMode::Bidirectional)
            || shared_bytes > SHARED_BYTES
            || args.kv_heads == 0
        {
            return Err(KernelError::InvalidArgs(format!(
                "F32 attention takes bidirectional masks and up to {} keys, got {:?} over {} keys",
                SHARED_BYTES / 4 - args.head_dim - ATTENTION_BLOCK,
                args.mask,
                args.kv_len
            )));
        }
        let (mut q, mut k, mut v, mut out) = (args.q.0, args.k.0, args.v.0, args.out.0);
        let (mut kv_len, mut q_heads, mut kv_heads, mut head_dim, mut scale) = (
            args.kv_len,
            args.q_heads,
            args.kv_heads,
            args.head_dim,
            args.scale,
        );
        let mut params = [
            (&raw mut q).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
            (&raw mut v).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut kv_len).cast::<c_void>(),
            (&raw mut q_heads).cast::<c_void>(),
            (&raw mut kv_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut scale).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [args.q_len, args.q_heads, 1],
            block: [ATTENTION_BLOCK, 1, 1],
            shared_mem_bytes: shared_bytes,
        };
        let func = self.feature_map.function(c"ion_fm_attention_f32")?;
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
