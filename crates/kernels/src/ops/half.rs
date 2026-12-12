//! Launch wrappers for `half.cu`: row operations on FP16 features `[rows, dim]`,
//! and a dense FP16 linear layer on `cuBLASLt`.

use std::ffi::c_void;

use ion_hal::{CublasLt, DevicePtr, Function, LaunchConfig, Stream};

use super::{KernelOps, reduction_block};
use crate::error::Result;

const BLOCK_1D: u32 = 256;

pub struct HalfLayerNormArgs {
    pub x: DevicePtr,
    /// `[dim]` FP16 each; `None` skips the affine step.
    pub weight: Option<DevicePtr>,
    pub bias: Option<DevicePtr>,
    /// May alias `x`.
    pub out: DevicePtr,
    pub rows: u32,
    pub dim: u32,
    pub eps: f32,
}

pub struct HalfLinearArgs {
    /// `[rows, in_features]` FP16.
    pub x: DevicePtr,
    /// `[out_features, in_features]` FP16.
    pub weight: DevicePtr,
    /// `[out_features]` FP16.
    pub bias: DevicePtr,
    /// `[rows, out_features]` FP16, must not alias `x`.
    pub out: DevicePtr,
    pub rows: usize,
    pub in_features: usize,
    pub out_features: usize,
}

impl KernelOps {
    /// Rounds `n` F32 values to FP16.
    ///
    /// # Safety
    /// `src` holds `n` F32 and `dst` `n` FP16 values until `stream` completes.
    pub unsafe fn f32_to_f16(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        n: u64,
    ) -> Result<()> {
        let (mut src, mut dst, mut count) = (src.0, dst.0, n);
        let mut params = [
            (&raw mut src).cast::<c_void>(),
            (&raw mut dst).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
        ];
        unsafe {
            launch_1d(
                &self.half.function(c"ion_f32_to_f16")?,
                stream,
                n,
                &mut params,
            )
        }
    }

    /// # Safety
    /// The buffers must hold the layouts named in [`HalfLayerNormArgs`] until `stream` completes.
    pub unsafe fn layernorm_f16(&self, stream: &Stream, args: &HalfLayerNormArgs) -> Result<()> {
        let func = self.half.function(c"ion_f16_layernorm")?;
        let (mut x, mut weight, mut bias, mut out) = (
            args.x.0,
            args.weight.map_or(0, |p| p.0),
            args.bias.map_or(0, |p| p.0),
            args.out.0,
        );
        let (mut rows, mut dim, mut eps) = (args.rows, args.dim, args.eps);
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut weight).cast::<c_void>(),
            (&raw mut bias).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut dim).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
        ];
        let block = reduction_block(args.dim);
        let cfg = LaunchConfig {
            grid: [args.rows, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: block * 2 * 4,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// SiLU in place.
    ///
    /// # Safety
    /// `x` holds `n` FP16 values until `stream` completes.
    pub unsafe fn silu_inplace_f16(&self, stream: &Stream, x: DevicePtr, n: u64) -> Result<()> {
        let (mut x, mut count) = (x.0, n);
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
        ];
        unsafe {
            launch_1d(
                &self.half.function(c"ion_f16_silu_inplace")?,
                stream,
                n,
                &mut params,
            )
        }
    }

    /// `acc += delta`.
    ///
    /// # Safety
    /// Both buffers hold `n` FP16 values until `stream` completes.
    pub unsafe fn add_inplace_f16(
        &self,
        stream: &Stream,
        acc: DevicePtr,
        delta: DevicePtr,
        n: u64,
    ) -> Result<()> {
        let (mut acc, mut delta, mut count) = (acc.0, delta.0, n);
        let mut params = [
            (&raw mut acc).cast::<c_void>(),
            (&raw mut delta).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
        ];
        unsafe {
            launch_1d(
                &self.half.function(c"ion_f16_add_inplace")?,
                stream,
                n,
                &mut params,
            )
        }
    }

    /// `x[row] = bias` over `rows` rows of `cols` FP16 values.
    ///
    /// # Safety
    /// `x` holds `[rows, cols]` and `bias` `[cols]` FP16 until `stream` completes.
    unsafe fn fill_rows_f16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        bias: DevicePtr,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let (mut x, mut bias) = (x.0, bias.0);
        let (mut n, mut cols) = ((rows * cols) as u64, cols as u32);
        let items = n;
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut bias).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
            (&raw mut cols).cast::<c_void>(),
        ];
        unsafe {
            launch_1d(
                &self.half.function(c"ion_f16_fill_rows")?,
                stream,
                items,
                &mut params,
            )
        }
    }

    /// `out[rows, out_features] = x @ W^T + bias` in FP16 with FP32 accumulation.
    /// The GEMM adds the bias before its one rounding to FP16.
    ///
    /// # Safety
    /// The buffers must hold the layouts named in [`HalfLinearArgs`] until `stream` completes.
    pub unsafe fn linear_f16(
        &self,
        stream: &Stream,
        cublas: &CublasLt,
        args: &HalfLinearArgs,
    ) -> Result<()> {
        unsafe {
            self.fill_rows_f16(stream, args.out, args.bias, args.rows, args.out_features)?;
            cublas.gemm_f16_tn(
                stream,
                args.out_features,
                args.rows,
                args.in_features,
                args.weight,
                args.x,
                args.out,
                1.0,
            )?;
        }
        Ok(())
    }
}

/// Launches `func` with one thread per item.
///
/// # Safety
/// `params` must match the kernel signature and stay valid until `stream` completes.
pub(super) unsafe fn launch_1d(
    func: &Function<'_>,
    stream: &Stream,
    items: u64,
    params: &mut [*mut c_void],
) -> Result<()> {
    if items == 0 {
        return Ok(());
    }
    let cfg = LaunchConfig {
        grid: [items.div_ceil(u64::from(BLOCK_1D)) as u32, 1, 1],
        block: [BLOCK_1D, 1, 1],
        shared_mem_bytes: 0,
    };
    unsafe { func.launch(stream, cfg, params)? };
    Ok(())
}
