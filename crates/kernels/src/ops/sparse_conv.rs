//! Launch wrappers for `sparse_conv.cu`: the neighbor map of a set of voxels, a
//! 3x3x3 submanifold convolution over it, and the child gather that subdivides
//! voxels.
//!
//! Features are FP16. The convolution gathers the 27 neighbor rows of a chunk of
//! voxels into one `[rows, 27 * cin]` matrix and runs a single GEMM against the
//! weight `[cout, 27 * cin]`, so every output is one FP32-accumulated sum.

use std::ffi::c_void;

use ion_hal::{CublasLt, DevicePtr, Stream};

use super::KernelOps;
use super::half::{HalfLinearArgs, launch_1d};
use crate::error::{KernelError, Result};

/// Taps of a 3x3x3 kernel. Tap `k0 * 9 + k1 * 3 + k2` reads the voxel at
/// `(x + k0 - 1, y + k1 - 1, z + k2 - 1)`.
pub const SPARSE_CONV_TAPS: usize = 27;

/// FP16 values one gather thread copies (`SPAN` in the kernel source).
const GATHER_SPAN: u64 = 8;

pub struct SparseNeighborArgs {
    /// `[rows, 3]` u32 voxel coordinates, each below `resolution`.
    pub coords: DevicePtr,
    /// Scratch of `resolution^3` u32.
    pub grid: DevicePtr,
    /// Output `[rows, 27]` u32; `u32::MAX` marks a missing neighbor.
    pub neighbors: DevicePtr,
    pub rows: u32,
    pub resolution: u32,
}

pub struct SparseConvArgs {
    /// `[rows, cin]` FP16.
    pub x: DevicePtr,
    /// `[rows, 27]` u32 from [`KernelOps::sparse_neighbor_map`].
    pub neighbors: DevicePtr,
    /// `[cout, 27, cin]` FP16.
    pub weight: DevicePtr,
    /// `[cout]` FP16.
    pub bias: DevicePtr,
    /// `[rows, cout]` FP16, must not alias `x`.
    pub out: DevicePtr,
    /// Scratch for the gathered rows of one chunk; its size sets the chunk length.
    pub gather: DevicePtr,
    pub gather_bytes: usize,
    pub rows: usize,
    pub cin: usize,
    pub cout: usize,
}

pub struct SparseChildGatherArgs {
    /// `[groups, group_channels]` FP16.
    pub src: DevicePtr,
    /// `[rows]` u32: the group each output row reads.
    pub groups: DevicePtr,
    /// `[rows, group_channels * repeat]` FP16.
    pub out: DevicePtr,
    pub rows: u32,
    pub group_channels: u32,
    /// Each source channel fills this many consecutive output channels.
    pub repeat: u32,
    /// Adds to `out` instead of overwriting it.
    pub accumulate: bool,
}

impl KernelOps {
    /// Builds the neighbor map of a voxel set through a dense lookup grid.
    ///
    /// # Safety
    /// The buffers must hold the layouts named in [`SparseNeighborArgs`] until `stream` completes.
    pub unsafe fn sparse_neighbor_map(
        &self,
        stream: &Stream,
        args: &SparseNeighborArgs,
    ) -> Result<()> {
        let (mut coords, mut grid, mut neighbors) = (args.coords.0, args.grid.0, args.neighbors.0);
        let (mut rows, mut res) = (args.rows, args.resolution);
        let mut cells = u64::from(res).pow(3);
        let mut clear = [
            (&raw mut grid).cast::<c_void>(),
            (&raw mut cells).cast::<c_void>(),
        ];
        let mut scatter = [
            (&raw mut coords).cast::<c_void>(),
            (&raw mut grid).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut res).cast::<c_void>(),
        ];
        let mut lookup = [
            (&raw mut coords).cast::<c_void>(),
            (&raw mut grid).cast::<c_void>(),
            (&raw mut neighbors).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut res).cast::<c_void>(),
        ];
        let module = &self.sparse_conv;
        let taps = u64::from(args.rows) * SPARSE_CONV_TAPS as u64;
        unsafe {
            launch_1d(
                &module.function(c"ion_sparse_grid_clear")?,
                stream,
                cells,
                &mut clear,
            )?;
            launch_1d(
                &module.function(c"ion_sparse_grid_scatter")?,
                stream,
                u64::from(args.rows),
                &mut scatter,
            )?;
            launch_1d(
                &module.function(c"ion_sparse_neighbor_map")?,
                stream,
                taps,
                &mut lookup,
            )
        }
    }

    /// `out[i] = bias + sum over taps of W[:, tap, :] . x[neighbor(i, tap)]`; missing
    /// neighbors contribute nothing.
    ///
    /// # Safety
    /// The buffers must hold the layouts named in [`SparseConvArgs`] until `stream` completes.
    pub unsafe fn sparse_conv3_f16(
        &self,
        stream: &Stream,
        cublas: &CublasLt,
        args: &SparseConvArgs,
    ) -> Result<()> {
        let fan_in = SPARSE_CONV_TAPS * args.cin;
        let chunk_rows = args.gather_bytes / (fan_in * 2).max(1);
        if chunk_rows == 0 || args.cout == 0 {
            return Err(KernelError::InvalidArgs(format!(
                "sparse conv {}x{}: a {} byte gather scratch holds no row",
                args.cout, args.cin, args.gather_bytes
            )));
        }
        let gather = self.sparse_conv.function(c"ion_sparse_gather_taps_f16")?;
        let spans = (args.cin as u64).div_ceil(GATHER_SPAN);
        let mut first = 0;
        while first < args.rows {
            let rows = (args.rows - first).min(chunk_rows);
            let (mut x, mut scratch) = (args.x.0, args.gather.0);
            let mut neighbors = args.neighbors.offset(first * SPARSE_CONV_TAPS * 4).0;
            let (mut n, mut cin) = (rows as u32, args.cin as u32);
            let mut params = [
                (&raw mut x).cast::<c_void>(),
                (&raw mut neighbors).cast::<c_void>(),
                (&raw mut scratch).cast::<c_void>(),
                (&raw mut n).cast::<c_void>(),
                (&raw mut cin).cast::<c_void>(),
            ];
            let threads = rows as u64 * SPARSE_CONV_TAPS as u64 * spans;
            let linear = HalfLinearArgs {
                x: args.gather,
                weight: args.weight,
                bias: args.bias,
                out: args.out.offset(first * args.cout * 2),
                rows,
                in_features: fan_in,
                out_features: args.cout,
            };
            unsafe {
                launch_1d(&gather, stream, threads, &mut params)?;
                self.linear_f16(stream, cublas, &linear)?;
            }
            first += rows;
        }
        Ok(())
    }

    /// Copies, for each output row, one group of source channels (see
    /// [`SparseChildGatherArgs`]).
    ///
    /// # Safety
    /// The buffers must hold the layouts named in [`SparseChildGatherArgs`] until `stream` completes.
    pub unsafe fn sparse_child_gather_f16(
        &self,
        stream: &Stream,
        args: &SparseChildGatherArgs,
    ) -> Result<()> {
        let func = self.sparse_conv.function(c"ion_sparse_child_gather_f16")?;
        let (mut src, mut groups, mut out) = (args.src.0, args.groups.0, args.out.0);
        let (mut rows, mut channels, mut repeat, mut accumulate) = (
            args.rows,
            args.group_channels,
            args.repeat,
            u32::from(args.accumulate),
        );
        let mut params = [
            (&raw mut src).cast::<c_void>(),
            (&raw mut groups).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut channels).cast::<c_void>(),
            (&raw mut repeat).cast::<c_void>(),
            (&raw mut accumulate).cast::<c_void>(),
        ];
        let values = u64::from(args.rows) * u64::from(args.group_channels) * u64::from(args.repeat);
        unsafe { launch_1d(&func, stream, values, &mut params) }
    }
}
