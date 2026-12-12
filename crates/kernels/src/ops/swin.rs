//! Launch wrappers for `swin.cu`: shifted window attention and patch merging
//! on F32 token rows `[height * width, channels]`.

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::KernelOps;
use super::half::launch_1d;
use crate::error::Result;

/// Edge length of an attention window, fixed in the kernel.
pub const SWIN_WINDOW: u32 = 12;
/// Width of an attention head, fixed in the kernel.
pub const SWIN_HEAD_DIM: u32 = 32;

pub struct WindowAttentionArgs {
    /// `[height * width, 3 * heads * SWIN_HEAD_DIM]`: queries, keys, values.
    pub qkv: DevicePtr,
    /// `[3 * heads * SWIN_HEAD_DIM]`: what a padded token projects to.
    pub qkv_bias: DevicePtr,
    /// `[(2 * SWIN_WINDOW - 1)^2, heads]` relative position bias.
    pub table: DevicePtr,
    /// `[height * width, heads * SWIN_HEAD_DIM]`.
    pub out: DevicePtr,
    pub height: u32,
    pub width: u32,
    pub heads: u32,
    /// Zero, or the roll of a shifted block (below `SWIN_WINDOW`).
    pub shift: u32,
}

impl KernelOps {
    /// Window attention of one Swin block over the whole token grid.
    ///
    /// # Safety
    /// The buffers hold the layouts named in [`WindowAttentionArgs`] until `stream` completes.
    pub unsafe fn swin_window_attention_f32(
        &self,
        stream: &Stream,
        args: &WindowAttentionArgs,
    ) -> Result<()> {
        let windows = args.height.div_ceil(SWIN_WINDOW) * args.width.div_ceil(SWIN_WINDOW);
        let (mut qkv, mut bias, mut table, mut out) =
            (args.qkv.0, args.qkv_bias.0, args.table.0, args.out.0);
        let (mut height, mut width, mut heads, mut shift) =
            (args.height, args.width, args.heads, args.shift);
        let mut params = [
            (&raw mut qkv).cast::<c_void>(),
            (&raw mut bias).cast::<c_void>(),
            (&raw mut table).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut height).cast::<c_void>(),
            (&raw mut width).cast::<c_void>(),
            (&raw mut heads).cast::<c_void>(),
            (&raw mut shift).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [windows, args.heads, 1],
            block: [SWIN_WINDOW * SWIN_WINDOW, 1, 1],
            shared_mem_bytes: 0,
        };
        let func = self.swin.function(c"ion_swin_window_attention_f32")?;
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Gathers every 2x2 block of tokens into one row of `4 * channels`.
    ///
    /// # Safety
    /// `x` holds `[height * width, channels]` and `out` `[height * width / 4, 4 * channels]`
    /// F32 until `stream` completes; `height` and `width` are even.
    pub unsafe fn swin_patch_merge_f32(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        height: u32,
        width: u32,
        channels: u32,
    ) -> Result<()> {
        let (mut x, mut out) = (x.0, out.0);
        let (mut h, mut w, mut c) = (height, width, channels);
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut h).cast::<c_void>(),
            (&raw mut w).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
        ];
        let items = u64::from(height) * u64::from(width) * u64::from(channels);
        let func = self.swin.function(c"ion_swin_patch_merge_f32")?;
        unsafe { launch_1d(&func, stream, items, &mut params) }
    }
}
