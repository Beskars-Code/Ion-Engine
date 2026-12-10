//! Launch wrappers for `quant_media.cu` (row-chunked FP8/INT8/NVFP4 dequant,
//! Walsh-Hadamard `convrot`, channel scaling, and dtype conversions).

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::KernelOps;
use crate::error::Result;

const BLOCK_1D: u32 = 256;

impl KernelOps {
    /// Dequantizes `rows` rows of an FP8 E4M3 matrix (`[total_out, cols]`) starting
    /// at `row_offset` into BF16 (`[rows, cols]`).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the slice until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_tensorwise_dequant_rows(
        &self,
        stream: &Stream,
        w: DevicePtr,
        scale: f32,
        out: DevicePtr,
        row_offset: u32,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let func = self
            .quant_media
            .function(c"ion_fp8_tensorwise_dequant_rows_bf16")?;
        let (mut w_p, mut out_p) = (w.0, out.0);
        let (mut scale, mut row_offset, mut rows, mut cols) = (scale, row_offset, rows, cols);
        let mut params = [
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut scale).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut row_offset).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut cols).cast::<c_void>(),
        ];
        let total = (rows as u64) * (cols as u64);
        let src_addr = w.0.wrapping_add((row_offset as u64) * (cols as u64));
        let vec4 = cols % 4 == 0 && src_addr % 4 == 0 && out.0 % 8 == 0;
        let work_items = if vec4 { total / 4 } else { total };
        let cfg = LaunchConfig {
            grid: [work_items.div_ceil(BLOCK_1D as u64).max(1) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Dequantizes `rows` rows of a per-channel INT8 matrix (`w: I8`, `scales: F32[out]`)
    /// starting at `row_offset` into BF16.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the slice until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn int8_channelwise_dequant_rows(
        &self,
        stream: &Stream,
        w: DevicePtr,
        scales: DevicePtr,
        out: DevicePtr,
        row_offset: u32,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let func = self
            .quant_media
            .function(c"ion_int8_channelwise_dequant_rows_bf16")?;
        let (mut w_p, mut sc_p, mut out_p) = (w.0, scales.0, out.0);
        let (mut row_offset, mut rows, mut cols) = (row_offset, rows, cols);
        let mut params = [
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut sc_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut row_offset).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut cols).cast::<c_void>(),
        ];
        let total = (rows as u64) * (cols as u64);
        let src_addr = w.0.wrapping_add((row_offset as u64) * (cols as u64));
        let vec4 = cols % 4 == 0 && src_addr % 4 == 0 && out.0 % 8 == 0;
        let work_items = if vec4 { total / 4 } else { total };
        let cfg = LaunchConfig {
            grid: [work_items.div_ceil(BLOCK_1D as u64).max(1) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Dequantizes `rows` rows of a packed NVFP4 matrix (`w: U8[out, in/2]`,
    /// `scales: F8_E4M3[out, in/16]`) starting at `row_offset` into BF16.
    /// When `nibble_swap` is true, swaps high/low nibbles on GPU (ComfyUI NVFP4-AWQ).
    ///
    /// # Safety
    /// Device pointers must be 16-byte aligned and `cols` must be divisible by 16.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_dequant_rows(
        &self,
        stream: &Stream,
        w: DevicePtr,
        scales: DevicePtr,
        tensor_scale: f32,
        out: DevicePtr,
        row_offset: u32,
        rows: u32,
        cols: u32,
        nibble_swap: bool,
    ) -> Result<()> {
        let func = self
            .quant_media
            .function(c"ion_nvfp4_dequant_rows_bf16")?;
        let (mut w_p, mut sc_p, mut out_p) = (w.0, scales.0, out.0);
        let (mut ts, mut row_offset, mut rows, mut cols) = (tensor_scale, row_offset, rows, cols);
        let mut swap = u32::from(nibble_swap);
        let mut params = [
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut sc_p).cast::<c_void>(),
            (&raw mut ts).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut row_offset).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut cols).cast::<c_void>(),
            (&raw mut swap).cast::<c_void>(),
        ];
        let total_blocks = (rows as u64) * ((cols >> 4) as u64);
        let cfg = LaunchConfig {
            grid: [total_blocks.div_ceil(BLOCK_1D as u64).max(1) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Gathers token rows from an INT8 per-row quantized embedding table into BF16.
    ///
    /// # Safety
    /// Token IDs must be in bounds of `table` and `scales`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn int8_embed_gather(
        &self,
        stream: &Stream,
        table: DevicePtr,
        scales: DevicePtr,
        token_ids: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        hidden: u32,
    ) -> Result<()> {
        let func = self.quant_media.function(c"ion_int8_embed_gather_bf16")?;
        let (mut t_p, mut s_p, mut ids_p, mut out_p) = (table.0, scales.0, token_ids.0, out.0);
        let (mut tokens, mut hidden) = (tokens, hidden);
        let mut params = [
            (&raw mut t_p).cast::<c_void>(),
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut ids_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let total = (tokens as u64) * (hidden as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Multiplies (or divides when `invert = true`) each channel of `x[tokens, cols]`
    /// by `scale[cols]` (used for SmoothQuant `smooth_scale` and AWQ `pre_quant_scale`).
    ///
    /// # Safety
    /// Buffers must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn channel_scale_bf16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        scale: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        cols: u32,
        invert: bool,
    ) -> Result<()> {
        let func = self.quant_media.function(c"ion_channel_scale_bf16")?;
        let (mut x_p, mut s_p, mut out_p) = (x.0, scale.0, out.0);
        let (mut tokens, mut cols, mut inv) = (tokens, cols, u32::from(invert));
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut cols).cast::<c_void>(),
            (&raw mut inv).cast::<c_void>(),
        ];
        let total = (tokens as u64) * (cols as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Normalized 256-point Walsh-Hadamard transform along the last dimension (`int8_convrot`).
    ///
    /// # Safety
    /// `cols` must be divisible by 256 and `x`/`out` sized for `tokens * cols` BF16 elements.
    pub unsafe fn fwht_256_bf16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        cols: u32,
    ) -> Result<()> {
        let func = self.quant_media.function(c"ion_fwht_256_bf16")?;
        let (mut x_p, mut out_p) = (x.0, out.0);
        let mut num_blocks = tokens * (cols / 256);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut num_blocks).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [num_blocks, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// Buffers must hold `n` elements of their respective dtypes.
    pub unsafe fn f32_to_bf16(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        n: u64,
    ) -> Result<()> {
        unsafe { self.launch_cast(stream, c"ion_f32_to_bf16", src, dst, n) }
    }

    /// # Safety
    /// Buffers must hold `n` elements of their respective dtypes.
    pub unsafe fn bf16_to_f32(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        n: u64,
    ) -> Result<()> {
        unsafe { self.launch_cast(stream, c"ion_bf16_to_f32", src, dst, n) }
    }

    /// # Safety
    /// Buffers must hold `n` elements of their respective dtypes.
    pub unsafe fn fp16_to_bf16(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        n: u64,
    ) -> Result<()> {
        unsafe { self.launch_cast(stream, c"ion_fp16_to_bf16", src, dst, n) }
    }

    /// # Safety
    /// Buffers must hold `n` elements of their respective dtypes.
    pub unsafe fn fp16_to_f32(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        n: u64,
    ) -> Result<()> {
        unsafe { self.launch_cast(stream, c"ion_fp16_to_f32", src, dst, n) }
    }

    /// Computes dynamic tensorwise BF16 -> FP8 E4M3fn activation quantization on GPU
    /// with zero host sync, writing the FP8 tensor into `out_fp8` and its F32 scale into `scale_out`.
    ///
    /// # Safety
    /// `x` must hold `n` BF16 values, `out_fp8` `n` bytes, and `amax_scratch` / `scale_out` 4 bytes each.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn quantize_bf16_to_fp8_e4m3(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out_fp8: DevicePtr,
        amax_scratch: DevicePtr,
        scale_out: DevicePtr,
        n: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        unsafe {
            amax_scratch.zero_async(4, stream)?;
        }
        let amax_func = self.quant_media.function(c"ion_bf16_amax_f32")?;
        let (mut x_p, mut amax_p, mut n_val) = (x.0, amax_scratch.0, n);
        let mut amax_params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut amax_p).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let amax_blocks = n.div_ceil(1024).clamp(1, 256) as u32;
        let amax_cfg = LaunchConfig {
            grid: [amax_blocks, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { amax_func.launch(stream, amax_cfg, &mut amax_params)? };

        let quant_func = self
            .quant_media
            .function(c"ion_bf16_to_fp8_e4m3_tensorwise")?;
        let (mut out_p, mut sc_p) = (out_fp8.0, scale_out.0);
        let mut quant_params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut amax_p).cast::<c_void>(),
            (&raw mut sc_p).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let vec4 = n % 4 == 0 && x.0 % 8 == 0 && out_fp8.0 % 4 == 0;
        let work_items = if vec4 { n / 4 } else { n };
        let quant_cfg = LaunchConfig {
            grid: [work_items.div_ceil(BLOCK_1D as u64).max(1) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { quant_func.launch(stream, quant_cfg, &mut quant_params)? };
        Ok(())
    }

    unsafe fn launch_cast(
        &self,
        stream: &Stream,
        symbol: &std::ffi::CStr,
        src: DevicePtr,
        dst: DevicePtr,
        n: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let func = self.quant_media.function(symbol)?;
        let (mut s_p, mut d_p, mut n_val) = (src.0, dst.0, n);
        let mut params = [
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut d_p).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
