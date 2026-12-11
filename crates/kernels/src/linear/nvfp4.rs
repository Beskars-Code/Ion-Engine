//! Native Blackwell NVFP4 (E2M1 + per-16 FP8 E4M3 scale + FP32 tensor scale)
//! linear backend (`Nvfp4Gemv`, M3):
//! - `tokens == 1`: specialized 8-warp shared-memory decode GEMV (`ion_nvfp4_gemv_m1`)
//! - `2..16` tokens: 4-token weight-reused warp GEMV (`ion_nvfp4_gemv`)

use std::cell::OnceCell;
use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Module, Stream};

use super::residual_fp4::ResidualFp4;
use super::{
    DEQUANT_SCRATCH_BYTES, DequantGemm, LinearBackend, LinearLayout, LinearWeights,
    PREFILL_GEMM_MIN_TOKENS, SharedDequantGemm, WeightFormat,
};
use crate::error::Result;
use crate::images;

/// NVFP4 W4A4/W4A16 linear backend targeting Blackwell (`sm_120a`/`sm_121a`)
/// with non-`a` fallback in the same fatbin.
#[derive(Default)]
pub struct Nvfp4Gemv {
    residual: Option<ResidualFp4>,
    module: OnceCell<Module>,
    prefill_module: OnceCell<Option<Module>>,
    prefill: SharedDequantGemm,
    direct_only: bool,
}

impl Nvfp4Gemv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_shared_dequant(prefill: SharedDequantGemm) -> Self {
        Self {
            prefill,
            ..Self::default()
        }
    }

    /// Prepare the target checkpoint's optional eight-row activation format before graph capture.
    pub fn with_residual_fp4(prefill: SharedDequantGemm) -> Result<Self> {
        Ok(Self {
            residual: Some(ResidualFp4::new()?),
            prefill,
            ..Self::default()
        })
    }

    /// Always use the weight-reused native GEMV, including for context batches.
    /// This mode keeps the drafter's resident footprint independent of prompt length.
    pub fn without_dequant_workspace() -> Self {
        Self {
            direct_only: true,
            ..Self::default()
        }
    }

    fn module(&self) -> Result<&Module> {
        if let Some(m) = self.module.get() {
            return Ok(m);
        }
        let loaded = images::load_embedded("quant_linear")?;
        let _ = self.module.set(loaded);
        Ok(self.module.get().expect("just initialized"))
    }

    fn prefill_gemm(&self) -> Option<&DequantGemm> {
        self.prefill.get_or_init()
    }

    unsafe fn try_fp4_prefill(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
        pg: &DequantGemm,
    ) -> Result<bool> {
        let m = tokens as u32;
        let n = weights.out_features as u32;
        let k = weights.in_features as u32;
        let w = weights.data;
        let ws = weights.scales.unwrap_or(DevicePtr(0));
        let tiled = weights.layout != LinearLayout::RowMajor;
        const PASSES: usize = 2;
        if tokens < 256
            || k < 2048
            || k % 64 != 0
            || n < 2048
            || n % 128 != 0
            || w.0 % 16 != 0
            || x.0 % 4 != 0
            || y.0 % 4 != 0
            || (tiled && ws.0 % 2 != 0)
            || (ws.0 == 0 && weights.layout != LinearLayout::Nvfp4TileInterleaved)
            || weights.tensor_scale != weights.tensor_scale_hi
        {
            return Ok(false);
        }
        let k_usize = weights.in_features;
        let out_features = weights.out_features;
        let row_values_bytes = tokens * k_usize / 2;
        let input_scales_bytes = tokens.next_multiple_of(128) * k_usize / 16;
        let weight_values_bytes = if tiled { out_features * k_usize / 2 } else { 0 };
        let weight_scales_bytes = out_features * k_usize / 16;
        let row_scale_bytes = (tokens * size_of::<f32>()).next_multiple_of(16);
        let scratch_bytes = weight_values_bytes
            + weight_scales_bytes
            + PASSES * (row_values_bytes + input_scales_bytes)
            + row_scale_bytes
            + tokens * out_features * size_of::<f32>();
        if scratch_bytes > pg.bf16_buf.bytes() {
            return Ok(false);
        }
        if self.prefill_module.get().is_none() {
            let _ = self
                .prefill_module
                .set(images::optional_arch_module("fp4_prefill")?);
        }
        let Some(Some(module)) = self.prefill_module.get() else {
            return Ok(false);
        };
        let scratch = pg.bf16_buf.device_ptr();
        let weight_values = if tiled { scratch } else { w };
        let weight_scales = scratch.offset(weight_values_bytes);
        let values = weight_scales.offset(weight_scales_bytes);
        let scales = values.offset(PASSES * row_values_bytes);
        let row_scales = scales.offset(PASSES * input_scales_bytes);
        let accum = row_scales.offset(row_scale_bytes);
        let tensor_scale = weights.tensor_scale;
        let scale_cols = k / 16;
        let mut pack = [
            (&raw const x.0).cast_mut().cast::<c_void>(),
            (&raw const values.0).cast_mut().cast(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw const m).cast_mut().cast(),
            (&raw const k).cast_mut().cast(),
        ];
        let mut finish = [
            (&raw const accum.0).cast_mut().cast::<c_void>(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw const tensor_scale).cast_mut().cast(),
            (&raw const y.0).cast_mut().cast(),
            (&raw const n).cast_mut().cast(),
        ];
        unsafe {
            if tiled {
                let mut repack = [
                    (&raw const w.0).cast_mut().cast::<c_void>(),
                    (&raw const ws.0).cast_mut().cast(),
                    (&raw const weight_values.0).cast_mut().cast(),
                    (&raw const weight_scales.0).cast_mut().cast(),
                    (&raw const k).cast_mut().cast(),
                ];
                module.function(c"ion_fp4_prefill_repack")?.launch(
                    stream,
                    LaunchConfig {
                        grid: [(k / 32).div_ceil(4), n / 16, 1],
                        block: [128, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut repack,
                )?;
            } else {
                let mut swizzle = [
                    (&raw const ws.0).cast_mut().cast::<c_void>(),
                    (&raw const weight_scales.0).cast_mut().cast(),
                    (&raw const n).cast_mut().cast(),
                    (&raw const scale_cols).cast_mut().cast(),
                ];
                module.function(c"ion_fp4_prefill_swizzle")?.launch(
                    stream,
                    LaunchConfig {
                        grid: [scale_cols.div_ceil(128), n, 1],
                        block: [128, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut swizzle,
                )?;
            }
            module.function(c"ion_fp4_prefill_pack")?.launch(
                stream,
                LaunchConfig {
                    grid: [m.next_multiple_of(128), 1, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut pack,
            )?;
            for pass in 0..PASSES {
                if !pg.cublas.try_gemm_nvfp4_tn(
                    stream,
                    out_features,
                    tokens,
                    k_usize,
                    weight_values,
                    values.offset(pass * row_values_bytes),
                    weight_scales,
                    scales.offset(pass * input_scales_bytes),
                    accum,
                    pass != 0,
                )? {
                    return Ok(false);
                }
            }
            module.function(c"ion_fp4_prefill_epilogue")?.launch(
                stream,
                LaunchConfig {
                    grid: [(n / 2).div_ceil(256), m, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut finish,
            )?;
        }
        Ok(true)
    }
}

impl LinearBackend for Nvfp4Gemv {
    fn name(&self) -> &'static str {
        "Nvfp4Gemv"
    }

    fn format(&self) -> WeightFormat {
        WeightFormat::Nvfp4
    }

    fn warmup(&self) -> Result<()> {
        let _ = self.module()?;
        Ok(())
    }

    unsafe fn forward(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        debug_assert_eq!(weights.format, WeightFormat::Nvfp4);
        let tiled = weights.layout != super::LinearLayout::RowMajor;
        if let Some(residual) = &self.residual
            && ResidualFp4::supports(weights, tokens)
        {
            return unsafe { residual.forward(stream, weights, x, y, tokens) };
        }
        let module = self.module()?;
        let (mut w_p, mut sc_p, mut t_scale, mut t_scale_hi, mut x_p, mut y_p) = (
            weights.data.0,
            weights.scales.map_or(0u64, |p| p.0),
            weights.tensor_scale,
            weights.tensor_scale_hi,
            x.0,
            y.0,
        );
        let (mut m, mut n, mut k) = (
            tokens as u32,
            weights.out_features as u32,
            weights.in_features as u32,
        );

        // 1. Batch-1 decode: specialized 8-warp shared-memory kernel.
        if tokens == 1 {
            let func = module.function(if tiled {
                c"ion_nvfp4_tile_gemv_m1"
            } else {
                c"ion_nvfp4_gemv_m1"
            })?;
            let mut params = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut sc_p).cast::<c_void>(),
                (&raw mut t_scale).cast::<c_void>(),
                (&raw mut t_scale_hi).cast::<c_void>(),
                (&raw mut x_p).cast::<c_void>(),
                (&raw mut y_p).cast::<c_void>(),
                (&raw mut n).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
            ];
            let shared_mem_bytes = if k <= 4096 { k * 2 } else { 0 };
            let cfg = LaunchConfig {
                grid: [n.div_ceil(8), 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes,
            };
            // SAFETY: caller provides device pointers sized for `weights` and `tokens`.
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }

        let bf16_bytes = weights
            .out_features
            .saturating_mul(weights.in_features)
            .saturating_mul(2);
        if !self.direct_only
            && tokens >= PREFILL_GEMM_MIN_TOKENS
            && (k & 1) == 0
            && bf16_bytes <= DEQUANT_SCRATCH_BYTES
            && let Some(pg) = self.prefill_gemm()
        {
            if self.prefill.fp4_prefill_enabled()
                && unsafe { self.try_fp4_prefill(stream, weights, x, y, tokens, pg)? }
            {
                return Ok(());
            }
            let (deq_name, cfg) = if tiled && n % 16 == 0 && k % 32 == 0 {
                let k_tiles = k >> 5;
                (
                    c"ion_nvfp4_tile_dequant_bf16_warp",
                    LaunchConfig {
                        grid: [k_tiles.div_ceil(4), n >> 4, 1],
                        block: [128, 1, 1],
                        shared_mem_bytes: 0,
                    },
                )
            } else if !tiled && k % 16 == 0 && (w_p & 7) == 0 {
                let k16 = k >> 4;
                let block = k16.next_power_of_two().clamp(32, 256);
                (
                    c"ion_nvfp4_dequant_bf16_vec16",
                    LaunchConfig {
                        grid: [k16.div_ceil(block), n, 1],
                        block: [block, 1, 1],
                        shared_mem_bytes: 0,
                    },
                )
            } else {
                let pairs = (n as u64) * ((k >> 1) as u64);
                (
                    if tiled {
                        c"ion_nvfp4_tile_dequant_bf16"
                    } else {
                        c"ion_nvfp4_dequant_bf16"
                    },
                    LaunchConfig {
                        grid: [pairs.div_ceil(256) as u32, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                )
            };
            let deq = module.function(deq_name)?;
            let mut out_bf16_p = pg.bf16_buf.device_ptr().0;
            // When one tensor scale covers the whole matrix, dequantize `fp4 * fp8_scale`
            // losslessly into BF16 (4 mantissa bits fit exactly in BF16's 7) and apply
            // full FP32 `tensor_scale` as cuBLASLt `alpha`.
            let uniform_scale = weights.tensor_scale == weights.tensor_scale_hi;
            let (mut deq_ts, mut deq_ts_hi, gemm_alpha) = if uniform_scale {
                (1.0f32, 1.0f32, weights.tensor_scale)
            } else {
                (weights.tensor_scale, weights.tensor_scale_hi, 1.0f32)
            };
            let mut params = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut sc_p).cast::<c_void>(),
                (&raw mut deq_ts).cast::<c_void>(),
                (&raw mut deq_ts_hi).cast::<c_void>(),
                (&raw mut out_bf16_p).cast::<c_void>(),
                (&raw mut n).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
            ];
            // SAFETY: `bf16_buf` holds at least `n * k * 2` bytes; all buffers stay live on `stream`.
            unsafe {
                deq.launch(stream, cfg, &mut params)?;
                pg.cublas.gemm_bf16_tn_scaled(
                    stream,
                    weights.out_features,
                    tokens,
                    weights.in_features,
                    pg.bf16_buf.device_ptr(),
                    x,
                    y,
                    gemm_alpha,
                )?;
            }
            return Ok(());
        }

        // 3. Small batches (2..16 tokens): 4-token weight-reused warp GEMV.
        // Very wide output matrices stream beyond L2. A single token tile avoids
        // rereading vocabulary weights during block drafting and verification.
        let wide_block = (7..=8).contains(&m) && n >= 65536;
        let (kernel, tile_rows) = if wide_block {
            (
                if tiled {
                    c"ion_nvfp4_tile_gemv_m8"
                } else {
                    c"ion_nvfp4_gemv_m8"
                },
                8,
            )
        } else {
            (
                if tiled {
                    c"ion_nvfp4_tile_gemv"
                } else {
                    c"ion_nvfp4_gemv"
                },
                4,
            )
        };
        let func = module.function(kernel)?;
        let mut params = [
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut sc_p).cast::<c_void>(),
            (&raw mut t_scale).cast::<c_void>(),
            (&raw mut t_scale_hi).cast::<c_void>(),
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut y_p).cast::<c_void>(),
            (&raw mut m).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
        ];
        // Tensor cores amortize the weight read across 5..=16 rows down to N>=128, K>=512
        // (covering QSA k/v_proj [512,2048], MoE shared.down [2048,512], and DFlash selector/kv).
        // For M=9..=16 (e.g. M=16 speculative trees), `nvfp4_mma16` reads every weight ONCE!
        if (5..=16).contains(&m) && n >= 128 && n % 16 == 0 && k >= 512 && k % 32 == 0 {
            let use_m16 = m > 8;
            let fn_name = match (use_m16, weights.layout) {
                (false, super::LinearLayout::RowMajor) => c"ion_nvfp4_mma8",
                (false, super::LinearLayout::Nvfp4TilePlanes) => c"ion_nvfp4_tile_mma_planes",
                (false, super::LinearLayout::Nvfp4TileInterleaved) => {
                    c"ion_nvfp4_tile_mma_interleaved"
                }
                (true, super::LinearLayout::RowMajor) => c"ion_nvfp4_mma16",
                (true, super::LinearLayout::Nvfp4TilePlanes) => c"ion_nvfp4_tile_mma16_planes",
                (true, super::LinearLayout::Nvfp4TileInterleaved) => {
                    c"ion_nvfp4_tile_mma16_interleaved"
                }
            };
            if let Ok(tensor_core) = module.function(fn_name) {
                let threads = if k < 1024 {
                    128
                } else if n >= 65536 {
                    256
                } else if n >= 4096 {
                    64
                } else {
                    512
                };
                let cfg = LaunchConfig {
                    grid: [n / 16, if use_m16 { 1 } else { m.div_ceil(8) }, 1],
                    block: [threads, 1, 1],
                    shared_mem_bytes: threads * if use_m16 { 8 } else { 4 } * 4,
                };
                unsafe {
                    tensor_core.launch(stream, cfg, &mut params)?;
                }
                return Ok(());
            }
        }
        let cfg = LaunchConfig {
            grid: [n.div_ceil(4), m.div_ceil(tile_rows), 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: caller provides device pointers sized for `weights` and `tokens`.
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    unsafe fn forward_pair(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        if let Some(residual) = &self.residual
            && w1.in_features == w2.in_features
            && ResidualFp4::supports(w1, tokens)
            && ResidualFp4::supports(w2, tokens)
        {
            return unsafe { residual.forward_pair(stream, w1, y1, w2, y2, x, tokens) };
        }
        unsafe {
            self.forward(stream, w1, x, y1, tokens)?;
            self.forward(stream, w2, x, y2, tokens)
        }
    }

    unsafe fn forward_triple(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        w3: &LinearWeights,
        y3: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        if let Some(residual) = &self.residual
            && w1.in_features == w2.in_features
            && w1.in_features == w3.in_features
            && ResidualFp4::supports(w1, tokens)
            && ResidualFp4::supports(w2, tokens)
            && ResidualFp4::supports(w3, tokens)
        {
            return unsafe { residual.forward_triple(stream, w1, y1, w2, y2, w3, y3, x, tokens) };
        }
        unsafe {
            self.forward_pair(stream, w1, y1, w2, y2, x, tokens)?;
            self.forward(stream, w3, x, y3, tokens)
        }
    }
}
