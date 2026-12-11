//! Native FP8 E4M3fn block-128 linear backend (`Fp8Blockwise`, M3):
//! vectorized warp GEMV for small decode batches and BF16 dequant + `cuBLASLt`
//! Tensor-Core GEMM for prefill (`tokens >= 16`).

use std::cell::OnceCell;
use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Module, Stream};

use super::{
    DEQUANT_SCRATCH_BYTES, DequantGemm, LinearBackend, LinearWeights, PREFILL_GEMM_MIN_TOKENS,
    SharedDequantGemm, WeightFormat,
};
use crate::error::Result;
use crate::images;

/// FP8 E4M3 with per-128x128 FP32 `weight_scale_inv` (HuggingFace FP8 checkpoints).
#[derive(Default)]
pub struct Fp8Blockwise {
    module: OnceCell<Module>,
    prefill: SharedDequantGemm,
}

impl Fp8Blockwise {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_shared_dequant(prefill: SharedDequantGemm) -> Self {
        Self {
            module: OnceCell::new(),
            prefill,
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

    /// Co-launches `M=16` FP8 Block-128 HyperConn `in_down` (`[256, 8192]`) alongside
    /// BF16 `block_inject` (`[4, 8192]`), using 16 split-K parts (256 KiB partials) and optional
    /// fused `silu(y_down * silu_scale_y1)`.
    ///
    /// # Safety
    /// All pointers must remain valid on `stream`; `w_down` is `[256, 8192]` `Fp8Block128`
    /// and `w_inject` is `[4, 8192]` `Bf16`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_hc_down16_bf16_pair(
        &self,
        stream: &Stream,
        w_down: &LinearWeights,
        y_down: DevicePtr,
        w_inject: &LinearWeights,
        y_inject: DevicePtr,
        x: DevicePtr,
        mut silu_scale_y1: f32,
    ) -> Result<bool> {
        let Some(pg) = self.prefill_gemm() else {
            return Ok(false);
        };
        let module = self.module()?;
        let pair = module.function(c"ion_fp8_hc_down16_pair")?;
        let reduce = module.function(c"ion_hc_down16_pair_reduce_p16")?;
        let (mut wd_p, mut sc_p, mut wi_p, mut x_p) = (
            w_down.data.0,
            w_down.scales.map_or(0u64, |p| p.0),
            w_inject.data.0,
            x.0,
        );
        let (mut partial_p, mut yd_p, mut yi_p) =
            (pg.bf16_buf.device_ptr().0, y_down.0, y_inject.0);
        let mut pair_args = [
            (&raw mut wd_p).cast::<c_void>(),
            (&raw mut sc_p).cast(),
            (&raw mut wi_p).cast(),
            (&raw mut x_p).cast(),
            (&raw mut partial_p).cast(),
        ];
        let mut red_args = [
            (&raw mut partial_p).cast::<c_void>(),
            (&raw mut yd_p).cast(),
            (&raw mut yi_p).cast(),
            (&raw mut silu_scale_y1).cast(),
        ];
        unsafe {
            pair.launch(
                stream,
                LaunchConfig {
                    grid: [272, 1, 1],
                    block: [32, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut pair_args,
            )?;
            reduce.launch(
                stream,
                LaunchConfig {
                    grid: [17, 1, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut red_args,
            )?;
        }
        Ok(true)
    }
}

impl LinearBackend for Fp8Blockwise {
    fn name(&self) -> &'static str {
        "Fp8Blockwise"
    }

    fn format(&self) -> WeightFormat {
        WeightFormat::Fp8Block128
    }

    fn warmup(&self) -> Result<()> {
        let _ = self.module()?;
        let _ = self.prefill_gemm();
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
        debug_assert_eq!(weights.format, WeightFormat::Fp8Block128);
        let module = self.module()?;
        let (mut w_p, mut sc_p, mut x_p, mut y_p) = (
            weights.data.0,
            weights.scales.map_or(0u64, |p| p.0),
            x.0,
            y.0,
        );
        let (mut m, mut n, mut k) = (
            tokens as u32,
            weights.out_features as u32,
            weights.in_features as u32,
        );

        let bf16_bytes = weights
            .out_features
            .saturating_mul(weights.in_features)
            .saturating_mul(2);
        if tokens >= PREFILL_GEMM_MIN_TOKENS
            && bf16_bytes <= DEQUANT_SCRATCH_BYTES
            && let Some(pg) = self.prefill_gemm()
        {
            let (deq_name, cfg) = if k % 8 == 0 && (w_p & 7) == 0 {
                let k8 = k >> 3;
                let block = k8.next_power_of_two().clamp(32, 256);
                (
                    c"ion_fp8_block128_dequant_bf16_vec8",
                    LaunchConfig {
                        grid: [k8.div_ceil(block), n, 1],
                        block: [block, 1, 1],
                        shared_mem_bytes: 0,
                    },
                )
            } else {
                let total = (n as u64) * (k as u64);
                (
                    c"ion_fp8_block128_dequant_bf16",
                    LaunchConfig {
                        grid: [total.div_ceil(256) as u32, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                )
            };
            let deq = module.function(deq_name)?;
            let mut out_bf16_p = pg.bf16_buf.device_ptr().0;
            let mut params = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut sc_p).cast::<c_void>(),
                (&raw mut out_bf16_p).cast::<c_void>(),
                (&raw mut n).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
            ];
            // SAFETY: `bf16_buf` holds at least `n * k * 2` bytes; all buffers stay live on `stream`.
            unsafe {
                deq.launch(stream, cfg, &mut params)?;
                pg.cublas.gemm_bf16_tn(
                    stream,
                    weights.out_features,
                    tokens,
                    weights.in_features,
                    pg.bf16_buf.device_ptr(),
                    x,
                    y,
                )?;
            }
            return Ok(());
        }

        // The rank-256 HyperConnections pair has two complementary shapes.
        // Split the long K projection across 128-column scale groups. The
        // reverse projection fits in one pass without intermediate storage.
        if (m == 8 || m == 16)
            && (k, n) == (8192, 256)
            && let Some(pg) = self.prefill_gemm()
        {
            let is_m16 = m == 16;
            let down = module.function(if is_m16 {
                c"ion_fp8_hc_down16"
            } else {
                c"ion_fp8_hc_down8"
            })?;
            let reduce = module.function(if is_m16 {
                c"ion_hc_down16_reduce_p16"
            } else {
                c"ion_fp8_hc_down8_reduce"
            })?;
            let mut partial = pg.bf16_buf.device_ptr().0;
            let mut project_args = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut sc_p).cast(),
                (&raw mut x_p).cast(),
                (&raw mut partial).cast(),
            ];
            let mut silu_scale = 0.0f32;
            let mut sum_args_m16 = [
                (&raw mut partial).cast::<c_void>(),
                (&raw mut y_p).cast(),
                (&raw mut silu_scale).cast(),
            ];
            let mut sum_args_m8 = [(&raw mut partial).cast::<c_void>(), (&raw mut y_p).cast()];
            // SAFETY: 16 parts of 16*256 FP32 partials (256 KiB) or 64 parts of 8*256 (512 KiB)
            // fit in the existing 32 MiB dequantization workspace. Both launches share the stream.
            unsafe {
                down.launch(
                    stream,
                    LaunchConfig {
                        grid: [256, 1, 1],
                        block: [if is_m16 { 32 } else { 128 }, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut project_args,
                )?;
                reduce.launch(
                    stream,
                    LaunchConfig {
                        grid: [if is_m16 { 16 } else { 8 }, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    if is_m16 {
                        &mut sum_args_m16[..]
                    } else {
                        &mut sum_args_m8[..]
                    },
                )?;
            }
            return Ok(());
        }
        if m == 8 && (k, n) == (256, 8192) {
            let up = module.function(c"ion_fp8_hc_up8")?;
            let mut params = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut sc_p).cast(),
                (&raw mut x_p).cast(),
                (&raw mut y_p).cast(),
            ];
            // SAFETY: four warps per CTA each write sixteen of the 8192 rows.
            unsafe {
                up.launch(
                    stream,
                    LaunchConfig {
                        grid: [128, 1, 1],
                        block: [128, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut params,
                )?;
            }
            return Ok(());
        }
        let func = module.function(c"ion_fp8_block128_gemv")?;
        let mut params = [
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut sc_p).cast::<c_void>(),
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut y_p).cast::<c_void>(),
            (&raw mut m).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(4), m.div_ceil(4), 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        // SAFETY: caller provides device pointers sized for `weights` and `tokens`.
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    unsafe fn try_forward_mixed_pair(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        x: DevicePtr,
        tokens: usize,
        silu_scale_y1: f32,
    ) -> Result<bool> {
        if tokens == 16
            && w1.format == WeightFormat::Fp8Block128
            && w2.format == WeightFormat::Bf16
            && (w1.in_features, w1.out_features) == (8192, 256)
            && (w2.in_features, w2.out_features) == (8192, 4)
        {
            return unsafe {
                self.forward_hc_down16_bf16_pair(stream, w1, y1, w2, y2, x, silu_scale_y1)
            };
        }
        Ok(false)
    }
}
