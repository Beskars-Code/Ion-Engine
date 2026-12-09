//! Native FP8 E4M3fn block-128 linear backend (`Fp8Blockwise`, M3):
//! vectorized warp GEMV for small decode batches and BF16 dequant + `cuBLASLt`
//! Tensor-Core GEMM for prefill (`tokens >= 16`).

use std::cell::OnceCell;
use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Module, Stream};

use super::{
    DEQUANT_SCRATCH_BYTES, DequantGemm, LinearBackend, LinearWeights, PREFILL_GEMM_MIN_TOKENS,
    WeightFormat,
};
use crate::error::Result;
use crate::images;

/// FP8 E4M3 with per-128x128 FP32 `weight_scale_inv` (HuggingFace FP8 checkpoints).
#[derive(Default)]
pub struct Fp8Blockwise {
    module: OnceCell<Module>,
    prefill: OnceCell<DequantGemm>,
}

impl Fp8Blockwise {
    pub fn new() -> Self {
        Self::default()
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
        if let Some(pg) = self.prefill.get() {
            return Some(pg);
        }
        let created = DequantGemm::new().ok()?;
        let _ = self.prefill.set(created);
        self.prefill.get()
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
            let deq = module.function(c"ion_fp8_block128_dequant_bf16")?;
            let mut out_bf16_p = pg.bf16_buf.device_ptr().0;
            let mut params = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut sc_p).cast::<c_void>(),
                (&raw mut out_bf16_p).cast::<c_void>(),
                (&raw mut n).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
            ];
            let total = (n as u64) * (k as u64);
            let cfg = LaunchConfig {
                grid: [total.div_ceil(256) as u32, 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            };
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
        if m == 8
            && (k, n) == (8192, 256)
            && let Some(pg) = self.prefill_gemm()
        {
            let down = module.function(c"ion_fp8_hc_down8")?;
            let reduce = module.function(c"ion_fp8_hc_down8_reduce")?;
            let mut partial = pg.bf16_buf.device_ptr().0;
            let mut project_args = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut sc_p).cast(),
                (&raw mut x_p).cast(),
                (&raw mut partial).cast(),
            ];
            let mut sum_args = [(&raw mut partial).cast::<c_void>(), (&raw mut y_p).cast()];
            // SAFETY: 64 groups of 8*256 FP32 partials fit in the existing
            // 32 MiB dequantization workspace. Both launches share the stream.
            unsafe {
                down.launch(
                    stream,
                    LaunchConfig {
                        grid: [256, 1, 1],
                        block: [128, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut project_args,
                )?;
                reduce.launch(
                    stream,
                    LaunchConfig {
                        grid: [8, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut sum_args,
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
}
