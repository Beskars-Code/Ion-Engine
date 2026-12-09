//! BF16 linear backend: NVRTC autotuned GEMV winners (when configured for the
//! device and shape, F23), custom 4-token vectorized warp GEMV for small decode
//! batches (`tokens <= 4`, M2), and `cuBLASLt` (`CUBLAS_COMPUTE_32F`) for prefill.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;

use ion_hal::{CublasLt, DeviceProfile, DevicePtr, LaunchConfig, Module, Stream};

use super::{LinearBackend, LinearWeights, WeightFormat};
use crate::autotune::{AutotuneCache, compile_gemv_candidate};
use crate::error::Result;
use crate::images;

const DECODE_GEMV_MAX_TOKENS: usize = 4;
const SMALL_M_MAX_TOKENS: usize = 16;
const SMALL_M_MAX_N: u32 = 512;
const GEMV_BLOCK_THREADS: u32 = 128;

struct TunedVariant {
    block_threads: u32,
    module: Module,
}

/// BF16 linear backend combining NVRTC-tuned GEMV, custom decode GEMV, and cuBLASLt prefill GEMM.
#[derive(Default)]
pub struct Bf16CublasLt {
    cublas: OnceCell<CublasLt>,
    gemv_mod: OnceCell<Module>,
    /// Keyed by `(n, k)` for exact shape winners, plus `(0, k)` fallback per inner dim `k`.
    tuned: RefCell<HashMap<(u32, u32), TunedVariant>>,
}

impl Bf16CublasLt {
    pub fn new() -> Self {
        Self::default()
    }

    fn cublas(&self) -> Result<&CublasLt> {
        if let Some(handle) = self.cublas.get() {
            return Ok(handle);
        }
        let handle = CublasLt::new()?;
        let _ = self.cublas.set(handle);
        Ok(self.cublas.get().expect("just initialized"))
    }

    fn gemv_module(&self) -> Result<&Module> {
        if let Some(module) = self.gemv_mod.get() {
            return Ok(module);
        }
        let module = images::load_embedded("gemv")?;
        let _ = self.gemv_mod.set(module);
        Ok(self.gemv_mod.get().expect("just initialized"))
    }
}

impl LinearBackend for Bf16CublasLt {
    fn name(&self) -> &'static str {
        "Bf16Gemv+CublasLt"
    }

    fn format(&self) -> WeightFormat {
        WeightFormat::Bf16
    }

    fn warmup(&self) -> Result<()> {
        let _ = self.gemv_module();
        let _ = self.cublas();
        Ok(())
    }

    fn configure_autotune(&self, device: &DeviceProfile, cache: &AutotuneCache) {
        let mut map = self.tuned.borrow_mut();
        for entry in &cache.entries {
            if entry.kernel != "bf16_gemv" || entry.config.block_threads == 0 {
                continue;
            }
            let key = (entry.problem.n, entry.problem.k);
            if map.contains_key(&key) {
                continue;
            }
            if let Some(module) = compile_gemv_candidate(device, &entry.config, entry.problem.k) {
                map.insert(
                    key,
                    TunedVariant {
                        block_threads: entry.config.block_threads,
                        module,
                    },
                );
            }
        }
    }

    unsafe fn forward(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        debug_assert_eq!(weights.format, WeightFormat::Bf16);
        let (mut m, mut n, mut k) = (
            tokens as u32,
            weights.out_features as u32,
            weights.in_features as u32,
        );
        // 1. Batch-1 tuned NVRTC kernel when an autotune winner exists for `(n, k)`.
        if tokens == 1 {
            let tuned_map = self.tuned.borrow();
            if let Some(variant) = tuned_map.get(&(n, k)) {
                let func = variant.module.function(c"ion_bf16_gemv")?;
                let (mut w_p, mut x_p, mut y_p) = (weights.data.0, x.0, y.0);
                let warps = (variant.block_threads / 32).max(1);
                let mut params = [
                    (&raw mut w_p).cast::<c_void>(),
                    (&raw mut x_p).cast::<c_void>(),
                    (&raw mut y_p).cast::<c_void>(),
                    (&raw mut m).cast::<c_void>(),
                    (&raw mut n).cast::<c_void>(),
                    (&raw mut k).cast::<c_void>(),
                ];
                let cfg = LaunchConfig {
                    grid: [n.div_ceil(warps), 1, 1],
                    block: [variant.block_threads, 1, 1],
                    shared_mem_bytes: 0,
                };
                // SAFETY: caller provides device pointers sized to `weights` and `tokens`.
                unsafe { func.launch(stream, cfg, &mut params)? };
                return Ok(());
            }
        }

        // 2. Single-launch cooperative small-M BF16 GEMM for narrow decode/verification
        // projections (`M <= 16`, `N <= 512`, 16B-aligned K): avoids cuBLASLt split-K +
        // `splitKreduce_kernel` overhead across all models and GPUs.
        if (2..=SMALL_M_MAX_TOKENS).contains(&tokens)
            && n <= SMALL_M_MAX_N
            && k >= 64
            && k % 8 == 0
            && weights.data.0 % 16 == 0
            && x.0 % 16 == 0
            && let Ok(module) = self.gemv_module()
        {
            let func = module.function(c"ion_bf16_gemm_small_m")?;
            let (mut w_p, mut x_p, mut y_p) = (weights.data.0, x.0, y.0);
            let block_threads = if n <= 16 && k >= 4096 { 512 } else { 256 };
            let mut params = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut x_p).cast::<c_void>(),
                (&raw mut y_p).cast::<c_void>(),
                (&raw mut m).cast::<c_void>(),
                (&raw mut n).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
            ];
            let cfg = LaunchConfig {
                grid: [n, m.div_ceil(8), 1],
                block: [block_threads, 1, 1],
                shared_mem_bytes: 0,
            };
            // SAFETY: caller provides 16B-aligned BF16 buffers sized to `weights` and `tokens`.
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }

        // 3. Embedded 4-token register-reused warp GEMV for small decode batches.
        if tokens <= DECODE_GEMV_MAX_TOKENS
            && let Ok(module) = self.gemv_module()
        {
            let func = module.function(c"ion_bf16_gemv")?;
            let (mut w_p, mut x_p, mut y_p) = (weights.data.0, x.0, y.0);
            let warps_per_block = GEMV_BLOCK_THREADS / 32;
            let mut params = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut x_p).cast::<c_void>(),
                (&raw mut y_p).cast::<c_void>(),
                (&raw mut m).cast::<c_void>(),
                (&raw mut n).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
            ];
            let cfg = LaunchConfig {
                grid: [n.div_ceil(warps_per_block), m.div_ceil(4), 1],
                block: [GEMV_BLOCK_THREADS, 1, 1],
                shared_mem_bytes: 0,
            };
            // SAFETY: caller provides device pointers sized to `weights` and `tokens`.
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }

        // 3. cuBLASLt tensor-core GEMM for prefill.
        let handle = self.cublas()?;
        // SAFETY: caller provides device pointers sized to `weights` and `tokens`.
        unsafe {
            handle.gemm_bf16_tn(
                stream,
                weights.out_features,
                tokens,
                weights.in_features,
                weights.data,
                x,
                y,
            )?;
        }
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
        debug_assert_eq!(w1.format, WeightFormat::Bf16);
        debug_assert_eq!(w2.format, WeightFormat::Bf16);
        let (mut m, mut k) = (tokens as u32, w1.in_features as u32);
        let (mut n1, mut n2) = (w1.out_features as u32, w2.out_features as u32);
        let n_total = n1.saturating_add(n2);
        if (2..=SMALL_M_MAX_TOKENS).contains(&tokens)
            && w1.in_features == w2.in_features
            && n_total <= 768
            && k >= 64
            && k % 8 == 0
            && w1.data.0 % 16 == 0
            && w2.data.0 % 16 == 0
            && x.0 % 16 == 0
            && let Ok(module) = self.gemv_module()
        {
            let func = module.function(c"ion_bf16_gemm_small_m_pair")?;
            let (mut w1_p, mut y1_p, mut w2_p, mut y2_p, mut x_p) =
                (w1.data.0, y1.0, w2.data.0, y2.0, x.0);
            let block_threads = 256;
            let mut params = [
                (&raw mut w1_p).cast::<c_void>(),
                (&raw mut y1_p).cast::<c_void>(),
                (&raw mut n1).cast::<c_void>(),
                (&raw mut w2_p).cast::<c_void>(),
                (&raw mut y2_p).cast::<c_void>(),
                (&raw mut n2).cast::<c_void>(),
                (&raw mut x_p).cast::<c_void>(),
                (&raw mut m).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
            ];
            let cfg = LaunchConfig {
                grid: [n_total, m.div_ceil(8), 1],
                block: [block_threads, 1, 1],
                shared_mem_bytes: 0,
            };
            // SAFETY: caller provides 16B-aligned BF16 buffers sized to `w1`, `w2`, and `tokens`.
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }
        unsafe {
            self.forward(stream, w1, x, y1, tokens)?;
            self.forward(stream, w2, x, y2, tokens)
        }
    }
}
