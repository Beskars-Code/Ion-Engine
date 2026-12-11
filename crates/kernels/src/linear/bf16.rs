use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;

use ion_hal::{
    CublasLt, DeviceProfile, DevicePtr, DiscreteVramArena, LaunchConfig, MemoryBackend, Module,
    Region, Stream,
};

use super::{LinearBackend, LinearWeights, WeightFormat};
use crate::autotune::{AutotuneCache, compile_gemv_candidate};
use crate::error::Result;
use crate::images;

const DECODE_GEMV_MAX_TOKENS: usize = 4;
const SMALL_M_MAX_TOKENS: usize = 16;
const SMALL_M_MAX_N: u32 = 512;
const GEMV_BLOCK_THREADS: u32 = 128;
const SPLITK_MAX_TILES: u32 = 128;
const SPLITK_MAX_SPLITS: usize = 16;
const SPLITK_BUF_BYTES: usize =
    SPLITK_MAX_TILES as usize * SPLITK_MAX_SPLITS * 128 * size_of::<f32>();
const SPLITK_CNT_BYTES: usize = SPLITK_MAX_TILES as usize * size_of::<u32>();

struct SplitKScratch {
    _arena: DiscreteVramArena,
    accum: Region,
    counts: Region,
}

impl SplitKScratch {
    fn new() -> Result<Self> {
        let total = SPLITK_BUF_BYTES + SPLITK_CNT_BYTES + 512;
        let mut arena = DiscreteVramArena::new(total)?;
        let accum = arena.reserve(SPLITK_BUF_BYTES, 256)?;
        let counts = arena.reserve(SPLITK_CNT_BYTES, 256)?;
        accum.write_from_host(&vec![0u8; SPLITK_BUF_BYTES])?;
        counts.write_from_host(&vec![0u8; SPLITK_CNT_BYTES])?;
        Ok(Self {
            _arena: arena,
            accum,
            counts,
        })
    }
}

struct TunedVariant {
    block_threads: u32,
    module: Module,
}

#[derive(Default)]
pub struct Bf16CublasLt {
    cublas: OnceCell<CublasLt>,
    gemv_mod: OnceCell<Module>,
    splitk: OnceCell<SplitKScratch>,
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

    fn splitk_scratch(&self) -> Result<&SplitKScratch> {
        if let Some(s) = self.splitk.get() {
            return Ok(s);
        }
        let created = SplitKScratch::new()?;
        let _ = self.splitk.set(created);
        Ok(self.splitk.get().expect("just initialized"))
    }
}

fn choose_bf16_mma_split_k(n_tiles: u32, k: u32) -> u32 {
    let max_split = (k / 256).clamp(1, 16);
    252u32.div_ceil(n_tiles.max(1)).clamp(1, max_split)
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
        let _ = self.splitk_scratch();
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
                unsafe { func.launch(stream, cfg, &mut params)? };
                return Ok(());
            }
        }

        if (2..=SMALL_M_MAX_TOKENS).contains(&tokens)
            && n <= SMALL_M_MAX_N
            && k >= 64
            && k % 8 == 0
            && weights.data.0 % 16 == 0
            && x.0 % 16 == 0
            && let Ok(module) = self.gemv_module()
        {
            let n_tiles = n.div_ceil(8);
            if tokens >= 5
                && k % 32 == 0
                && n_tiles <= SPLITK_MAX_TILES
                && let Ok(scratch) = self.splitk_scratch()
            {
                let func = module.function(c"ion_bf16_mma16")?;
                let mut split_k = choose_bf16_mma_split_k(n_tiles, k);
                let (mut w_p, mut x_p, mut y_p) = (weights.data.0, x.0, y.0);
                let (mut buf_p, mut cnt_p) =
                    (scratch.accum.device_ptr().0, scratch.counts.device_ptr().0);
                let mut params = [
                    (&raw mut w_p).cast::<c_void>(),
                    (&raw mut x_p).cast::<c_void>(),
                    (&raw mut y_p).cast::<c_void>(),
                    (&raw mut m).cast::<c_void>(),
                    (&raw mut n).cast::<c_void>(),
                    (&raw mut k).cast::<c_void>(),
                    (&raw mut split_k).cast::<c_void>(),
                    (&raw mut buf_p).cast::<c_void>(),
                    (&raw mut cnt_p).cast::<c_void>(),
                ];
                let cfg = LaunchConfig {
                    grid: [n_tiles, split_k, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                };
                unsafe { func.launch(stream, cfg, &mut params)? };
                return Ok(());
            }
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
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }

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
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }

        let handle = self.cublas()?;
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

    unsafe fn try_forward_with_gdn_conv(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        conv: &crate::ops::GdnConvArgs,
        ancestors: DevicePtr,
    ) -> Result<bool> {
        if conv.tokens != 16
            || conv.conv_k != 4
            || weights.in_features != 2048
            || weights.out_features != 64
            || weights.data.0 % 16 != 0
            || x.0 % 16 != 0
        {
            return Ok(false);
        }
        let (Ok(module), Ok(scratch)) = (self.gemv_module(), self.splitk_scratch()) else {
            return Ok(false);
        };
        let partial = scratch.accum.device_ptr();
        let counts = scratch.counts.device_ptr();
        let mut params = [
            (&raw const weights.data.0).cast_mut().cast::<c_void>(),
            (&raw const x.0).cast_mut().cast(),
            (&raw const y.0).cast_mut().cast(),
            (&raw const partial.0).cast_mut().cast(),
            (&raw const counts.0).cast_mut().cast(),
            (&raw const conv.qkv_in.0).cast_mut().cast(),
            (&raw const conv.conv_w.0).cast_mut().cast(),
            (&raw const conv.conv_tail.0).cast_mut().cast(),
            (&raw const conv.qkv_out.0).cast_mut().cast(),
            (&raw const ancestors.0).cast_mut().cast(),
            (&raw const conv.qkv_dim).cast_mut().cast(),
        ];
        unsafe {
            module.function(c"ion_bf16_mma16_gdn_conv")?.launch(
                stream,
                LaunchConfig {
                    grid: [conv.qkv_dim.div_ceil(128) + 64, 1, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut params,
            )?;
        }
        Ok(true)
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
            let n_tiles = n1.div_ceil(8).saturating_add(n2.div_ceil(8));
            if tokens >= 5
                && k % 32 == 0
                && n_tiles <= SPLITK_MAX_TILES
                && let Ok(scratch) = self.splitk_scratch()
            {
                let func = module.function(c"ion_bf16_mma16_pair")?;
                let mut split_k = choose_bf16_mma_split_k(n_tiles, k);
                let (mut w1_p, mut y1_p, mut w2_p, mut y2_p, mut x_p) =
                    (w1.data.0, y1.0, w2.data.0, y2.0, x.0);
                let (mut buf_p, mut cnt_p) =
                    (scratch.accum.device_ptr().0, scratch.counts.device_ptr().0);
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
                    (&raw mut split_k).cast::<c_void>(),
                    (&raw mut buf_p).cast::<c_void>(),
                    (&raw mut cnt_p).cast::<c_void>(),
                ];
                let cfg = LaunchConfig {
                    grid: [n_tiles, split_k, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                };
                unsafe { func.launch(stream, cfg, &mut params)? };
                return Ok(());
            }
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
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }
        unsafe {
            self.forward(stream, w1, x, y1, tokens)?;
            self.forward(stream, w2, x, y2, tokens)
        }
    }
}
