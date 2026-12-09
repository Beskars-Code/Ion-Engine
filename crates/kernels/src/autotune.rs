//! Per-GPU autotuner and cache (M2). One JSON file per device key under the
//! user cache directory; a hit skips tuning, while a changed driver, GPU, or
//! kernel build invalidates the file. Uses NVRTC to compile shape-specialized
//! tile variants and times candidates with CUDA events.

use std::env;
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;

use ion_hal::{
    DeviceProfile, DiscreteVramArena, Event, LaunchConfig, MemoryBackend, Module, Stream,
    compile_ptx, nvrtc_available,
};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::images;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutotuneCache {
    pub schema_version: u32,
    pub device: DeviceKey,
    pub entries: Vec<AutotuneEntry>,
}

/// Identifies hardware and software that change which config wins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceKey {
    pub name: String,
    pub sm: String,
    pub sm_count: u32,
    pub driver_version: u32,
    /// Hash of the embedded kernel images; a rebuild invalidates the cache.
    pub kernels_hash: String,
}

impl DeviceKey {
    pub fn new(device: &DeviceProfile, kernels_hash: String) -> Self {
        Self {
            name: device.name.clone(),
            sm: device.sm.to_string(),
            sm_count: device.sm_count,
            driver_version: device.driver_version,
            kernels_hash,
        }
    }

    pub fn filename(&self) -> String {
        let sanitized: String = self
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let trimmed = sanitized.trim_matches('-');
        format!(
            "{trimmed}-{}-{}-{}.json",
            self.sm, self.driver_version, self.kernels_hash
        )
    }
}

/// The winning launch config for one kernel on one problem shape.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutotuneEntry {
    pub kernel: String,
    pub problem: ProblemKey,
    pub config: TileConfig,
    pub median_us: f64,
    pub achieved_gb_s: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProblemKey {
    /// Tokens in the batch (decode buckets are 1, 2, 4, ...).
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub format: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileConfig {
    pub block_threads: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub split_k: u32,
    pub pipeline_stages: u32,
}

impl AutotuneCache {
    pub fn cache_dir() -> PathBuf {
        let base = env::var_os("XDG_CACHE_HOME")
            .or_else(|| env::var_os("LOCALAPPDATA"))
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .unwrap_or_else(env::temp_dir);
        base.join("ion").join("autotune")
    }

    pub fn path_for(device: &DeviceKey) -> PathBuf {
        Self::cache_dir().join(device.filename())
    }

    /// Loads a matching cache file for `device`, or returns an empty cache.
    pub fn load_or_new(device: &DeviceProfile) -> Self {
        let key = DeviceKey::new(device, images::images_hash());
        let path = Self::path_for(&key);
        if let Ok(bytes) = fs::read(&path)
            && let Ok(parsed) = serde_json::from_slice::<Self>(&bytes)
            && parsed.schema_version == SCHEMA_VERSION
            && parsed.device == key
        {
            return parsed;
        }
        Self {
            schema_version: SCHEMA_VERSION,
            device: key,
            entries: Vec::new(),
        }
    }

    pub fn find(&self, kernel: &str, problem: &ProblemKey) -> Option<&AutotuneEntry> {
        self.entries
            .iter()
            .find(|e| e.kernel == kernel && &e.problem == problem)
    }

    pub fn upsert(&mut self, entry: AutotuneEntry) {
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.kernel == entry.kernel && e.problem == entry.problem)
        {
            *existing = entry;
        } else {
            self.entries.push(entry);
        }
    }

    pub fn save(&self) -> std::io::Result<PathBuf> {
        let dir = Self::cache_dir();
        fs::create_dir_all(&dir)?;
        let path = Self::path_for(&self.device);
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(&path, json)?;
        Ok(path)
    }
}

/// Sweeps candidate tile configurations for BF16 decode GEMV on `problem`
/// (compiling specialized variants with NVRTC when available, or timing the
/// embedded kernel otherwise) and records the winner in `cache`.
pub fn tune_bf16_gemv(
    device: &DeviceProfile,
    stream: &Stream,
    cache: &mut AutotuneCache,
    problem: ProblemKey,
) -> Result<AutotuneEntry> {
    const KERNEL: &str = "bf16_gemv";
    if let Some(hit) = cache.find(KERNEL, &problem) {
        return Ok(hit.clone());
    }

    let m = problem.m.max(1);
    let n = problem.n.max(1);
    let k = problem.k.max(1);
    let w_bytes = (n as usize) * (k as usize) * 2;
    let x_bytes = (m as usize) * (k as usize) * 2;
    let y_bytes = (m as usize) * (n as usize) * 2;
    let align = 256usize;
    let total_alloc = w_bytes.div_ceil(align) * align
        + x_bytes.div_ceil(align) * align
        + y_bytes.div_ceil(align) * align
        + 4 * align;
    let mut arena = DiscreteVramArena::new(total_alloc)?;
    let w_reg = arena.reserve(w_bytes.max(align), align)?;
    let x_reg = arena.reserve(x_bytes.max(align), align)?;
    let y_reg = arena.reserve(y_bytes.max(align), align)?;
    // Populate realistic non-zero BF16 values so benchmarks exercise normal
    // FP arithmetic and DRAM traffic rather than zero-compressed paths (F23).
    let w_pattern: Vec<u8> = (0..(w_bytes / 2))
        .flat_map(|i| (0x3A00u16.wrapping_add((i & 0xFF) as u16)).to_le_bytes())
        .collect();
    let x_pattern: Vec<u8> = (0..(x_bytes / 2))
        .flat_map(|i| (0x3B00u16.wrapping_add((i & 0x7F) as u16)).to_le_bytes())
        .collect();
    w_reg.write_from_host(&w_pattern)?;
    x_reg.write_from_host(&x_pattern)?;
    y_reg.zero_async(stream)?;
    stream.synchronize()?;

    let candidates = [
        TileConfig {
            block_threads: 128,
            tile_n: 4,
            tile_k: 8,
            split_k: 1,
            pipeline_stages: 1,
        },
        TileConfig {
            block_threads: 256,
            tile_n: 8,
            tile_k: 8,
            split_k: 1,
            pipeline_stages: 1,
        },
        TileConfig {
            block_threads: 128,
            tile_n: 4,
            tile_k: 16,
            split_k: 1,
            pipeline_stages: 2,
        },
        TileConfig {
            block_threads: 256,
            tile_n: 8,
            tile_k: 16,
            split_k: 1,
            pipeline_stages: 2,
        },
    ];

    let bytes_moved = (w_bytes + x_bytes + y_bytes) as f64;
    let mut best: Option<AutotuneEntry> = None;

    for cfg in candidates {
        let Some(module) = compile_gemv_candidate(device, &cfg, k) else {
            continue;
        };
        let median_us = time_gemv_module(
            &module,
            stream,
            w_reg.device_ptr().0,
            x_reg.device_ptr().0,
            y_reg.device_ptr().0,
            m,
            n,
            k,
            cfg.block_threads,
        )?;
        let gb_s = if median_us > 0.0 {
            bytes_moved / (median_us * 1e-6) / 1e9
        } else {
            0.0
        };
        let entry = AutotuneEntry {
            kernel: KERNEL.to_owned(),
            problem: problem.clone(),
            config: cfg,
            median_us,
            achieved_gb_s: gb_s,
        };
        if best
            .as_ref()
            .is_none_or(|cur| entry.median_us < cur.median_us)
        {
            best = Some(entry);
        }
    }

    let winner = match best {
        Some(entry) => entry,
        None => {
            let embedded = images::load_embedded("gemv")?;
            let cfg = TileConfig {
                block_threads: 128,
                tile_n: 4,
                tile_k: 8,
                split_k: 1,
                pipeline_stages: 1,
            };
            let median_us = time_gemv_module(
                &embedded,
                stream,
                w_reg.device_ptr().0,
                x_reg.device_ptr().0,
                y_reg.device_ptr().0,
                m,
                n,
                k,
                cfg.block_threads,
            )?;
            let gb_s = if median_us > 0.0 {
                bytes_moved / (median_us * 1e-6) / 1e9
            } else {
                0.0
            };
            AutotuneEntry {
                kernel: KERNEL.to_owned(),
                problem,
                config: cfg,
                median_us,
                achieved_gb_s: gb_s,
            }
        }
    };

    cache.upsert(winner.clone());
    Ok(winner)
}

/// Generates a header-free, shape-specialized BF16 GEMV CUDA source compiled
/// at runtime via NVRTC with `BLOCK_THREADS`, `K_FIXED`, and `UNROLL_FACTOR`
/// baked in as compile-time constants. Used both by the autotuner sweep and by
/// [`crate::linear::Bf16CublasLt`] during inference (F23).
pub fn compile_gemv_candidate(device: &DeviceProfile, cfg: &TileConfig, k: u32) -> Option<Module> {
    if !nvrtc_available() {
        return None;
    }
    let unroll = if cfg.tile_k >= 16 { 4 } else { 2 };
    let src = format!(
        r#"
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float bf16_to_f32(u16 bits) {{
    return __uint_as_float(((u32)bits) << 16);
}}

__device__ __forceinline__ u16 f32_to_bf16(float v) {{
    u32 bits = __float_as_uint(v);
    u32 lsb = (bits >> 16) & 1u;
    return (u16)((bits + 0x7FFFu + lsb) >> 16);
}}

__device__ __forceinline__ float warp_sum(float v) {{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }}
    return v;
}}

extern "C" __global__ void ion_bf16_gemv(
    const u16* __restrict__ w,
    const u16* __restrict__ x,
    u16* __restrict__ y,
    u32 m,
    u32 n,
    u32 k_runtime
) {{
    constexpr u32 WARPS = {warps}u;
    constexpr u32 K_CONST = {k}u;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * WARPS + warp_id;
    u32 tok = blockIdx.y;
    if (row >= n || tok >= m) return;
    (void)k_runtime;

    const u16* w_row = w + ((u64)row) * K_CONST;
    const u16* x_row = x + ((u64)tok) * K_CONST;

    float acc = 0.0f;
    bool aligned16 = ((K_CONST & 7u) == 0u)
        && ((((u64)w_row | (u64)x_row) & 15ULL) == 0ULL);
    if (aligned16) {{
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        constexpr u32 K8 = K_CONST >> 3;
        #pragma unroll {unroll}
        for (u32 i = lane; i < K8; i += 32u) {{
            uint4 wv = w4[i];
            uint4 xv = x4[i];
            const u16* wp = reinterpret_cast<const u16*>(&wv);
            const u16* xp = reinterpret_cast<const u16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {{
                acc += bf16_to_f32(wp[j]) * bf16_to_f32(xp[j]);
            }}
        }}
    }} else {{
        for (u32 i = lane; i < K_CONST; i += 32u) {{
            acc += bf16_to_f32(w_row[i]) * bf16_to_f32(x_row[i]);
        }}
    }}
    float sum = warp_sum(acc);
    if (lane == 0u) {{
        y[((u64)tok) * n + row] = f32_to_bf16(sum);
    }}
}}
"#,
        warps = cfg.block_threads / 32,
        k = k,
        unroll = unroll,
    );
    let ptx = compile_ptx(&src, "ion_autotune_gemv.cu", device.sm).ok()?;
    let ptx_cstr = std::ffi::CStr::from_bytes_until_nul(&ptx).ok()?;
    Module::load_ptx(ptx_cstr).ok()
}

#[allow(clippy::too_many_arguments)]
fn time_gemv_module(
    module: &Module,
    stream: &Stream,
    w_ptr: u64,
    x_ptr: u64,
    y_ptr: u64,
    m: u32,
    n: u32,
    k: u32,
    block_threads: u32,
) -> Result<f64> {
    let func = module.function(c"ion_bf16_gemv")?;
    let warps = block_threads / 32;
    let launch_cfg = LaunchConfig {
        grid: [n.div_ceil(warps), m, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };
    let (mut w_p, mut x_p, mut y_p) = (w_ptr, x_ptr, y_ptr);
    let (mut m_v, mut n_v, mut k_v) = (m, n, k);
    let mut params = [
        (&raw mut w_p).cast::<c_void>(),
        (&raw mut x_p).cast::<c_void>(),
        (&raw mut y_p).cast::<c_void>(),
        (&raw mut m_v).cast::<c_void>(),
        (&raw mut n_v).cast::<c_void>(),
        (&raw mut k_v).cast::<c_void>(),
    ];

    // Warmup
    for _ in 0..3 {
        // SAFETY: `w_ptr`, `x_ptr`, `y_ptr` live in caller's arena until `stream.synchronize()`.
        unsafe { func.launch(stream, launch_cfg, &mut params)? };
    }
    stream.synchronize()?;

    let start = Event::new()?;
    let end = Event::new()?;
    let mut samples_us = Vec::with_capacity(11);
    for _ in 0..11 {
        start.record(stream)?;
        // SAFETY: buffers remain live across timed launches.
        unsafe { func.launch(stream, launch_cfg, &mut params)? };
        end.record(stream)?;
        end.synchronize()?;
        samples_us.push(f64::from(Event::elapsed_ms(&start, &end)?) * 1_000.0);
    }
    samples_us.sort_by(|a, b| a.total_cmp(b));
    Ok(samples_us[samples_us.len() / 2])
}
