use std::env;
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;

use ion_hal::{
    DeviceProfile, DiscreteVramArena, Event, GraphCapture, LaunchConfig, MemoryBackend, Module,
    Stream, compile_ptx, nvrtc_available,
};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::images;
use crate::ops::{W3_COMPACT_DOWN, w3_compact_down_launch};

pub const SCHEMA_VERSION: u32 = 1;
pub(crate) const DEFAULT_W3_DOWN_GRID_Y: u32 = 64;
const W3_DOWN_GRIDS: [u32; 4] = [DEFAULT_W3_DOWN_GRID_Y, 48, 32, 24];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutotuneCache {
    pub schema_version: u32,
    pub device: DeviceKey,
    pub entries: Vec<AutotuneEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    w3_compact_down_grid_y: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceKey {
    pub name: String,
    pub sm: String,
    pub sm_count: u32,
    pub driver_version: u32,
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
            w3_compact_down_grid_y: None,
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

    pub fn w3_compact_down_grid_y(&self) -> u32 {
        self.w3_compact_down_grid_y
            .filter(|grid| W3_DOWN_GRIDS.contains(grid))
            .unwrap_or(DEFAULT_W3_DOWN_GRID_Y)
    }
}

pub fn tune_w3_compact_down(stream: &Stream, cache: &mut AutotuneCache) -> Result<bool> {
    if cache
        .w3_compact_down_grid_y
        .is_some_and(|grid| W3_DOWN_GRIDS.contains(&grid))
    {
        return Ok(false);
    }
    let Some(module) = images::optional_arch_module("w3_fp4")? else {
        return Ok(false);
    };
    let kernel = module.function(W3_COMPACT_DOWN)?;
    const ROUTES: u32 = 16 * 8;
    const EXPERT_CASES: [u32; 4] = [16, 24, 32, 64];
    const EXPERTS: usize = 64;
    const LAYERS: usize = 8;
    const BANK_BYTES: usize = 278_528 + 7 * 16_384;
    const WEIGHTS_BYTES: usize = LAYERS * EXPERTS * BANK_BYTES;
    let x_bytes = ROUTES as usize * 512;
    let out_bytes = ROUTES as usize * 2048 * 2;
    let mut arena = DiscreteVramArena::new(WEIGHTS_BYTES + x_bytes * 2 + out_bytes + 16 * 1024)?;
    let weights = arena.reserve(WEIGHTS_BYTES, 256)?;
    let weight_tables = arena.reserve(LAYERS * EXPERTS * size_of::<u64>(), 256)?;
    let splits = arena.reserve(EXPERTS, 256)?;
    let bank_scales = arena.reserve(EXPERTS * size_of::<f32>(), 256)?;
    let x = arena.reserve(x_bytes, 256)?;
    let x_scales = arena.reserve(x_bytes / 8, 256)?;
    let row_scales = arena.reserve(ROUTES as usize * size_of::<f32>(), 256)?;
    let routes = arena.reserve(ROUTES as usize * size_of::<u32>(), 256)?;
    let tile_experts = arena.reserve(EXPERTS * size_of::<u32>(), 256)?;
    let tile_starts = arena.reserve(EXPERTS * size_of::<u32>(), 256)?;
    let tile_lens = arena.reserve(EXPERTS * size_of::<u32>(), 256)?;
    let tile_count = arena.reserve(size_of::<u32>(), 256)?;
    let out = arena.reserve(out_bytes, 256)?;
    weights.zero_async(stream)?;
    x.zero_async(stream)?;
    x_scales.zero_async(stream)?;
    bank_scales.zero_async(stream)?;
    row_scales.zero_async(stream)?;
    stream.synchronize()?;
    let weight_ptrs: Vec<u8> = (0..LAYERS * EXPERTS)
        .flat_map(|i| weights.device_ptr().offset(i * BANK_BYTES).0.to_le_bytes())
        .collect();
    weight_tables.write_from_host(&weight_ptrs)?;
    splits.write_from_host(&[7; EXPERTS])?;
    let indices: Vec<u8> = (0..ROUTES).flat_map(u32::to_le_bytes).collect();
    routes.write_from_host(&indices)?;
    tile_experts.write_from_host(&indices[..EXPERTS * size_of::<u32>()])?;

    let mut timings = [[0.0; EXPERT_CASES.len()]; W3_DOWN_GRIDS.len()];
    for (case, experts) in EXPERT_CASES.into_iter().enumerate() {
        tile_count.write_from_host(&experts.to_le_bytes())?;
        tile_starts.write_from_host(
            &(0..experts)
                .flat_map(|i| (i * ROUTES / experts).to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        tile_lens.write_from_host(
            &(0..experts)
                .flat_map(|i| (((i + 1) * ROUTES / experts) - (i * ROUTES / experts)).to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        for (candidate, grid_y) in W3_DOWN_GRIDS.into_iter().enumerate() {
            let capture = GraphCapture::begin(stream)?;
            for layer in 0..LAYERS {
                let args = [
                    weight_tables
                        .device_ptr()
                        .offset(layer * EXPERTS * size_of::<u64>()),
                    splits.device_ptr(),
                    bank_scales.device_ptr(),
                    x.device_ptr(),
                    x_scales.device_ptr(),
                    row_scales.device_ptr(),
                    routes.device_ptr(),
                    tile_experts.device_ptr(),
                    tile_starts.device_ptr(),
                    tile_lens.device_ptr(),
                    tile_count.device_ptr(),
                    out.device_ptr(),
                ];
                let mut params = args.each_ref().map(|p| (&raw const p.0).cast_mut().cast());
                unsafe { kernel.launch(stream, w3_compact_down_launch(grid_y), &mut params)? };
            }
            let graph = capture.finish()?;
            timings[candidate][case] = median_launch_us(stream, || {
                graph.replay(stream)?;
                Ok(())
            })?;
        }
    }

    let baseline = timings[0];
    let mut winner = DEFAULT_W3_DOWN_GRID_Y;
    let mut best = 0.98;
    for (grid, samples) in W3_DOWN_GRIDS.into_iter().zip(timings).skip(1) {
        let mut ratios = samples.into_iter().zip(baseline).map(|(a, b)| a / b);
        let mean = ratios.clone().sum::<f64>() / EXPERT_CASES.len() as f64;
        if mean < best && ratios.all(|ratio| ratio <= 1.02) {
            best = mean;
            winner = grid;
        }
    }
    cache.w3_compact_down_grid_y = Some(winner);
    Ok(true)
}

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

    median_launch_us(stream, || {
        unsafe { func.launch(stream, launch_cfg, &mut params)? };
        Ok(())
    })
}

fn median_launch_us(stream: &Stream, mut launch: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..3 {
        launch()?;
    }
    stream.synchronize()?;

    let start = Event::new()?;
    let end = Event::new()?;
    let mut samples_us = Vec::with_capacity(11);
    for _ in 0..11 {
        start.record(stream)?;
        launch()?;
        end.record(stream)?;
        end.synchronize()?;
        samples_us.push(f64::from(Event::elapsed_ms(&start, &end)?) * 1_000.0);
    }
    samples_us.sort_by(|a, b| a.total_cmp(b));
    Ok(samples_us[samples_us.len() / 2])
}
