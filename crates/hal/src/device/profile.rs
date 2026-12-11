use std::ffi::{CStr, c_char, c_int};
use std::fmt;

use super::bandwidth;
use crate::context::Context;
use crate::error::{Result, check};
use crate::ffi::driver::{self, attr};

/// How the GPU reaches its memory. Drives the whole placement strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKind {
    /// Dedicated VRAM behind PCIe (RTX 5080). Capacity-bound: tier to host RAM.
    Discrete,
    /// CPU and GPU share one coherent pool (DGX Spark / GB10). Bandwidth-bound:
    /// keep everything resident, zero-copy.
    UnifiedCoherent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SmVersion {
    pub major: u32,
    pub minor: u32,
}

impl SmVersion {
    /// Blackwell (SM 10.x and 12.x) has FP4 tensor cores.
    pub fn has_fp4_tensor_cores(self) -> bool {
        self.major >= 10
    }

    /// Ada (8.9) and newer have FP8 tensor cores.
    pub fn has_fp8_tensor_cores(self) -> bool {
        self >= SmVersion { major: 8, minor: 9 }
    }
}

impl fmt::Display for SmVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sm_{}{}", self.major, self.minor)
    }
}

/// What the engine knows about one GPU after probing it at startup.
#[derive(Clone, Debug)]
pub struct DeviceProfile {
    pub ordinal: usize,
    pub name: String,
    pub sm: SmVersion,
    pub sm_count: u32,
    pub vram_bytes: u64,
    /// Free VRAM reported by `cuMemGetInfo_v2` at probe time (`None` if unavailable).
    pub free_vram_bytes: Option<u64>,
    pub memory: MemoryKind,
    pub l2_cache_bytes: u64,
    pub max_shared_mem_per_block_bytes: u64,
    pub driver_version: u32,
    /// Device-to-device copy bandwidth measured at probe time. This is the
    /// practical roofline ceiling every benchmark is reported against.
    pub measured_bandwidth_gb_s: Option<f64>,
}

impl DeviceProfile {
    /// Reads device attributes from the driver. Cheap; does not touch memory.
    pub fn probe(context: &Context, ordinal: usize) -> Result<Self> {
        let device = context.device();
        let attribute = |id: c_int, call: &'static str| -> Result<u32> {
            let mut value = 0;
            // SAFETY: valid device handle and out-pointer.
            check(call, unsafe {
                driver::cuDeviceGetAttribute(&mut value, id, device)
            })?;
            Ok(value.max(0) as u32)
        };

        let mut name_buf = [0 as c_char; 256];
        let mut vram_bytes = 0usize;
        let mut driver_version = 0;
        // SAFETY: buffers are sized as passed; device handle is valid.
        unsafe {
            check(
                "cuDeviceGetName",
                driver::cuDeviceGetName(name_buf.as_mut_ptr(), name_buf.len() as c_int, device),
            )?;
            check(
                "cuDeviceTotalMem",
                driver::cuDeviceTotalMem_v2(&mut vram_bytes, device),
            )?;
            check(
                "cuDriverGetVersion",
                driver::cuDriverGetVersion(&mut driver_version),
            )?;
        }
        // SAFETY: the driver NUL-terminates within the buffer.
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let integrated = attribute(attr::INTEGRATED, "cuDeviceGetAttribute(INTEGRATED)")?;
        let free_vram_bytes = context.memory_info().ok().map(|(free, _)| free as u64);
        Ok(Self {
            ordinal,
            name,
            sm: SmVersion {
                major: attribute(
                    attr::COMPUTE_CAPABILITY_MAJOR,
                    "cuDeviceGetAttribute(CC_MAJOR)",
                )?,
                minor: attribute(
                    attr::COMPUTE_CAPABILITY_MINOR,
                    "cuDeviceGetAttribute(CC_MINOR)",
                )?,
            },
            sm_count: attribute(attr::MULTIPROCESSOR_COUNT, "cuDeviceGetAttribute(SM_COUNT)")?,
            vram_bytes: vram_bytes as u64,
            free_vram_bytes,
            memory: if integrated == 1 {
                MemoryKind::UnifiedCoherent
            } else {
                MemoryKind::Discrete
            },
            l2_cache_bytes: attribute(attr::L2_CACHE_SIZE, "cuDeviceGetAttribute(L2)")?.into(),
            max_shared_mem_per_block_bytes: attribute(
                attr::MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                "cuDeviceGetAttribute(SMEM_OPTIN)",
            )?
            .into(),
            driver_version: driver_version.max(0) as u32,
            measured_bandwidth_gb_s: None,
        })
    }

    /// Probes, then measures copy bandwidth with `bytes`-sized buffers.
    pub fn probe_with_bandwidth(context: &Context, ordinal: usize, bytes: usize) -> Result<Self> {
        let mut profile = Self::probe(context, ordinal)?;
        profile.measured_bandwidth_gb_s = Some(bandwidth::measure_copy_gb_s(bytes)?);
        Ok(profile)
    }

    /// Upper bound on batch-1 decode speed if every token must stream
    /// `bytes_per_token` from memory at the measured bandwidth.
    pub fn decode_ceiling_tokens_per_s(&self, bytes_per_token: u64) -> Option<f64> {
        self.measured_bandwidth_gb_s
            .map(|gb_s| gb_s * 1e9 / bytes_per_token as f64)
    }
}
