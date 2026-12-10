//! NVIDIA Management Library readings for one GPU, bound at runtime.
//!
//! Every symbol is resolved on its own, so an old driver that lacks one call
//! loses only that reading.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::fmt::Write as _;

use super::dylib::Library;
use crate::context::Context;
use crate::ffi::driver::{self, CUDA_SUCCESS, CUdevice, CUresult};

#[cfg(windows)]
const NVML_LIBRARY: &str = "nvml.dll";
#[cfg(not(windows))]
const NVML_LIBRARY: &str = "libnvidia-ml.so.1";
#[cfg(windows)]
const CUDA_LIBRARY: &str = "nvcuda.dll";
#[cfg(not(windows))]
const CUDA_LIBRARY: &str = "libcuda.so.1";

const NVML_SUCCESS: c_int = 0;
const NVML_TEMPERATURE_GPU: c_int = 0;
const NVML_MEMORY_V2: c_uint = size_of::<MemoryV2>() as c_uint | 2 << 24;
const NAME_CAPACITY: usize = 96;

type NvmlDevice = *mut c_void;
type Lifecycle = unsafe extern "C" fn() -> c_int;
type HandleByUuid = unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> c_int;
type HandleByIndex = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> c_int;
type GetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> c_int;
type GetUtilization = unsafe extern "C" fn(NvmlDevice, *mut Utilization) -> c_int;
type GetMemoryV2 = unsafe extern "C" fn(NvmlDevice, *mut MemoryV2) -> c_int;
type GetMemory = unsafe extern "C" fn(NvmlDevice, *mut Memory) -> c_int;
type GetTemperature = unsafe extern "C" fn(NvmlDevice, c_int, *mut c_uint) -> c_int;
type GetValue = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int;
type GetCudaUuid = unsafe extern "C" fn(*mut [u8; 16], CUdevice) -> CUresult;

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
#[derive(Default)]
struct MemoryV2 {
    version: c_uint,
    total: u64,
    reserved: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

/// One reading of every GPU sensor; a sensor the driver cannot report is `None`.
#[derive(Clone, Debug)]
pub struct GpuSample {
    pub name: Option<String>,
    pub utilization_pct: Option<f64>,
    pub memory_activity_pct: Option<f64>,
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub temperature_c: Option<f64>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub fan_pct: Option<f64>,
}

struct Session {
    library: Library,
    shutdown: Option<Lifecycle>,
}

impl Session {
    fn start() -> Option<Self> {
        let library = Library::open(NVML_LIBRARY)?;
        // SAFETY: both types match the `nvmlInit_v2` and `nvmlShutdown` prototypes in `nvml.h`.
        let (init, shutdown) = unsafe {
            (
                library.function::<Lifecycle>(c"nvmlInit_v2")?,
                library.function::<Lifecycle>(c"nvmlShutdown"),
            )
        };
        // SAFETY: `nvmlInit_v2` takes no arguments and may be called from any thread.
        (unsafe { init() } == NVML_SUCCESS).then_some(Self { library, shutdown })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let Some(shutdown) = self.shutdown else {
            return;
        };
        // SAFETY: balances the successful `nvmlInit_v2` in `start`.
        unsafe { shutdown() };
    }
}

pub(super) struct NvmlGpu {
    session: Session,
    device: NvmlDevice,
    name: Option<String>,
    utilization: Option<GetUtilization>,
    memory_v2: Option<GetMemoryV2>,
    memory: Option<GetMemory>,
    temperature: Option<GetTemperature>,
    power_usage: Option<GetValue>,
    power_limit: Option<GetValue>,
    fan_speed: Option<GetValue>,
}

// SAFETY: NVML is thread-safe and `device` is an opaque handle valid until `nvmlShutdown`,
// which runs only when this owner drops.
unsafe impl Send for NvmlGpu {}

impl NvmlGpu {
    /// Binds to the NVML device behind CUDA device `ordinal`, or `None` without NVML.
    pub(super) fn open(ordinal: usize) -> Option<Self> {
        let session = Session::start()?;
        let device = device_handle(&session.library, ordinal)?;
        let library = &session.library;
        // SAFETY: each type matches the prototype of the named function in `nvml.h`.
        let mut gpu = unsafe {
            Self {
                device,
                name: None,
                utilization: library.function(c"nvmlDeviceGetUtilizationRates"),
                memory_v2: library.function(c"nvmlDeviceGetMemoryInfo_v2"),
                memory: library.function(c"nvmlDeviceGetMemoryInfo"),
                temperature: library.function(c"nvmlDeviceGetTemperature"),
                power_usage: library.function(c"nvmlDeviceGetPowerUsage"),
                power_limit: library.function(c"nvmlDeviceGetEnforcedPowerLimit"),
                fan_speed: library.function(c"nvmlDeviceGetFanSpeed"),
                session,
            }
        };
        gpu.name = gpu.read_name();
        Some(gpu)
    }

    pub(super) fn sample(&self) -> GpuSample {
        let utilization = self.read_utilization();
        let memory = self.read_memory();
        GpuSample {
            name: self.name.clone(),
            utilization_pct: utilization.as_ref().map(|u| f64::from(u.gpu)),
            memory_activity_pct: utilization.as_ref().map(|u| f64::from(u.memory)),
            vram_used_bytes: memory.as_ref().map(|m| m.used),
            vram_total_bytes: memory.as_ref().map(|m| m.total),
            temperature_c: self.read_temperature(),
            power_w: self.read_value(self.power_usage).map(milliwatts_to_watts),
            power_limit_w: self.read_value(self.power_limit).map(milliwatts_to_watts),
            fan_pct: self.read_value(self.fan_speed).map(f64::from),
        }
    }

    pub(super) fn vram_used_bytes(&self) -> Option<u64> {
        self.read_memory().map(|memory| memory.used)
    }

    fn read_name(&self) -> Option<String> {
        // SAFETY: the type matches the `nvmlDeviceGetName` prototype in `nvml.h`.
        let get_name: GetName = unsafe { self.session.library.function(c"nvmlDeviceGetName") }?;
        let mut buffer = [0 as c_char; NAME_CAPACITY];
        // SAFETY: valid device handle; the buffer is sized as passed.
        let status = unsafe { get_name(self.device, buffer.as_mut_ptr(), NAME_CAPACITY as c_uint) };
        if status != NVML_SUCCESS {
            return None;
        }
        // SAFETY: NVML NUL-terminates within the buffer on success.
        let name = unsafe { CStr::from_ptr(buffer.as_ptr()) };
        Some(name.to_string_lossy().into_owned())
    }

    fn read_utilization(&self) -> Option<Utilization> {
        let mut utilization = Utilization::default();
        // SAFETY: valid device handle and out-pointer to a matching struct.
        let status = unsafe { self.utilization?(self.device, &mut utilization) };
        (status == NVML_SUCCESS).then_some(utilization)
    }

    fn read_memory(&self) -> Option<Memory> {
        self.read_memory_v2().or_else(|| {
            let mut memory = Memory::default();
            // SAFETY: valid device handle and out-pointer to a matching struct.
            let status = unsafe { self.memory?(self.device, &mut memory) };
            (status == NVML_SUCCESS).then_some(memory)
        })
    }

    fn read_memory_v2(&self) -> Option<Memory> {
        let mut memory = MemoryV2 {
            version: NVML_MEMORY_V2,
            ..MemoryV2::default()
        };
        // SAFETY: valid device handle and out-pointer to a versioned struct of the stated size.
        let status = unsafe { self.memory_v2?(self.device, &mut memory) };
        (status == NVML_SUCCESS).then_some(Memory {
            total: memory.total,
            free: memory.free,
            used: memory.used,
        })
    }

    fn read_temperature(&self) -> Option<f64> {
        let mut celsius = 0;
        // SAFETY: valid device handle and out-pointer.
        let status = unsafe { self.temperature?(self.device, NVML_TEMPERATURE_GPU, &mut celsius) };
        (status == NVML_SUCCESS).then_some(f64::from(celsius))
    }

    fn read_value(&self, getter: Option<GetValue>) -> Option<c_uint> {
        let mut value = 0;
        // SAFETY: valid device handle and out-pointer.
        let status = unsafe { getter?(self.device, &mut value) };
        (status == NVML_SUCCESS).then_some(value)
    }
}

fn milliwatts_to_watts(milliwatts: c_uint) -> f64 {
    f64::from(milliwatts) / 1e3
}

/// Finds the NVML device with the CUDA device's UUID, falling back to the same index.
fn device_handle(library: &Library, ordinal: usize) -> Option<NvmlDevice> {
    handle_by_uuid(library, ordinal).or_else(|| handle_by_index(library, ordinal))
}

fn handle_by_uuid(library: &Library, ordinal: usize) -> Option<NvmlDevice> {
    let uuid = nvml_uuid(&cuda_device_uuid(ordinal)?);
    // SAFETY: the type matches the `nvmlDeviceGetHandleByUUID` prototype in `nvml.h`.
    let by_uuid: HandleByUuid = unsafe { library.function(c"nvmlDeviceGetHandleByUUID") }?;
    let mut device = std::ptr::null_mut();
    // SAFETY: `uuid` is NUL-terminated; the out-pointer is a valid local.
    let status = unsafe { by_uuid(uuid.as_ptr().cast(), &mut device) };
    (status == NVML_SUCCESS && !device.is_null()).then_some(device)
}

fn handle_by_index(library: &Library, ordinal: usize) -> Option<NvmlDevice> {
    // SAFETY: the type matches the `nvmlDeviceGetHandleByIndex_v2` prototype in `nvml.h`.
    let by_index: HandleByIndex = unsafe { library.function(c"nvmlDeviceGetHandleByIndex_v2") }?;
    let mut device = std::ptr::null_mut();
    // SAFETY: the out-pointer is a valid local.
    let status = unsafe { by_index(ordinal as c_uint, &mut device) };
    (status == NVML_SUCCESS && !device.is_null()).then_some(device)
}

fn cuda_device_uuid(ordinal: usize) -> Option<[u8; 16]> {
    Context::device_count().ok()?;
    let library = Library::open(CUDA_LIBRARY)?;
    // SAFETY: both names share the `cuDeviceGetUuid` prototype in `cuda.h`.
    let get_uuid: GetCudaUuid = unsafe {
        library
            .function(c"cuDeviceGetUuid_v2")
            .or_else(|| library.function(c"cuDeviceGetUuid"))
    }?;
    let mut device = 0;
    let mut uuid = [0u8; 16];
    // SAFETY: the driver is initialized and both out-pointers are valid locals.
    let status = unsafe {
        match driver::cuDeviceGet(&mut device, ordinal as c_int) {
            CUDA_SUCCESS => get_uuid(&mut uuid, device),
            failure => failure,
        }
    };
    (status == CUDA_SUCCESS).then_some(uuid)
}

/// Formats raw UUID bytes the way NVML names devices, NUL-terminated.
fn nvml_uuid(bytes: &[u8; 16]) -> String {
    let mut text = String::from("GPU-");
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 4 | 6 | 8 | 10) {
            text.push('-');
        }
        let _ = write!(text, "{byte:02x}");
    }
    text.push('\0');
    text
}
