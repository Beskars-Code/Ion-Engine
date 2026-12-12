#![allow(clippy::missing_safety_doc)]

mod context;
mod cublaslt;
mod device;
mod error;
pub mod ffi;
mod graph;
mod memory;
mod module;
mod nvrtc;
mod stream;
mod telemetry;

pub use context::Context;
pub use cublaslt::CublasLt;
#[cfg(windows)]
pub use device::prefetch_readonly_rows;
pub use device::{
    DeviceProfile, MemoryKind, SmVersion, available_host_memory_bytes, host_memory_bytes,
    release_resident_pages,
};
pub use error::{HalError, Result};
pub use graph::{CudaGraph, GraphCapture};
pub use memory::{
    DevicePtr, DiscreteVramArena, MemoryBackend, ReadOnlyHostMapping, Region, Residency,
    TieredHostOffload, UnifiedCoherentArena,
};
pub use module::{Function, LaunchConfig, Module};
pub use nvrtc::{compile_ptx, nvrtc_available};
pub use stream::{Event, Stream};
pub use telemetry::{GpuSample, HardwareMonitor, HardwareSample, HostSample};
