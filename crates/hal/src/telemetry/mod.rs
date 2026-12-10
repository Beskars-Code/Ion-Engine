//! Live hardware readings: GPU sensors through NVML and host counters from the OS.
//!
//! Nothing here can fail: a sensor that is missing or unsupported reads `None`.

mod dylib;
mod host;
mod nvml;

use std::time::{Duration, Instant};

pub use host::HostSample;
pub use nvml::GpuSample;

use host::HostMonitor;
use nvml::NvmlGpu;

const MIN_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);

/// One reading of the GPU and the host; `gpu` is `None` when NVML is unavailable.
#[derive(Clone, Debug)]
pub struct HardwareSample {
    pub gpu: Option<GpuSample>,
    pub host: HostSample,
}

/// Samples the GPU behind one CUDA device together with the host it runs on.
pub struct HardwareMonitor {
    gpu: Option<NvmlGpu>,
    host: HostMonitor,
    last: Option<(Instant, HardwareSample)>,
}

impl HardwareMonitor {
    /// Binds to the GPU behind CUDA device `ordinal`.
    pub fn new(ordinal: usize) -> Self {
        Self {
            gpu: NvmlGpu::open(ordinal),
            host: HostMonitor::new(),
            last: None,
        }
    }

    /// Reads every sensor, or returns the previous sample if it is under 250 ms old.
    pub fn sample(&mut self) -> HardwareSample {
        if let Some((taken, sample)) = &self.last
            && taken.elapsed() < MIN_SAMPLE_INTERVAL
        {
            return sample.clone();
        }
        let sample = HardwareSample {
            gpu: self.gpu.as_ref().map(NvmlGpu::sample),
            host: self.host.sample(),
        };
        self.last = Some((Instant::now(), sample.clone()));
        sample
    }

    /// Device-wide VRAM in use right now, read past the sample cache.
    pub fn vram_used_bytes(&self) -> Option<u64> {
        self.gpu.as_ref()?.vram_used_bytes()
    }
}
