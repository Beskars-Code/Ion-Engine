mod dylib;
mod host;
mod nvml;

use std::time::{Duration, Instant};

pub use host::HostSample;
pub use nvml::GpuSample;

use host::HostMonitor;
use nvml::NvmlGpu;

const MIN_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);

#[derive(Clone, Debug)]
pub struct HardwareSample {
    pub gpu: Option<GpuSample>,
    pub host: HostSample,
}

pub struct HardwareMonitor {
    gpu: Option<NvmlGpu>,
    host: HostMonitor,
    last: Option<(Instant, HardwareSample)>,
}

impl HardwareMonitor {
    pub fn new(ordinal: usize) -> Self {
        Self {
            gpu: NvmlGpu::open(ordinal),
            host: HostMonitor::new(),
            last: None,
        }
    }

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

    pub fn vram_used_bytes(&self) -> Option<u64> {
        self.gpu.as_ref()?.vram_used_bytes()
    }
}
