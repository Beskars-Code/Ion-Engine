//! Live telemetry for `GET /v1/telemetry`: hardware readings, engine status,
//! per-model stats, and the recent-requests log.
//!
//! Telemetry never fails a request: an unavailable sensor serializes as `null`.

mod recorder;

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use ion_engine::{ModelRegistry, ProgressStage};
use ion_hal::{GpuSample, HardwareMonitor, HardwareSample, HostSample};
use ion_model::{ModelKind, ModelManifest};
use serde::Serialize;

use super::worker::ServerStatusSnapshot;
use recorder::{LiveCounters, ModelStats, RequestEntry};
pub use recorder::{Outcome, Recorder, RequestRecord};

const HARDWARE_SAMPLE_TTL: Duration = Duration::from_secs(1);

/// Response body of `GET /v1/telemetry`.
#[derive(Serialize)]
pub struct TelemetrySnapshot {
    server: ServerInfo,
    gpu: Option<GpuInfo>,
    host: HostInfo,
    live: LiveCounters,
    engine: ServerStatusSnapshot,
    models: Vec<ModelTelemetry>,
    requests: Vec<RequestEntry>,
}

#[derive(Serialize)]
struct ServerInfo {
    version: &'static str,
    pid: u32,
    uptime_secs: u64,
}

#[derive(Serialize)]
struct GpuInfo {
    name: String,
    utilization_pct: Option<f64>,
    memory_activity_pct: Option<f64>,
    vram_used_bytes: u64,
    vram_total_bytes: u64,
    temperature_c: Option<f64>,
    power_w: Option<f64>,
    power_limit_w: Option<f64>,
    fan_pct: Option<f64>,
}

#[derive(Serialize)]
struct HostInfo {
    logical_cpus: usize,
    cpu_pct: Option<f64>,
    process_cpu_pct: Option<f64>,
    ram_total_bytes: u64,
    ram_available_bytes: u64,
    process_rss_bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ModelState {
    Resident,
    Loading,
    Idle,
}

#[derive(Serialize)]
struct ModelTelemetry {
    id: String,
    kind: ModelKind,
    family: String,
    quant: Option<String>,
    state: ModelState,
    vram_bytes: u64,
    loads_total: u64,
    last_load_ms: Option<u64>,
    last_used_unix_ms: Option<u64>,
    requests_total: u64,
    failures_total: u64,
    output_tokens_total: u64,
    last_tok_s: Option<f64>,
    last_ttft_ms: Option<f64>,
    last_job_ms: Option<u64>,
    last_steps_per_s: Option<f64>,
}

/// Owns the hardware sampler and the recorder behind `GET /v1/telemetry`.
pub struct Telemetry {
    started: Instant,
    hardware: Mutex<HardwareSampler>,
    recorder: Recorder,
}

struct HardwareSampler {
    monitor: HardwareMonitor,
    last_sample: Option<(Instant, HardwareSample)>,
}

impl HardwareSampler {
    fn sample(&mut self) -> HardwareSample {
        if let Some((sampled_at, sample)) = &self.last_sample
            && sampled_at.elapsed() < HARDWARE_SAMPLE_TTL
        {
            return sample.clone();
        }
        let sample = self.monitor.sample();
        self.last_sample = Some((Instant::now(), sample.clone()));
        sample
    }
}

impl Telemetry {
    /// Starts sampling the GPU behind CUDA device `ordinal`.
    pub fn new(ordinal: usize) -> Self {
        Self {
            started: Instant::now(),
            hardware: Mutex::new(HardwareSampler {
                monitor: HardwareMonitor::new(ordinal),
                last_sample: None,
            }),
            recorder: Recorder::default(),
        }
    }

    /// The handle workers and the hub record loads and requests through.
    pub fn recorder(&self) -> &Recorder {
        &self.recorder
    }

    /// Marks `model_id` as loading and returns when the load began.
    pub fn load_started(&self, model_id: &str) -> Instant {
        let vram_before_load_bytes = self.hardware().monitor.vram_used_bytes();
        self.recorder.load_started(model_id, vram_before_load_bytes);
        Instant::now()
    }

    /// Assembles the snapshot around the engine status the hub just read.
    pub fn snapshot(
        &self,
        registry: &ModelRegistry,
        engine: ServerStatusSnapshot,
    ) -> TelemetrySnapshot {
        let hardware = self.hardware().sample();
        let mut view = self.recorder.view();
        let models = registry
            .iter()
            .map(|manifest| {
                let stats = view.models.remove(&manifest.id).unwrap_or_default();
                let state = model_state(&manifest.id, &engine, view.loading.as_deref());
                let vram_bytes = match state {
                    ModelState::Resident => {
                        resident_vram_bytes(manifest.kind, &stats, &engine, hardware.gpu.as_ref())
                    }
                    ModelState::Loading | ModelState::Idle => 0,
                };
                model_telemetry(manifest, stats, state, vram_bytes)
            })
            .collect();
        TelemetrySnapshot {
            server: ServerInfo {
                version: env!("CARGO_PKG_VERSION"),
                pid: std::process::id(),
                uptime_secs: self.started.elapsed().as_secs(),
            },
            gpu: hardware.gpu.map(|gpu| gpu_info(gpu, &engine)),
            host: host_info(hardware.host),
            live: view.live,
            engine,
            models,
            requests: view.requests,
        }
    }

    fn hardware(&self) -> MutexGuard<'_, HardwareSampler> {
        self.hardware.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn model_state(model_id: &str, engine: &ServerStatusSnapshot, loading: Option<&str>) -> ModelState {
    if engine.model_id == model_id {
        return ModelState::Resident;
    }
    if loading == Some(model_id)
        || engine
            .active_job
            .as_ref()
            .is_some_and(|job| job.stage == ProgressStage::Switching && job.model_id == model_id)
    {
        return ModelState::Loading;
    }
    ModelState::Idle
}

/// A text engine reports its own VRAM; a media model is measured as the device
/// VRAM it added since just before its load.
fn resident_vram_bytes(
    kind: ModelKind,
    stats: &ModelStats,
    engine: &ServerStatusSnapshot,
    gpu: Option<&GpuSample>,
) -> u64 {
    if kind == ModelKind::Text {
        return engine.vram_used_bytes;
    }
    gpu.and_then(|gpu| gpu.vram_used_bytes)
        .zip(stats.vram_before_load_bytes)
        .map_or(engine.vram_used_bytes, |(now, before)| {
            now.saturating_sub(before)
        })
}

fn model_telemetry(
    manifest: &ModelManifest,
    stats: ModelStats,
    state: ModelState,
    vram_bytes: u64,
) -> ModelTelemetry {
    ModelTelemetry {
        id: manifest.id.clone(),
        kind: manifest.kind,
        family: manifest.family.clone(),
        quant: manifest
            .components
            .get("transformer")
            .and_then(|component| component.quant.clone())
            .or(stats.weight_format),
        state,
        vram_bytes,
        loads_total: stats.loads_total,
        last_load_ms: stats.last_load_ms,
        last_used_unix_ms: stats.last_used_unix_ms,
        requests_total: stats.requests_total,
        failures_total: stats.failures_total,
        output_tokens_total: stats.output_tokens_total,
        last_tok_s: stats.last_tok_s,
        last_ttft_ms: stats.last_ttft_ms,
        last_job_ms: stats.last_job_ms,
        last_steps_per_s: stats.last_steps_per_s,
    }
}

fn gpu_info(gpu: GpuSample, engine: &ServerStatusSnapshot) -> GpuInfo {
    GpuInfo {
        name: gpu.name.unwrap_or_else(|| engine.device_name.clone()),
        utilization_pct: gpu.utilization_pct,
        memory_activity_pct: gpu.memory_activity_pct,
        vram_used_bytes: gpu.vram_used_bytes.unwrap_or(0),
        vram_total_bytes: gpu.vram_total_bytes.unwrap_or(engine.vram_total_bytes),
        temperature_c: gpu.temperature_c,
        power_w: gpu.power_w,
        power_limit_w: gpu.power_limit_w,
        fan_pct: gpu.fan_pct,
    }
}

fn host_info(host: HostSample) -> HostInfo {
    HostInfo {
        logical_cpus: host.logical_cpus,
        cpu_pct: host.cpu_pct,
        process_cpu_pct: host.process_cpu_pct,
        ram_total_bytes: host.ram_total_bytes.unwrap_or(0),
        ram_available_bytes: host.ram_available_bytes.unwrap_or(0),
        process_rss_bytes: host.process_rss_bytes.unwrap_or(0),
    }
}
