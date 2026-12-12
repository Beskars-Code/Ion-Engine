//! The parts of `GET /v1/telemetry` this app reads. The server sends more; serde skips the rest.

use ion_model::ModelKind;
use serde::Deserialize;

use super::share;
use crate::client::ServedStatus;

#[derive(Clone, Debug, Default, Deserialize)]
pub struct TelemetrySnapshot {
    pub server: ServerInfo,
    #[serde(default)]
    pub gpu: Option<GpuSample>,
    pub host: HostSample,
    #[serde(default)]
    pub live: LiveCounters,
    pub engine: ServedStatus,
    #[serde(default)]
    pub models: Vec<ModelTelemetry>,
    #[serde(default)]
    pub requests: Vec<RequestRecord>,
}

impl TelemetrySnapshot {
    pub fn resident_model(&self) -> Option<&ModelTelemetry> {
        self.models
            .iter()
            .find(|model| model.state == ModelState::Resident)
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ServerInfo {
    pub version: String,
    pub pid: u32,
    pub uptime_secs: u64,
}

/// Device-wide GPU readings. A sensor the driver does not expose is `None`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct GpuSample {
    pub name: String,
    pub utilization_pct: Option<f32>,
    pub memory_activity_pct: Option<f32>,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub temperature_c: Option<f32>,
    pub power_w: Option<f32>,
    pub power_limit_w: Option<f32>,
    pub fan_pct: Option<f32>,
}

impl GpuSample {
    /// VRAM in use as a fraction of the card's capacity.
    pub fn vram_share(&self) -> f32 {
        share(self.vram_used_bytes, self.vram_total_bytes)
    }
}

/// CPU percentages are shares of the whole machine, 0 to 100.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct HostSample {
    pub logical_cpus: u32,
    pub cpu_pct: Option<f32>,
    pub process_cpu_pct: Option<f32>,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub process_rss_bytes: u64,
}

impl HostSample {
    pub fn ram_used_bytes(&self) -> u64 {
        self.ram_total_bytes
            .saturating_sub(self.ram_available_bytes)
    }

    /// Host memory in use as a fraction of what is installed.
    pub fn ram_share(&self) -> f32 {
        share(self.ram_used_bytes(), self.ram_total_bytes)
    }
}

/// Counters that only grow for the server's lifetime, so rates survive model switches.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct LiveCounters {
    pub decoded_tokens_total: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Resident,
    Loading,
    #[default]
    Idle,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ModelTelemetry {
    pub id: String,
    pub kind: ModelKind,
    #[serde(default)]
    pub family: String,
    pub quant: Option<String>,
    pub state: ModelState,
    pub vram_bytes: u64,
    pub last_load_ms: Option<u64>,
    pub last_used_unix_ms: Option<u64>,
    pub requests_total: u64,
    pub failures_total: u64,
    pub last_tok_s: Option<f64>,
    pub last_job_ms: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestOutcome {
    Ok,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RequestRecord {
    pub model_id: String,
    pub finished_unix_ms: u64,
    pub duration_ms: u64,
    pub outcome: RequestOutcome,
    pub error: Option<String>,
    pub prompt_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub ttft_ms: Option<f64>,
    pub tok_s: Option<f64>,
    pub steps: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frames: Option<u32>,
    pub face_count: Option<u32>,
}
