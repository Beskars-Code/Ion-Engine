//! Live telemetry service: polls `GET /v1/telemetry` once a second and keeps chart history.
//!
//! Views hold the [`TelemetryStore`] entity, observe it, and read the latest
//! snapshot and metric windows. Nothing here loads, unloads or runs a model.

mod history;
mod snapshot;

use std::time::{Duration, Instant};

use gpui::Context;

use crate::client::StudioClient;

pub use history::{Metric, Point};
pub use snapshot::{
    GpuSample, HostSample, LiveCounters, ModelState, ModelTelemetry, RequestOutcome, RequestRecord,
    TelemetrySnapshot,
};

const POLL_INTERVAL: Duration = Duration::from_secs(1);
const BYTES_PER_GIB: f32 = 1024.0 * 1024.0 * 1024.0;
/// A denoising rate needs this much of a run before it means anything.
const MIN_STEP_RATE_SECS: f32 = 0.5;

pub fn gib(bytes: u64) -> f32 {
    bytes as f32 / BYTES_PER_GIB
}

/// `part` as a fraction of `whole`, or zero when there is no whole.
pub fn share(part: u64, whole: u64) -> f32 {
    if whole == 0 {
        return 0.0;
    }
    part as f32 / whole as f32
}

/// Whether the last poll reached a server that reports telemetry.
pub enum Link {
    Connecting,
    Live,
    Down(String),
}

pub struct TelemetryStore {
    snapshot: Option<TelemetrySnapshot>,
    link: Link,
    history: history::History,
    rates: RateTracker,
}

impl TelemetryStore {
    /// Starts polling `client` for as long as the entity lives.
    pub fn new(client: StudioClient, cx: &mut Context<Self>) -> Self {
        cx.spawn(async move |this, cx| {
            loop {
                let request = client.clone();
                let result = cx
                    .background_executor()
                    .spawn(async move { request.telemetry() })
                    .await;
                let alive = this.update(cx, |store, cx| {
                    store.ingest(result, Instant::now());
                    cx.notify();
                });
                if alive.is_err() {
                    break;
                }
                cx.background_executor().timer(POLL_INTERVAL).await;
            }
        })
        .detach();
        Self {
            snapshot: None,
            link: Link::Connecting,
            history: history::History::default(),
            rates: RateTracker::default(),
        }
    }

    /// The latest snapshot, or `None` while the server is unreachable.
    pub fn snapshot(&self) -> Option<&TelemetrySnapshot> {
        self.snapshot.as_ref()
    }

    pub fn link(&self) -> &Link {
        &self.link
    }

    /// The most recent reading, or `None` while the server is unreachable.
    pub fn latest(&self, metric: Metric) -> Option<f32> {
        self.snapshot.as_ref()?;
        self.history.latest(metric)
    }

    pub fn window(&self, metric: Metric, span: Duration) -> Vec<Point> {
        self.history.window(metric, Instant::now(), span)
    }

    fn ingest(&mut self, result: anyhow::Result<TelemetrySnapshot>, at: Instant) {
        match result {
            Ok(snapshot) => {
                self.record(&snapshot, at);
                self.snapshot = Some(snapshot);
                self.link = Link::Live;
            }
            Err(err) => {
                self.snapshot = None;
                self.rates = RateTracker::default();
                self.link = Link::Down(err.to_string());
            }
        }
    }

    fn record(&mut self, snapshot: &TelemetrySnapshot, at: Instant) {
        if let Some(gpu) = &snapshot.gpu {
            self.record_gpu(gpu, at);
        }
        self.record_host(&snapshot.host, at);
        let model_bytes = snapshot
            .resident_model()
            .map_or(0, |model| model.vram_bytes);
        let rates = self.rates.advance(snapshot, at);
        let history = &mut self.history;
        history.record(Metric::VramModel, at, Some(gib(model_bytes)));
        history.record(Metric::DecodeRate, at, rates.decode);
        history.record(Metric::StepRate, at, rates.step);
    }

    fn record_gpu(&mut self, gpu: &GpuSample, at: Instant) {
        let history = &mut self.history;
        history.record(Metric::GpuUtilization, at, gpu.utilization_pct);
        history.record(Metric::GpuMemoryActivity, at, gpu.memory_activity_pct);
        history.record(Metric::VramUsed, at, Some(gib(gpu.vram_used_bytes)));
        history.record(Metric::Temperature, at, gpu.temperature_c);
        history.record(Metric::Power, at, gpu.power_w);
    }

    fn record_host(&mut self, host: &HostSample, at: Instant) {
        let history = &mut self.history;
        history.record(Metric::Cpu, at, host.cpu_pct);
        history.record(Metric::ProcessCpu, at, host.process_cpu_pct);
        history.record(Metric::RamUsed, at, Some(gib(host.ram_used_bytes())));
        history.record(Metric::ProcessRam, at, Some(gib(host.process_rss_bytes)));
    }
}

struct Rates {
    decode: Option<f32>,
    step: Option<f32>,
}

/// Each sampling stage starts its own step counter within a job.
struct DenoiseRun {
    job_id: String,
    stage: String,
    since: Instant,
    first_step: u32,
}

/// Turns the server's ever-growing counters into per-second rates.
#[derive(Default)]
struct RateTracker {
    previous: Option<(Instant, LiveCounters)>,
    denoise: Option<DenoiseRun>,
}

impl RateTracker {
    fn advance(&mut self, snapshot: &TelemetrySnapshot, at: Instant) -> Rates {
        let previous = self.previous.replace((at, snapshot.live));
        let decode =
            previous.and_then(|(then, counters)| decode_rate(counters, snapshot.live, at - then));
        Rates {
            decode,
            step: Some(self.step_rate(snapshot, at)),
        }
    }

    /// Average steps per second since the first poll of the current sampling stage.
    fn step_rate(&mut self, snapshot: &TelemetrySnapshot, at: Instant) -> f32 {
        let denoising = snapshot
            .engine
            .active_job
            .as_ref()
            .filter(|job| job.stage == "denoising" || job.stage.starts_with("sampling_"));
        let Some(job) = denoising else {
            self.denoise = None;
            return 0.0;
        };
        let run = match self.denoise.take() {
            Some(run) if run.job_id == job.job_id && run.stage == job.stage => run,
            _ => DenoiseRun {
                job_id: job.job_id.clone(),
                stage: job.stage.clone(),
                since: at,
                first_step: job.step,
            },
        };
        let elapsed = (at - run.since).as_secs_f32();
        let steps = job.step.saturating_sub(run.first_step) as f32;
        self.denoise = Some(run);
        if elapsed < MIN_STEP_RATE_SECS {
            return 0.0;
        }
        steps / elapsed
    }
}

/// Tokens decoded per second, or `None` when the counter restarted.
fn decode_rate(before: LiveCounters, after: LiveCounters, elapsed: Duration) -> Option<f32> {
    let secs = elapsed.as_secs_f32();
    if secs <= 0.0 {
        return None;
    }
    let decoded = after
        .decoded_tokens_total
        .checked_sub(before.decoded_tokens_total)?;
    Some(decoded as f32 / secs)
}
