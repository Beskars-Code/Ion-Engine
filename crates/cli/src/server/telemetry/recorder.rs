//! Server-lifetime record of model loads and finished requests.
//!
//! It outlives every worker, so per-model stats and the request log survive
//! model switches. Recording never fails and never blocks beyond a short lock.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ion_engine::ProgressStage;
use ion_model::ModelKind;
use serde::Serialize;

use crate::server::hub::is_terminal_status;
use crate::server::metrics::decode_tok_s;
use crate::server::types::JobStatusResponse;

const MAX_LOGGED_REQUESTS: usize = 50;

/// How a recorded request ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Ok,
    Failed,
    Cancelled,
}

/// What one finished request reports; text fields are `None` for media and the reverse.
#[derive(Clone, Debug, Serialize)]
pub struct RequestRecord {
    pub kind: ModelKind,
    pub duration_ms: u64,
    pub outcome: Outcome,
    pub error: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub ttft_ms: Option<f64>,
    pub tok_s: Option<f64>,
    pub steps: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frames: Option<u32>,
    pub face_count: Option<u32>,
}

impl RequestRecord {
    /// A text completion that ran to its finish reason.
    pub fn text_ok(
        started_at: Instant,
        prompt_tokens: u64,
        output_tokens: u64,
        ttft_secs: f64,
        decode_secs: f64,
    ) -> Self {
        Self {
            ttft_ms: Some(ttft_secs * 1e3),
            tok_s: Some(decode_tok_s(output_tokens, decode_secs)),
            ..Self::text_aborted(started_at, prompt_tokens, output_tokens, Outcome::Ok, None)
        }
    }

    /// A text completion that failed or was cancelled after `output_tokens` tokens.
    pub fn text_aborted(
        started_at: Instant,
        prompt_tokens: u64,
        output_tokens: u64,
        outcome: Outcome,
        error: Option<String>,
    ) -> Self {
        Self {
            kind: ModelKind::Text,
            duration_ms: started_at.elapsed().as_millis() as u64,
            outcome,
            error,
            prompt_tokens: Some(prompt_tokens),
            output_tokens: Some(output_tokens),
            ttft_ms: None,
            tok_s: None,
            steps: None,
            width: None,
            height: None,
            frames: None,
            face_count: None,
        }
    }

    /// A media job moving from `previous` to its terminal status, or `None` if
    /// `previous` was already terminal and so already recorded.
    pub fn media(
        kind: ModelKind,
        previous: &JobStatusResponse,
        terminal: &JobStatusResponse,
    ) -> Option<Self> {
        if is_terminal_status(&previous.status) {
            return None;
        }
        let outcome = match terminal.status.as_str() {
            "completed" => Outcome::Ok,
            "cancelled" => Outcome::Cancelled,
            _ => Outcome::Failed,
        };
        let progress = previous
            .progress
            .as_ref()
            .filter(|event| event.stage != ProgressStage::Switching);
        Some(Self {
            kind,
            duration_ms: terminal
                .elapsed_ms
                .or(progress.map(|event| event.elapsed_ms))
                .unwrap_or(0),
            outcome,
            error: terminal.error.clone(),
            prompt_tokens: None,
            output_tokens: None,
            ttft_ms: None,
            tok_s: None,
            // Mesh stages count steps independently. The last one only counts the bake.
            steps: progress
                .filter(|_| kind != ModelKind::Mesh)
                .map(|event| event.total_steps),
            width: terminal.width,
            height: terminal.height,
            frames: terminal.frames,
            face_count: terminal.face_count,
        })
    }

    fn steps_per_s(&self) -> Option<f64> {
        let steps = self.steps.filter(|steps| *steps > 0)?;
        if self.duration_ms == 0 {
            return None;
        }
        Some(f64::from(steps) * 1e3 / self.duration_ms as f64)
    }
}

/// One row of the recent-requests log.
#[derive(Clone, Debug, Serialize)]
pub struct RequestEntry {
    pub seq: u64,
    pub model_id: String,
    pub finished_unix_ms: u64,
    #[serde(flatten)]
    pub record: RequestRecord,
}

/// Everything recorded about one model since the server started.
#[derive(Clone, Debug, Default)]
pub struct ModelStats {
    pub loads_total: u64,
    pub last_load_ms: Option<u64>,
    pub last_used_unix_ms: Option<u64>,
    pub requests_total: u64,
    pub failures_total: u64,
    pub output_tokens_total: u64,
    pub last_tok_s: Option<f64>,
    pub last_ttft_ms: Option<f64>,
    pub last_job_ms: Option<u64>,
    pub last_steps_per_s: Option<f64>,
    pub weight_format: Option<String>,
    pub vram_before_load_bytes: Option<u64>,
}

impl ModelStats {
    fn apply(&mut self, record: &RequestRecord, finished_unix_ms: u64) {
        self.requests_total += 1;
        self.last_used_unix_ms = Some(finished_unix_ms);
        self.output_tokens_total += record.output_tokens.unwrap_or(0);
        if record.outcome == Outcome::Failed {
            self.failures_total += 1;
        }
        if record.outcome != Outcome::Ok {
            return;
        }
        if record.kind == ModelKind::Text {
            self.last_tok_s = record.tok_s;
            self.last_ttft_ms = record.ttft_ms;
            return;
        }
        self.last_job_ms = Some(record.duration_ms);
        self.last_steps_per_s = record.steps_per_s();
    }
}

/// Server-lifetime token counters that advance while requests are in flight.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct LiveCounters {
    pub decoded_tokens_total: u64,
    pub prefill_tokens_total: u64,
}

/// A consistent copy of the recorder's state for one snapshot.
pub struct RecorderView {
    pub loading: Option<String>,
    pub models: HashMap<String, ModelStats>,
    pub requests: Vec<RequestEntry>,
    pub live: LiveCounters,
}

#[derive(Default)]
struct RecorderState {
    loading: Option<String>,
    models: HashMap<String, ModelStats>,
    requests: VecDeque<RequestEntry>,
    recorded: u64,
}

#[derive(Default)]
struct RecorderShared {
    state: Mutex<RecorderState>,
    decoded_tokens: AtomicU64,
    prefill_tokens: AtomicU64,
}

/// Cheap cloneable handle to the server's load and request record.
#[derive(Clone, Default)]
pub struct Recorder {
    shared: Arc<RecorderShared>,
}

impl Recorder {
    /// Counts tokens as the decoder emits them.
    pub fn tokens_decoded(&self, tokens: u64) {
        self.shared
            .decoded_tokens
            .fetch_add(tokens, Ordering::Relaxed);
    }

    /// Counts uncached prompt tokens as prefill processes them.
    pub fn tokens_prefilled(&self, tokens: u64) {
        self.shared
            .prefill_tokens
            .fetch_add(tokens, Ordering::Relaxed);
    }

    /// Marks `model_id` as loading, with device VRAM in use just before the load.
    pub fn load_started(&self, model_id: &str, vram_before_load_bytes: Option<u64>) {
        self.update(|state| {
            state.loading = Some(model_id.to_owned());
            state.model(model_id).vram_before_load_bytes = vram_before_load_bytes;
        });
    }

    /// Records a successful load: how long its weights took when the load read them,
    /// and the engine weight format it reported, if any.
    pub fn load_finished(
        &self,
        model_id: &str,
        weights_load: Option<Duration>,
        weight_format: Option<String>,
    ) {
        self.update(|state| {
            state.clear_loading(model_id);
            let stats = state.model(model_id);
            stats.loads_total += 1;
            stats.last_load_ms = weights_load.map(|elapsed| elapsed.as_millis() as u64);
            stats.last_used_unix_ms = Some(unix_ms_now());
            if weight_format.is_some() {
                stats.weight_format = weight_format;
            }
        });
    }

    /// Clears the loading mark after a failed load.
    pub fn load_failed(&self, model_id: &str) {
        self.update(|state| state.clear_loading(model_id));
    }

    /// Appends a finished request to the log and folds it into its model's stats.
    pub fn record(&self, model_id: &str, record: RequestRecord) {
        let finished_unix_ms = unix_ms_now();
        self.update(|state| {
            state.model(model_id).apply(&record, finished_unix_ms);
            state.recorded += 1;
            state.requests.push_front(RequestEntry {
                seq: state.recorded,
                model_id: model_id.to_owned(),
                finished_unix_ms,
                record,
            });
            state.requests.truncate(MAX_LOGGED_REQUESTS);
        });
    }

    /// Copies the current state, newest request first.
    pub fn view(&self) -> RecorderView {
        let live = LiveCounters {
            decoded_tokens_total: self.shared.decoded_tokens.load(Ordering::Relaxed),
            prefill_tokens_total: self.shared.prefill_tokens.load(Ordering::Relaxed),
        };
        let state = self.lock();
        RecorderView {
            loading: state.loading.clone(),
            models: state.models.clone(),
            requests: state.requests.iter().cloned().collect(),
            live,
        }
    }

    fn update(&self, change: impl FnOnce(&mut RecorderState)) {
        change(&mut self.lock());
    }

    fn lock(&self) -> MutexGuard<'_, RecorderState> {
        self.shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl RecorderState {
    fn model(&mut self, model_id: &str) -> &mut ModelStats {
        self.models.entry(model_id.to_owned()).or_default()
    }

    fn clear_loading(&mut self, model_id: &str) {
        if self.loading.as_deref() == Some(model_id) {
            self.loading = None;
        }
    }
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}
