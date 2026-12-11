//! Dedicated OS thread owning the CUDA context, [`ContinuousScheduler`],
//! [`PagedHybridCache`], and [`DecodeStrategy`].
//!
//! CUDA contexts are thread-local; pinning the engine to one worker thread
//! guarantees safe context affinity while async HTTP tasks queue jobs over a
//! bounded channel and share the GPU through continuous batching and hybrid
//! prefix caching (M4). All worker->HTTP sends are strictly non-blocking so a
//! slow client can never stall the GPU loop (F8).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use ion_engine::{
    ContinuousScheduler, DecodeStrategy, ExpertCacheStats, GenerationRequest, HybridCacheManager,
    KV_PAGE_TOKENS, PagedHybridCache, ProgressStage, SamplingParams, ScheduledBatch, Scheduler,
    SequenceId, SpeculativeStats,
};
use ion_model::{ModelCapability, ModelKind, Tokenizer};
use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use super::metrics::ServerMetrics;
use super::telemetry::{Outcome, Recorder, RequestRecord};
use crate::RuntimeArgs;
use crate::report::print_session;
use crate::session::Session;

const MAX_INFLIGHT_REQUESTS: usize = 256;
const MAX_PENDING_CLIENT_EVENTS: usize = 512;
const DEFAULT_PREFILL_CHUNK_BUDGET: usize = 256;
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);

/// Active media job telemetry included inside `ServerStatusSnapshot`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveJobStatus {
    pub job_id: String,
    pub model_id: String,
    pub stage: ProgressStage,
    pub step: u32,
    pub total_steps: u32,
    pub message: String,
}

/// Live server telemetry returned by `GET /v1/status` for `ion chat`, `ion ui`, and `ion bench`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ServerStatusSnapshot {
    pub model_id: String,
    #[serde(default)]
    pub model_kind: Option<ModelKind>,
    #[serde(default)]
    pub capabilities: Vec<ModelCapability>,
    #[serde(default)]
    pub active_job: Option<ActiveJobStatus>,
    pub architecture: String,
    pub weight_format: String,
    pub device_name: String,
    pub device_sm: String,
    pub max_context: usize,
    pub max_batch: usize,
    pub speculation_depth: u32,
    #[serde(default)]
    pub dflash_planned_device_bytes: u64,
    #[serde(default)]
    pub preload_ple: bool,
    pub total_experts: u64,
    pub resident_experts: u64,
    pub vram_used_bytes: u64,
    #[serde(default)]
    pub vram_total_bytes: u64,
    pub host_pinned_bytes: u64,
    pub requests_total: u64,
    pub active_requests: u64,
    pub active_batch_size: u64,
    #[serde(default)]
    pub prefill_tokens_total: u64,
    pub prompt_tokens_total: u64,
    pub generated_tokens_total: u64,
    pub prefix_cache_hits_total: u64,
    pub prefix_cache_tokens_saved_total: u64,
    pub total_kv_blocks: u64,
    pub free_kv_blocks: u64,
    pub last_ttft_ms: f64,
    pub last_decode_tok_s: f64,
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub expert_promotions: u64,
    pub expert_zero_copy_fallbacks: u64,
    pub expert_pcie_bytes: u64,
    pub spec_steps: u64,
    pub spec_drafted_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub spec_emitted_tokens: u64,
}

pub enum StreamEvent {
    Delta(String),
    Finished {
        prompt_tokens: u32,
        cached_prompt_tokens: u32,
        completion_tokens: u32,
        finish_reason: &'static str,
    },
    Failed(String),
}

pub struct GenerationJob {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    pub stop_strings: Vec<String>,
    pub event_tx: mpsc::Sender<StreamEvent>,
}

impl GenerationJob {
    fn max_new_tokens(&self, max_context: usize) -> u32 {
        self.max_tokens
            .min(max_context.saturating_sub(self.prompt_tokens.len()) as u32)
    }
}

pub enum EnqueueError {
    ContextCapacity {
        required_blocks: usize,
        total_blocks: usize,
    },
    Overloaded,
    Closed,
}

struct QueuedJob {
    job: GenerationJob,
    permit: OwnedSemaphorePermit,
}

#[derive(Clone)]
pub struct WorkerHandle {
    tx: mpsc::Sender<QueuedJob>,
    /// Single global admission semaphore shared across ingress, waiting, active, and draining jobs (F9).
    permits: Arc<Semaphore>,
    pub tokenizer: Arc<Tokenizer>,
    pub model_id: String,
    pub max_context: usize,
    total_kv_blocks: usize,
    pub metrics: Arc<ServerMetrics>,
    pub status: Arc<RwLock<ServerStatusSnapshot>>,
    join: Arc<Mutex<Option<thread::JoinHandle<()>>>>,
}

impl WorkerHandle {
    pub fn spawn(
        spec: String,
        public_model_id: String,
        ordinal: usize,
        runtime_args: RuntimeArgs,
        recorder: Recorder,
    ) -> anyhow::Result<Self> {
        let (job_tx, job_rx) = mpsc::channel(MAX_INFLIGHT_REQUESTS);
        let permits = Arc::new(Semaphore::new(MAX_INFLIGHT_REQUESTS));
        let (ready_tx, ready_rx) = oneshot::channel::<anyhow::Result<WorkerStartup>>();
        let metrics = Arc::new(ServerMetrics::new());
        let worker_metrics = Arc::clone(&metrics);
        let model_id = public_model_id;
        let model_id_bg = model_id.clone();

        let handle = thread::Builder::new()
            .name("ion-gpu-worker".to_owned())
            .spawn(move || {
                // The model opens here: the worker thread owns its GPU context.
                let startup = init_worker(&spec, &model_id_bg, ordinal, runtime_args, recorder);
                run_worker_thread(startup, worker_metrics, ready_tx, job_rx);
            })?;

        let startup = ready_rx
            .blocking_recv()
            .map_err(|_| anyhow::anyhow!("GPU worker exited during startup"))??;

        Ok(Self {
            tx: job_tx,
            permits,
            tokenizer: startup.tokenizer,
            model_id,
            max_context: startup.max_context,
            total_kv_blocks: startup.total_kv_blocks,
            metrics,
            status: startup.status,
            join: Arc::new(Mutex::new(Some(handle))),
        })
    }

    /// Consumes the last owning handle, closes the worker channel, and joins
    /// the GPU thread so all Qwen4 VRAM allocations are released before swapping.
    pub fn shutdown_and_join(self) {
        let join = Arc::clone(&self.join);
        drop(self);
        if let Ok(mut guard) = join.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }

    pub(super) fn uses_qwen4_chat(&self) -> bool {
        self.status.read().expect("status lock").architecture == "Qwen4Moe"
    }

    pub fn enqueue(&self, job: GenerationJob) -> Result<(), EnqueueError> {
        let reserved_tokens = job
            .prompt_tokens
            .len()
            .saturating_add(job.max_new_tokens(self.max_context) as usize);
        let required_blocks = reserved_tokens.div_ceil(KV_PAGE_TOKENS);
        if required_blocks > self.total_kv_blocks {
            return Err(EnqueueError::ContextCapacity {
                required_blocks,
                total_blocks: self.total_kv_blocks,
            });
        }
        let Ok(permit) = Arc::clone(&self.permits).try_acquire_owned() else {
            return Err(EnqueueError::Overloaded);
        };
        self.metrics.request_started();
        match self.tx.try_send(QueuedJob { job, permit }) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.metrics.request_aborted();
                Err(EnqueueError::Overloaded)
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.metrics.request_aborted();
                Err(EnqueueError::Closed)
            }
        }
    }

    pub fn status_snapshot(&self) -> ServerStatusSnapshot {
        let mut snap = self.status.read().expect("status lock").clone();
        self.metrics.fill_status(&mut snap);
        snap
    }
}

struct WorkerStartup {
    tokenizer: Arc<Tokenizer>,
    max_context: usize,
    total_kv_blocks: usize,
    status: Arc<RwLock<ServerStatusSnapshot>>,
}

struct WorkerState {
    strategy: Box<dyn DecodeStrategy>,
    scheduler: ContinuousScheduler,
    cache: PagedHybridCache,
    tokenizer: Arc<Tokenizer>,
    eos_tokens: Vec<u32>,
    /// Reasoning delimiter special tokens (`<think>`, `</think>`) preserved in
    /// streamed text so assistant turns remain readable and re-encode to exact
    /// cached token prefixes across multi-turn conversations.
    preserve_special_tokens: Vec<u32>,
    max_context: usize,
    total_kv_blocks: usize,
    status: Arc<RwLock<ServerStatusSnapshot>>,
    model_id: String,
    recorder: Recorder,
    _context: ion_hal::Context,
}

impl WorkerState {
    fn record_aborted(&self, job: &LiveJob, outcome: Outcome, error: Option<String>) {
        self.recorder.record(
            &self.model_id,
            RequestRecord::text_aborted(
                job.started_at,
                job.prompt_tokens.len() as u64,
                u64::from(job.generated),
                outcome,
                error,
            ),
        );
    }
}

struct LiveJob {
    prompt_tokens: Vec<u32>,
    cached_prompt_tokens: u32,
    max_new_tokens: u32,
    stop_strings: Vec<String>,
    event_tx: mpsc::Sender<StreamEvent>,
    pending_out: VecDeque<StreamEvent>,
    pending_utf8: Vec<u8>,
    holdback: String,
    generated: u32,
    started_at: Instant,
    first_token_at: Option<Instant>,
    finish_reason: Option<&'static str>,
    stopped_by_string: bool,
    disconnected: bool,
    permit: OwnedSemaphorePermit,
}

/// Owns buffered terminal events for a completed/failed job after GPU slots and
/// KV pages have been released, flushing non-blockingly until delivered or cancelled (F8).
struct DrainingJob {
    event_tx: mpsc::Sender<StreamEvent>,
    pending_out: VecDeque<StreamEvent>,
    _permit: OwnedSemaphorePermit,
}

impl DrainingJob {
    /// Flushes queued events without blocking. Returns `true` when still waiting to drain.
    fn poll_flush(&mut self) -> bool {
        while let Some(front) = self.pending_out.pop_front() {
            match self.event_tx.try_send(front) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(item)) => {
                    self.pending_out.push_front(item);
                    return !self.event_tx.is_closed();
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    self.pending_out.clear();
                    return false;
                }
            }
        }
        false
    }
}

impl LiveJob {
    /// Non-blocking enqueue into the HTTP client channel (F8). Buffers up to
    /// `MAX_PENDING_CLIENT_EVENTS` when a slow reader lags; marks disconnected
    /// if the receiver closed or overflows the stall cap.
    fn send_nonblocking(&mut self, ev: StreamEvent) {
        self.flush_pending();
        if self.disconnected {
            return;
        }
        if self.pending_out.is_empty() {
            match self.event_tx.try_send(ev) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(item)) => {
                    self.pending_out.push_back(item);
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    self.disconnected = true;
                }
            }
        } else if self.pending_out.len() < MAX_PENDING_CLIENT_EVENTS {
            self.pending_out.push_back(ev);
        } else {
            self.disconnected = true;
            self.pending_out.clear();
        }
    }

    /// Enqueues a terminal event (final delta, `Finished`, or `Failed`) without
    /// tripping the streaming stall cap so terminal delivery never drops (F8).
    fn send_terminal(&mut self, ev: StreamEvent) {
        self.flush_pending();
        if self.disconnected || self.event_tx.is_closed() {
            self.disconnected = true;
            return;
        }
        if self.pending_out.is_empty() {
            match self.event_tx.try_send(ev) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(item)) => {
                    self.pending_out.push_back(item);
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    self.disconnected = true;
                }
            }
        } else {
            self.pending_out.push_back(ev);
        }
    }

    fn flush_pending(&mut self) {
        while let Some(front) = self.pending_out.pop_front() {
            match self.event_tx.try_send(front) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(item)) => {
                    self.pending_out.push_front(item);
                    break;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    self.disconnected = true;
                    self.pending_out.clear();
                    break;
                }
            }
        }
    }

    /// Transfers any unsent terminal events into `draining` so they survive GPU
    /// resource release until delivered to the HTTP stream or cancelled (F8).
    fn finish_into(mut self, draining: &mut Vec<DrainingJob>) {
        self.flush_pending();
        if !self.disconnected && !self.pending_out.is_empty() && !self.event_tx.is_closed() {
            draining.push(DrainingJob {
                event_tx: self.event_tx,
                pending_out: self.pending_out,
                _permit: self.permit,
            });
        }
    }
}

fn init_worker(
    spec: &str,
    public_model_id: &str,
    ordinal: usize,
    runtime_args: RuntimeArgs,
    recorder: Recorder,
) -> anyhow::Result<WorkerState> {
    let session = Session::open(spec, ordinal, &runtime_args)?;
    print_session(&session);
    let tokenizer = Arc::new(session.model.load_tokenizer()?);
    let mut eos_tokens = session.model.architecture.config().eos_token_ids.clone();
    for tok in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tokenizer.special_token_id(tok)
            && !eos_tokens.contains(&id)
        {
            eos_tokens.push(id);
        }
    }
    let mut preserve_special_tokens = Vec::new();
    for tok in ["<think>", "</think>"] {
        if let Some(id) = tokenizer.special_token_id(tok)
            && !preserve_special_tokens.contains(&id)
        {
            preserve_special_tokens.push(id);
        }
    }
    let config = session.model.architecture.config();
    let arch_name = config.architecture.to_owned();
    let layout = config.state_layout();
    let max_context = runtime_args.context.min(config.max_context) as usize;
    let snapshot_bytes = (layout.recurrent_elements_per_sequence() * 4).max(1);
    let block_bytes = ((layout.kv_elements_per_token() as f64
        * KV_PAGE_TOKENS as f64
        * session.plan.kv_precision.bytes_per_element()) as u64)
        .max(1);

    let mut initial_status = ServerStatusSnapshot {
        model_id: public_model_id.to_owned(),
        architecture: arch_name,
        weight_format: session.plan.weight_description(),
        device_name: session.device.name.clone(),
        device_sm: session.device.sm.to_string(),
        max_context,
        speculation_depth: session.plan.speculation_depth,
        dflash_planned_device_bytes: session.plan.dflash_bytes,
        preload_ple: runtime_args.preload_ple,
        total_experts: session.plan.experts.total_experts,
        resident_experts: session.plan.experts.resident_experts,
        vram_total_bytes: session.device.vram_bytes,
        ..Default::default()
    };
    let (autotune, _) = session.ensure_autotune();
    let (context, strategy) = session.into_strategy(max_context as u64, &autotune)?;
    let max_batch = strategy.max_batch();
    let max_snapshots = strategy.max_snapshots();
    let total_kv_blocks = strategy.total_kv_blocks().max(1);
    let cache = PagedHybridCache::new(total_kv_blocks, max_snapshots, snapshot_bytes, block_bytes);
    let scheduler = ContinuousScheduler::new(max_batch as u32, DEFAULT_PREFILL_CHUNK_BUDGET);

    initial_status.max_batch = max_batch;
    initial_status.vram_used_bytes = strategy.vram_used_bytes() as u64;
    initial_status.host_pinned_bytes = strategy.host_pinned_bytes() as u64;
    initial_status.total_kv_blocks = total_kv_blocks as u64;
    initial_status.free_kv_blocks = cache.free_kv_blocks() as u64;

    Ok(WorkerState {
        strategy,
        scheduler,
        cache,
        tokenizer,
        eos_tokens,
        preserve_special_tokens,
        max_context,
        total_kv_blocks,
        status: Arc::new(RwLock::new(initial_status)),
        model_id: public_model_id.to_owned(),
        recorder,
        _context: context,
    })
}

fn run_worker_thread(
    startup: anyhow::Result<WorkerState>,
    metrics: Arc<ServerMetrics>,
    ready_tx: oneshot::Sender<anyhow::Result<WorkerStartup>>,
    mut job_rx: mpsc::Receiver<QueuedJob>,
) {
    let mut state = match startup {
        Ok(state) => {
            sync_telemetry(&state, &metrics);
            let _ = ready_tx.send(Ok(WorkerStartup {
                tokenizer: Arc::clone(&state.tokenizer),
                max_context: state.max_context,
                total_kv_blocks: state.total_kv_blocks,
                status: Arc::clone(&state.status),
            }));
            state
        }
        Err(error) => {
            let _ = ready_tx.send(Err(error));
            return;
        }
    };

    let mut next_seq_id = 1u64;
    let mut live_jobs: HashMap<SequenceId, LiveJob> = HashMap::new();
    let mut draining: Vec<DrainingJob> = Vec::new();
    let mut channel_closed = false;
    let mut shutdown_started: Option<Instant> = None;

    loop {
        draining.retain_mut(DrainingJob::poll_flush);
        if !drain_incoming(
            &mut state,
            &mut live_jobs,
            &mut draining,
            &metrics,
            &mut next_seq_id,
            &mut job_rx,
            &mut channel_closed,
        ) {
            break;
        }
        if channel_closed {
            let started = *shutdown_started.get_or_insert_with(Instant::now);
            if started.elapsed() >= SHUTDOWN_DRAIN_TIMEOUT {
                // Bounded shutdown drain: release GPU allocations even if a stalled
                // HTTP reader stopped consuming buffered response events.
                for (id, job) in live_jobs.drain() {
                    state.scheduler.cancel(id, &mut state.cache);
                    state.strategy.release_sequence(id);
                    metrics.request_aborted();
                    state.record_aborted(&job, Outcome::Cancelled, None);
                }
                draining.clear();
                break;
            }
        }
        flush_and_cancel_disconnected(&mut state, &mut live_jobs, &mut draining, &metrics);
        admit_and_register(&mut state, &mut live_jobs, &mut draining, &metrics);

        let Some(batch) = state.scheduler.schedule_active() else {
            sync_telemetry(&state, &metrics);
            if !live_jobs.is_empty() || !draining.is_empty() {
                thread::sleep(Duration::from_millis(1));
            }
            continue;
        };
        execute_scheduled_batch(&mut state, &mut live_jobs, &mut draining, &metrics, &batch);
        draining.retain_mut(DrainingJob::poll_flush);
        sync_telemetry(&state, &metrics);
    }
}

/// Pulls queued HTTP jobs bounded by the shared global semaphore permit (F9).
/// Returns `false` when idle (no active/draining jobs) and the channel is closed.
fn drain_incoming(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    draining: &mut Vec<DrainingJob>,
    metrics: &ServerMetrics,
    next_seq_id: &mut u64,
    job_rx: &mut mpsc::Receiver<QueuedJob>,
    channel_closed: &mut bool,
) -> bool {
    if state.scheduler.is_idle() && live_jobs.is_empty() && draining.is_empty() {
        if *channel_closed {
            return false;
        }
        match job_rx.blocking_recv() {
            Some(job) => submit_job(state, live_jobs, draining, metrics, next_seq_id, job),
            None => return false,
        }
    }
    while !*channel_closed {
        match job_rx.try_recv() {
            Ok(job) => submit_job(state, live_jobs, draining, metrics, next_seq_id, job),
            Err(mpsc::error::TryRecvError::Empty) => break,
            Err(mpsc::error::TryRecvError::Disconnected) => {
                *channel_closed = true;
                break;
            }
        }
    }
    true
}

fn flush_and_cancel_disconnected(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    draining: &mut Vec<DrainingJob>,
    metrics: &ServerMetrics,
) {
    draining.retain_mut(DrainingJob::poll_flush);
    let mut disconnected = Vec::new();
    for (&id, job) in live_jobs.iter_mut() {
        job.flush_pending();
        if job.disconnected || job.event_tx.is_closed() {
            disconnected.push(id);
        }
    }
    for id in disconnected {
        state.scheduler.cancel(id, &mut state.cache);
        state.strategy.release_sequence(id);
        metrics.request_aborted();
        if let Some(job) = live_jobs.remove(&id) {
            state.record_aborted(&job, Outcome::Cancelled, None);
        }
    }
}

/// Admits waiting requests and registers them on GPU BEFORE scheduling any
/// prefill chunks so a failed admission cannot corrupt surviving cursors (F10).
fn admit_and_register(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    draining: &mut Vec<DrainingJob>,
    metrics: &ServerMetrics,
) {
    for admitted in state.scheduler.admit_waiting(&mut state.cache) {
        let id = admitted.request.id;
        let cached_tokens = admitted
            .prefix_hit
            .as_ref()
            .map_or(0, |hit| hit.tokens as u32);
        if let Some(job) = live_jobs.get_mut(&id) {
            job.cached_prompt_tokens = cached_tokens;
        }
        let reg_res = state
            .strategy
            .register_sequence_with_prefix(admitted.request, admitted.prefix_hit.as_ref())
            .and_then(|()| {
                if let Some(blocks) = state.cache.sequence_blocks(id) {
                    state.strategy.set_sequence_kv_blocks(id, blocks)?;
                }
                if let Some((src, dst, rem)) = state.cache.take_pending_tail_copy(id) {
                    state.strategy.copy_kv_tail_page(src, dst, rem)?;
                }
                Ok(())
            });
        if let Err(err) = reg_res {
            state.scheduler.cancel(id, &mut state.cache);
            state.strategy.release_sequence(id);
            if let Some(mut job) = live_jobs.remove(&id) {
                metrics.request_aborted();
                state.record_aborted(&job, Outcome::Failed, Some(err.to_string()));
                job.send_terminal(StreamEvent::Failed(err.to_string()));
                job.finish_into(draining);
            }
        }
    }
}

fn execute_scheduled_batch(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    draining: &mut Vec<DrainingJob>,
    metrics: &ServerMetrics,
    batch: &ScheduledBatch,
) {
    let step_out = match state.strategy.step(batch) {
        Ok(out) => out,
        Err(err) => {
            fail_batch(state, live_jobs, draining, metrics, batch, &err.to_string());
            return;
        }
    };
    if !batch.prefill.is_empty() {
        let prefilled = batch
            .prefill
            .iter()
            .map(|chunk| chunk.tokens.len() as u64)
            .sum();
        metrics.record_prefill(prefilled);
        state.recorder.tokens_prefilled(prefilled);
    }
    snapshot_prefill_boundaries(state, live_jobs, batch);
    let mut to_close = dispatch_emitted_tokens(state, live_jobs, &step_out.tokens);
    snapshot_completed_turns(state, live_jobs, &to_close);
    state.scheduler.complete(&step_out, &mut state.cache);
    for id in state.scheduler.take_finished() {
        if !to_close.contains(&id) {
            to_close.push(id);
        }
    }
    finalize_closed_jobs(state, live_jobs, draining, metrics, to_close);
}

/// Captures exact end-of-turn GPU hybrid state (GDN + QSA KV + MTP KV) for every
/// normally completing sequence before its KV blocks are released, giving multi-turn
/// chats and agentic loops near-100% prefix cache hits on follow-up turns.
fn snapshot_completed_turns(
    state: &mut WorkerState,
    live_jobs: &HashMap<SequenceId, LiveJob>,
    to_close: &[SequenceId],
) {
    for &id in to_close {
        let Some(job) = live_jobs.get(&id) else {
            continue;
        };
        if job.disconnected || job.event_tx.is_closed() {
            continue;
        }
        let Some(committed) = state.strategy.committed_tokens(id).map(<[u32]>::to_vec) else {
            continue;
        };
        if committed.is_empty() {
            continue;
        }
        let mut probe = Vec::with_capacity(committed.len() + 1);
        probe.extend_from_slice(&committed);
        probe.push(0);
        if state
            .cache
            .lookup_prefix(&probe)
            .is_some_and(|hit| hit.tokens >= committed.len())
        {
            continue;
        }
        if let Ok(snap) = state.cache.snapshot(id) {
            if state.strategy.save_prefix_snapshot(id, snap).is_ok() {
                state.cache.register_prefix_snapshot(id, &committed, snap);
            } else {
                state.cache.register_prefix_snapshot(id, &[], snap);
            }
        }
    }
}

fn fail_batch(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    draining: &mut Vec<DrainingJob>,
    metrics: &ServerMetrics,
    batch: &ScheduledBatch,
    msg: &str,
) {
    let affected: Vec<SequenceId> = batch
        .prefill
        .iter()
        .map(|c| c.id)
        .chain(batch.decode.iter().copied())
        .collect();
    for id in affected {
        state.scheduler.cancel(id, &mut state.cache);
        state.strategy.release_sequence(id);
        if let Some(mut job) = live_jobs.remove(&id) {
            metrics.request_aborted();
            state.record_aborted(&job, Outcome::Failed, Some(msg.to_owned()));
            job.send_terminal(StreamEvent::Failed(msg.to_owned()));
            job.finish_into(draining);
        }
    }
}

fn snapshot_prefill_boundaries(
    state: &mut WorkerState,
    live_jobs: &HashMap<SequenceId, LiveJob>,
    batch: &ScheduledBatch,
) {
    for chunk in &batch.prefill {
        let end = chunk.tokens.end;
        if end == 0 || end % KV_PAGE_TOKENS != 0 {
            continue;
        }
        let Some(job) = live_jobs.get(&chunk.id) else {
            continue;
        };
        if end >= job.prompt_tokens.len() {
            continue;
        }
        if state
            .cache
            .contains_prefix_snapshot(&job.prompt_tokens[..end])
        {
            continue;
        }
        if let Ok(snap) = state.cache.snapshot(chunk.id) {
            if state.strategy.save_prefix_snapshot(chunk.id, snap).is_ok() {
                state
                    .cache
                    .register_prefix_snapshot(chunk.id, &job.prompt_tokens[..end], snap);
            } else {
                state.cache.register_prefix_snapshot(chunk.id, &[], snap);
            }
        }
    }
}

fn dispatch_emitted_tokens(
    state: &WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    emitted_all: &[(SequenceId, Vec<u32>)],
) -> Vec<SequenceId> {
    let mut to_close = Vec::new();
    for (id, emitted) in emitted_all {
        let Some(job) = live_jobs.get_mut(id) else {
            continue;
        };
        if job.first_token_at.is_none() {
            job.first_token_at = Some(Instant::now());
        }
        for &tok in emitted {
            if state.eos_tokens.contains(&tok) {
                job.finish_reason = Some("stop");
                break;
            }
            job.generated += 1;
            state.recorder.tokens_decoded(1);
            let skip_special = !state.preserve_special_tokens.contains(&tok);
            let piece =
                state
                    .tokenizer
                    .decode_stream_step(&mut job.pending_utf8, tok, skip_special);
            match push_with_stop_holdback(&mut job.holdback, &piece, &job.stop_strings) {
                HoldbackAction::Emit(out) => {
                    let hit_limit = job.generated >= job.max_new_tokens;
                    if !out.is_empty() {
                        if hit_limit {
                            job.send_terminal(StreamEvent::Delta(out));
                        } else {
                            job.send_nonblocking(StreamEvent::Delta(out));
                        }
                    }
                    if job.disconnected {
                        break;
                    }
                }
                HoldbackAction::Stopped(before_stop) => {
                    if !before_stop.is_empty() {
                        job.send_terminal(StreamEvent::Delta(before_stop));
                    }
                    job.holdback.clear();
                    job.pending_utf8.clear();
                    job.stopped_by_string = true;
                    job.finish_reason = Some("stop");
                    break;
                }
            }
            if job.generated >= job.max_new_tokens {
                job.finish_reason = Some("length");
                break;
            }
        }
        if job.disconnected || job.finish_reason.is_some() {
            to_close.push(*id);
        }
    }
    to_close
}

fn finalize_closed_jobs(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    draining: &mut Vec<DrainingJob>,
    metrics: &ServerMetrics,
    to_close: Vec<SequenceId>,
) {
    for id in to_close {
        state.scheduler.cancel(id, &mut state.cache);
        state.strategy.release_sequence(id);
        let Some(mut job) = live_jobs.remove(&id) else {
            continue;
        };
        if job.disconnected || job.event_tx.is_closed() {
            metrics.request_aborted();
            state.record_aborted(&job, Outcome::Cancelled, None);
            continue;
        }
        let mut finish_reason = job.finish_reason.unwrap_or("length");
        if !job.stopped_by_string {
            if !job.pending_utf8.is_empty() {
                job.holdback
                    .push_str(&String::from_utf8_lossy(&job.pending_utf8));
                job.pending_utf8.clear();
            }
            let final_text = match find_earliest_stop(&job.holdback, &job.stop_strings) {
                Some(pos) => {
                    finish_reason = "stop";
                    job.holdback[..pos].to_owned()
                }
                None => std::mem::take(&mut job.holdback),
            };
            if !final_text.is_empty() {
                job.send_terminal(StreamEvent::Delta(final_text));
            }
        }
        let now = Instant::now();
        let first_at = job.first_token_at.unwrap_or(now);
        let ttft_secs = first_at
            .saturating_duration_since(job.started_at)
            .as_secs_f64();
        let decode_secs = now.saturating_duration_since(first_at).as_secs_f64();
        let prompt_len = job.prompt_tokens.len() as u32;
        let cached_prompt_tokens = job.cached_prompt_tokens;
        let generated = job.generated;
        state.recorder.record(
            &state.model_id,
            RequestRecord::text_ok(
                job.started_at,
                u64::from(prompt_len),
                u64::from(generated),
                ttft_secs,
                decode_secs,
            ),
        );
        job.send_terminal(StreamEvent::Finished {
            prompt_tokens: prompt_len,
            cached_prompt_tokens,
            completion_tokens: generated,
            finish_reason,
        });
        job.finish_into(draining);
        metrics.request_finished(
            u64::from(prompt_len),
            u64::from(generated),
            ttft_secs,
            decode_secs,
        );
    }
}

fn sync_telemetry(state: &WorkerState, metrics: &ServerMetrics) {
    metrics.update_cache_metrics(
        state.cache.prefix_hits_total(),
        state.cache.prefix_tokens_saved_total(),
        state.cache.free_kv_blocks() as u64,
        state.scheduler.active_count() as u64,
    );
    let ec: ExpertCacheStats = state.strategy.expert_cache_stats().unwrap_or_default();
    let ss: SpeculativeStats = state.strategy.speculative_stats().unwrap_or_default();
    if let Ok(mut snap) = state.status.write() {
        snap.vram_used_bytes = state.strategy.vram_used_bytes() as u64;
        snap.host_pinned_bytes = state.strategy.host_pinned_bytes() as u64;
        snap.total_kv_blocks = state.total_kv_blocks as u64;
        snap.free_kv_blocks = state.cache.free_kv_blocks() as u64;
        snap.expert_hits = ec.hits;
        snap.expert_misses = ec.misses;
        snap.expert_promotions = ec.promotions;
        snap.expert_zero_copy_fallbacks = ec.zero_copy_fallbacks;
        snap.expert_pcie_bytes = ec.pcie_bytes;
        snap.spec_steps = ss.steps;
        snap.spec_drafted_tokens = ss.drafted_tokens;
        snap.spec_accepted_tokens = ss.accepted_tokens;
        snap.spec_emitted_tokens = ss.emitted_tokens;
    }
}

fn submit_job(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    draining: &mut Vec<DrainingJob>,
    metrics: &ServerMetrics,
    next_seq_id: &mut u64,
    queued: QueuedJob,
) {
    let QueuedJob { job, permit } = queued;
    let prompt_len = job.prompt_tokens.len();
    let unstarted = |outcome, error| {
        RequestRecord::text_aborted(Instant::now(), prompt_len as u64, 0, outcome, error)
    };
    if job.event_tx.is_closed() {
        metrics.request_aborted();
        state
            .recorder
            .record(&state.model_id, unstarted(Outcome::Cancelled, None));
        return;
    }
    let max_new_tokens = job.max_new_tokens(state.max_context);
    if max_new_tokens == 0 {
        let ev = StreamEvent::Finished {
            prompt_tokens: prompt_len as u32,
            cached_prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason: "length",
        };
        if let Err(mpsc::error::TrySendError::Full(item)) = job.event_tx.try_send(ev) {
            draining.push(DrainingJob {
                event_tx: job.event_tx,
                pending_out: VecDeque::from([item]),
                _permit: permit,
            });
        }
        metrics.request_finished(prompt_len as u64, 0, 0.0, 0.0);
        state.recorder.record(
            &state.model_id,
            RequestRecord::text_ok(Instant::now(), prompt_len as u64, 0, 0.0, 0.0),
        );
        return;
    }

    let seq_id = SequenceId(*next_seq_id);
    *next_seq_id += 1;
    let request = GenerationRequest {
        id: seq_id,
        prompt: job.prompt_tokens.clone(),
        max_new_tokens,
        sampling: job.sampling,
        stop_tokens: state.eos_tokens.clone(),
    };
    if let Err(err) = state.scheduler.submit(request) {
        metrics.request_aborted();
        state.recorder.record(
            &state.model_id,
            unstarted(Outcome::Failed, Some(err.to_string())),
        );
        let ev = StreamEvent::Failed(err.to_string());
        if let Err(mpsc::error::TrySendError::Full(item)) = job.event_tx.try_send(ev) {
            draining.push(DrainingJob {
                event_tx: job.event_tx,
                pending_out: VecDeque::from([item]),
                _permit: permit,
            });
        }
        return;
    }
    live_jobs.insert(
        seq_id,
        LiveJob {
            prompt_tokens: job.prompt_tokens,
            cached_prompt_tokens: 0,
            max_new_tokens,
            stop_strings: job.stop_strings,
            event_tx: job.event_tx,
            pending_out: VecDeque::new(),
            pending_utf8: Vec::new(),
            holdback: String::new(),
            generated: 0,
            started_at: Instant::now(),
            first_token_at: None,
            finish_reason: None,
            stopped_by_string: false,
            disconnected: false,
            permit,
        },
    );
}

enum HoldbackAction {
    Emit(String),
    Stopped(String),
}

fn push_with_stop_holdback(
    holdback: &mut String,
    piece: &str,
    stop_strings: &[String],
) -> HoldbackAction {
    holdback.push_str(piece);
    if stop_strings.is_empty() {
        return HoldbackAction::Emit(std::mem::take(holdback));
    }
    if let Some(pos) = find_earliest_stop(holdback, stop_strings) {
        return HoldbackAction::Stopped(holdback[..pos].to_owned());
    }
    let keep_from = safe_flush_boundary(holdback, stop_strings);
    if keep_from == 0 {
        return HoldbackAction::Emit(String::new());
    }
    let emit = holdback[..keep_from].to_owned();
    holdback.drain(..keep_from);
    HoldbackAction::Emit(emit)
}

fn find_earliest_stop(text: &str, stop_strings: &[String]) -> Option<usize> {
    stop_strings
        .iter()
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}

fn safe_flush_boundary(text: &str, stop_strings: &[String]) -> usize {
    let max_stop = stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_stop <= 1 {
        return text.len();
    }
    let scan_start = text.len().saturating_sub(max_stop - 1);
    for (idx, _) in text.char_indices() {
        if idx < scan_start {
            continue;
        }
        let suffix = &text[idx..];
        if stop_strings
            .iter()
            .any(|stop| stop.len() > suffix.len() && stop.starts_with(suffix))
        {
            return idx;
        }
    }
    text.len()
}
