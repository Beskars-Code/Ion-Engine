use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use ion_engine::{
    ContinuousScheduler, DecodeStrategy, ExpertCacheStats, GenerationRequest, HybridCacheManager,
    KV_PAGE_TOKENS, PagedHybridCache, PrefillChunk, SamplingParams, ScheduledBatch, Scheduler,
    SequenceId, SpeculativeStats,
};
use ion_model::Tokenizer;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot};

use super::prefix_cache::{DiskPrefixCache, snapshot_completed_turns, snapshot_prefill_boundaries};
use super::stream::{LiveJob, dispatch_emitted_tokens, send_single_event};
use super::{QueuedJob, ServerStatusSnapshot, StreamEvent};
use crate::RuntimeArgs;
use crate::report::print_session;
use crate::server::metrics::ServerMetrics;
use crate::server::telemetry::{Outcome, Recorder, RequestRecord};
use crate::session::Session;

const DEFAULT_PREFILL_CHUNK_BUDGET: usize = 256;
const SINGLE_SEQUENCE_PREFILL_CHUNK_BUDGET: usize = 512;
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);
const STATUS_INTERVAL: Duration = Duration::from_millis(100);

pub(super) struct WorkerStartup {
    pub(super) tokenizer: Arc<Tokenizer>,
    pub(super) vocab_size: u32,
    pub(super) preserve_special_tokens: Arc<[u32]>,
    pub(super) max_context: usize,
    pub(super) total_kv_blocks: usize,
    pub(super) status: Arc<RwLock<ServerStatusSnapshot>>,
}

pub(super) struct WorkerState {
    pub(super) strategy: Box<dyn DecodeStrategy>,
    scheduler: ContinuousScheduler,
    pub(super) cache: PagedHybridCache,
    disk_prefix_cache: Option<DiskPrefixCache>,
    pub(super) tokenizer: Arc<Tokenizer>,
    vocab_size: u32,
    pub(super) eos_tokens: Vec<u32>,
    pub(super) preserve_special_tokens: Arc<[u32]>,
    max_context: usize,
    total_kv_blocks: usize,
    status: Arc<RwLock<ServerStatusSnapshot>>,
    pub(super) model_id: String,
    pub(super) recorder: Recorder,
    _context: ion_hal::Context,
}

impl WorkerState {
    fn release(&mut self, id: SequenceId) {
        self.scheduler.cancel(id, &mut self.cache);
        self.strategy.release_sequence(id);
    }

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

pub(super) fn init_worker(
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
    let vocab_size = config.vocab_size;
    let arch_name = config.architecture.to_owned();
    let layout = config.state_layout();
    let max_context = runtime_args.context.min(config.max_context) as usize;
    let disk_prefix_cache = DiskPrefixCache::new(&runtime_args, &session, max_context)
        .unwrap_or_else(|err| {
            eprintln!("prefix cache       disabled: {err}");
            None
        });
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
    let (context, mut strategy) = session.into_strategy(max_context as u64, &autotune)?;
    warm_up(strategy.as_mut(), max_context, &tokenizer)?;
    let max_batch = strategy.max_batch();
    let max_snapshots = strategy.max_snapshots();
    let total_kv_blocks = strategy.total_kv_blocks().max(1);
    let cache = PagedHybridCache::new(total_kv_blocks, max_snapshots, snapshot_bytes, block_bytes);
    let scheduler = ContinuousScheduler::new(max_batch as u32, DEFAULT_PREFILL_CHUNK_BUDGET)
        .with_single_sequence_chunk_budget(SINGLE_SEQUENCE_PREFILL_CHUNK_BUDGET)
        .with_interleaved_steps(strategy.max_tokens_per_step() > 1);

    initial_status.max_batch = max_batch;
    initial_status.vram_used_bytes = strategy.vram_used_bytes() as u64;
    initial_status.host_pinned_bytes = strategy.host_pinned_bytes() as u64;
    initial_status.total_kv_blocks = total_kv_blocks as u64;
    initial_status.free_kv_blocks = cache.free_kv_blocks() as u64;

    Ok(WorkerState {
        strategy,
        scheduler,
        cache,
        disk_prefix_cache,
        tokenizer,
        vocab_size,
        eos_tokens,
        preserve_special_tokens: preserve_special_tokens.into(),
        max_context,
        total_kv_blocks,
        status: Arc::new(RwLock::new(initial_status)),
        model_id: public_model_id.to_owned(),
        recorder,
        _context: context,
    })
}

fn warm_up(
    strategy: &mut dyn DecodeStrategy,
    max_context: usize,
    tokenizer: &Tokenizer,
) -> anyhow::Result<()> {
    let mut prompt = tokenizer.encode("List the numbers from one to ten.");
    prompt.truncate(max_context / 2);
    if prompt.is_empty() {
        return Ok(());
    }
    let prompt_len = prompt.len();
    let max_new_tokens = (max_context - prompt_len).min(32);
    let id = SequenceId(0);
    strategy.register_sequence(GenerationRequest {
        id,
        prompt,
        max_new_tokens: max_new_tokens as u32,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
    })?;
    let result = (|| {
        let mut batch = ScheduledBatch {
            prefill: vec![PrefillChunk {
                id,
                tokens: 0..prompt_len,
            }],
            decode: Vec::new(),
        };
        let mut generated = 0;
        while generated < max_new_tokens {
            let output = strategy.step(&batch)?;
            let emitted: usize = output.tokens.iter().map(|(_, tokens)| tokens.len()).sum();
            anyhow::ensure!(emitted > 0, "server warmup emitted no tokens");
            generated += emitted;
            if batch.decode.is_empty() {
                batch.prefill.clear();
                batch.decode.push(id);
            }
        }
        Ok(())
    })();
    strategy.release_sequence(id);
    strategy.reset_expert_cache_stats();
    strategy.reset_speculative_stats();
    result
}

pub(super) fn run_worker_thread(
    startup: anyhow::Result<WorkerState>,
    metrics: Arc<ServerMetrics>,
    ready_tx: oneshot::Sender<anyhow::Result<WorkerStartup>>,
    mut job_rx: mpsc::Receiver<QueuedJob>,
    io_runtime: Handle,
) {
    let mut state = match startup {
        Ok(state) => state,
        Err(error) => {
            let _ = ready_tx.send(Err(error));
            return;
        }
    };
    sync_telemetry(&state, &metrics);
    if ready_tx
        .send(Ok(WorkerStartup {
            tokenizer: Arc::clone(&state.tokenizer),
            vocab_size: state.vocab_size,
            preserve_special_tokens: Arc::clone(&state.preserve_special_tokens),
            max_context: state.max_context,
            total_kv_blocks: state.total_kv_blocks,
            status: Arc::clone(&state.status),
        }))
        .is_err()
    {
        return;
    }

    let mut next_seq_id = 1;
    let mut live_jobs = HashMap::new();
    let mut shutdown_started = None;
    let mut last_status_at = Instant::now();
    let mut last_active_count = 0;

    loop {
        if live_jobs.is_empty() {
            let Some(job) = job_rx.blocking_recv() else {
                break;
            };
            submit_job(
                &mut state,
                &mut live_jobs,
                &io_runtime,
                &metrics,
                &mut next_seq_id,
                job,
            );
        }
        while shutdown_started.is_none() {
            match job_rx.try_recv() {
                Ok(job) => submit_job(
                    &mut state,
                    &mut live_jobs,
                    &io_runtime,
                    &metrics,
                    &mut next_seq_id,
                    job,
                ),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    shutdown_started = Some(Instant::now())
                }
            }
        }
        if shutdown_started.is_some_and(|start| start.elapsed() >= SHUTDOWN_DRAIN_TIMEOUT) {
            for (id, job) in live_jobs.drain() {
                state.release(id);
                metrics.request_aborted();
                state.record_aborted(&job, Outcome::Cancelled, None);
            }
            break;
        }

        live_jobs.retain(|&id, job| {
            if !job.is_disconnected() {
                job.flush_pending();
            }
            if job.is_disconnected() {
                state.release(id);
                metrics.request_aborted();
                state.record_aborted(job, Outcome::Cancelled, None);
                return false;
            }
            true
        });
        let admitted = admit_and_register(&mut state, &mut live_jobs, &io_runtime, &metrics);
        if let Some(batch) = state.scheduler.schedule_active() {
            execute_scheduled_batch(&mut state, &mut live_jobs, &io_runtime, &metrics, &batch);
        } else if !admitted && let Some(id) = live_jobs.keys().min_by_key(|id| id.0).copied() {
            abort_job(
                &mut state,
                &mut live_jobs,
                &metrics,
                &io_runtime,
                id,
                "unable to reserve KV cache for request".to_owned(),
            );
        }
        let active_count = state.scheduler.active_count();
        if active_count != last_active_count || last_status_at.elapsed() >= STATUS_INTERVAL {
            sync_telemetry(&state, &metrics);
            last_active_count = active_count;
            last_status_at = Instant::now();
        }
    }
}

fn abort_job(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    metrics: &ServerMetrics,
    io_runtime: &Handle,
    id: SequenceId,
    error: String,
) {
    state.release(id);
    let Some(mut job) = live_jobs.remove(&id) else {
        return;
    };
    metrics.request_aborted();
    if job.is_disconnected() {
        state.record_aborted(&job, Outcome::Cancelled, None);
    } else {
        state.record_aborted(&job, Outcome::Failed, Some(error.clone()));
        job.send_terminal(StreamEvent::Failed(error));
        job.drain(io_runtime);
    }
}

fn admit_and_register(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    io_runtime: &Handle,
    metrics: &ServerMetrics,
) -> bool {
    let admitted = state.scheduler.admit_waiting(&mut state.cache);
    let made_progress = !admitted.is_empty();
    for admitted in admitted {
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
            abort_job(state, live_jobs, metrics, io_runtime, id, err.to_string());
        }
    }
    made_progress
}

fn execute_scheduled_batch(
    state: &mut WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    io_runtime: &Handle,
    metrics: &ServerMetrics,
    batch: &ScheduledBatch,
) {
    let step_out = match state.strategy.step(batch) {
        Ok(out) => out,
        Err(err) => {
            let msg = err.to_string();
            for id in batch
                .prefill
                .iter()
                .map(|chunk| chunk.id)
                .chain(batch.decode.iter().copied())
            {
                abort_job(state, live_jobs, metrics, io_runtime, id, msg.clone());
            }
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
    for id in to_close {
        state.release(id);
        if let Some(job) = live_jobs.remove(&id) {
            if job.is_disconnected() {
                metrics.request_aborted();
                state.record_aborted(&job, Outcome::Cancelled, None);
            } else {
                if let (Some(disk), Some(storage)) = (
                    &mut state.disk_prefix_cache,
                    state.strategy.prefix_snapshot_storage(),
                ) && let Err(err) = disk.save(&state.cache, storage, &job.prompt_tokens)
                {
                    eprintln!("prefix cache       save skipped: {err}");
                }
                job.finish(state, metrics, io_runtime);
            }
        }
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
    io_runtime: &Handle,
    metrics: &ServerMetrics,
    next_seq_id: &mut u64,
    queued: QueuedJob,
) {
    let QueuedJob { job, permit } = queued;
    let prompt_len = job.prompt_tokens.len();
    let started_at = job.started_at;
    let unstarted = |outcome, error| {
        RequestRecord::text_aborted(started_at, prompt_len as u64, 0, outcome, error)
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
        send_single_event(io_runtime, job.event_tx, ev, permit);
        metrics.request_finished(prompt_len as u64, 0, 0.0, 0.0);
        state.recorder.record(
            &state.model_id,
            RequestRecord::text_ok(started_at, prompt_len as u64, 0, 0.0, 0.0),
        );
        return;
    }

    let seq_id = SequenceId(*next_seq_id);
    if !job.sampling.requires_native_decode()
        && let (Some(disk), Some(storage)) = (
            &mut state.disk_prefix_cache,
            state.strategy.prefix_snapshot_storage(),
        )
        && let Err(err) = disk.restore(&mut state.cache, storage, &job.prompt_tokens)
    {
        eprintln!("prefix cache       restore skipped: {err}");
    }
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
        send_single_event(io_runtime, job.event_tx, ev, permit);
        return;
    }
    live_jobs.insert(
        seq_id,
        LiveJob::new(
            started_at,
            job.prompt_tokens,
            max_new_tokens,
            job.stop_strings,
            if job.preserve_tool_calls {
                super::tool_token_ids(&state.tokenizer).collect()
            } else {
                Vec::new()
            },
            job.event_tx,
            permit,
        ),
    );
}
