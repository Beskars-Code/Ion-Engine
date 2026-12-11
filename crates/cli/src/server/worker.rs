mod engine;
mod prefix_cache;
mod stream;

use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::Instant;

use ion_engine::{KV_PAGE_TOKENS, ProgressStage, SamplingParams};
use ion_model::{ModelCapability, ModelKind, Tokenizer};
use serde::{Deserialize, Serialize};
use tokio::runtime::Handle;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use self::engine::{WorkerStartup, init_worker, run_worker_thread};
use super::metrics::ServerMetrics;
use super::reasoning::{ChatPrompt, ReasoningEffort, ReasoningFormat};
use super::telemetry::Recorder;
use super::tool_calls::{CALL_CLOSE, CALL_OPEN, Tool};
use super::types::ChatMessageInput;
use crate::RuntimeArgs;

const MAX_INFLIGHT_REQUESTS: usize = 256;

fn tool_token_ids(tokenizer: &Tokenizer) -> impl Iterator<Item = u32> + use<> {
    [
        tokenizer.special_token_id(CALL_OPEN),
        tokenizer.special_token_id(CALL_CLOSE),
    ]
    .into_iter()
    .flatten()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveJobStatus {
    pub job_id: String,
    pub model_id: String,
    pub stage: ProgressStage,
    pub step: u32,
    pub total_steps: u32,
    pub message: String,
}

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

pub enum StreamDelta {
    Text(String),
    Tokens { ids: Vec<u32>, flush: bool },
}

pub enum StreamEvent {
    Delta(StreamDelta),
    Finished {
        prompt_tokens: u32,
        cached_prompt_tokens: u32,
        completion_tokens: u32,
        finish_reason: &'static str,
    },
    Failed(String),
}

pub struct StreamReceiver {
    rx: mpsc::Receiver<StreamEvent>,
    tokenizer: Arc<Tokenizer>,
    preserve_special_tokens: Arc<[u32]>,
    pending_utf8: Vec<u8>,
}

impl StreamReceiver {
    pub async fn recv(&mut self) -> Option<StreamEvent> {
        self.rx.recv().await
    }

    pub fn decode(&mut self, delta: StreamDelta) -> String {
        match delta {
            StreamDelta::Text(text) => text,
            StreamDelta::Tokens { ids, flush } => {
                let mut text = String::new();
                for id in ids {
                    text.push_str(&self.tokenizer.decode_stream_step(
                        &mut self.pending_utf8,
                        id,
                        !self.preserve_special_tokens.contains(&id),
                    ));
                }
                if flush {
                    text.push_str(&String::from_utf8_lossy(&self.pending_utf8));
                    self.pending_utf8.clear();
                }
                text
            }
        }
    }
}

pub struct GenerationJob {
    pub started_at: Instant,
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    pub stop_strings: Vec<String>,
    pub preserve_tool_calls: bool,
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
    permits: Arc<Semaphore>,
    pub tokenizer: Arc<Tokenizer>,
    pub(super) vocab_size: u32,
    chat_prompt: Arc<Mutex<Option<Arc<ChatPrompt>>>>,
    preserve_special_tokens: Arc<[u32]>,
    pub model_id: String,
    pub max_context: usize,
    total_kv_blocks: usize,
    pub metrics: Arc<ServerMetrics>,
    status: Arc<RwLock<ServerStatusSnapshot>>,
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
        let io_runtime = Handle::current();

        let handle = thread::Builder::new()
            .name("ion-gpu-worker".to_owned())
            .spawn(move || {
                let startup = init_worker(&spec, &model_id_bg, ordinal, runtime_args, recorder);
                run_worker_thread(startup, worker_metrics, ready_tx, job_rx, io_runtime);
            })?;

        let startup = ready_rx
            .blocking_recv()
            .map_err(|_| anyhow::anyhow!("GPU worker exited during startup"))??;

        Ok(Self {
            tx: job_tx,
            permits,
            tokenizer: startup.tokenizer,
            vocab_size: startup.vocab_size,
            chat_prompt: Arc::new(Mutex::new(None)),
            preserve_special_tokens: startup.preserve_special_tokens,
            model_id,
            max_context: startup.max_context,
            total_kv_blocks: startup.total_kv_blocks,
            metrics,
            status: startup.status,
            join: Arc::new(Mutex::new(Some(handle))),
        })
    }

    pub fn shutdown_and_join(self) {
        let join = Arc::clone(&self.join);
        drop(self);
        if let Ok(mut guard) = join.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }

    pub(super) fn uses_qwen4_chat(&self) -> bool {
        self.status.read().expect("status lock").architecture == "Qwen4Moe"
    }

    pub fn encode_chat_prompt(
        &self,
        messages: Vec<ChatMessageInput>,
        effort: Option<ReasoningEffort>,
        tools: Option<&[Tool]>,
        format: ReasoningFormat,
    ) -> Result<Vec<u32>, String> {
        let previous = self.chat_prompt.lock().expect("chat prompt lock").clone();
        let prompt = ChatPrompt::encode(
            &self.tokenizer,
            messages,
            effort,
            tools,
            format,
            previous.as_deref(),
        )?;
        let tokens = prompt.tokens().to_vec();
        if tokens.len() < self.max_context {
            *self.chat_prompt.lock().expect("chat prompt lock") = Some(Arc::new(prompt));
        }
        Ok(tokens)
    }

    pub fn stream_channel(
        &self,
        capacity: usize,
        preserve_tool_calls: bool,
    ) -> (mpsc::Sender<StreamEvent>, StreamReceiver) {
        let (tx, rx) = mpsc::channel(capacity);
        let preserve_special_tokens = if preserve_tool_calls {
            self.preserve_special_tokens
                .iter()
                .copied()
                .chain(tool_token_ids(&self.tokenizer))
                .collect()
        } else {
            Arc::clone(&self.preserve_special_tokens)
        };
        (
            tx,
            StreamReceiver {
                rx,
                tokenizer: Arc::clone(&self.tokenizer),
                preserve_special_tokens,
                pending_utf8: Vec::new(),
            },
        )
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
