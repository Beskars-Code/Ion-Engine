//! Multi-model server hub owning [`ModelRegistry`], exclusive GPU residency
//! transitions (Text `WorkerHandle` vs Media `ResidencyManager`), bounded job
//! lifecycle + cancellation, and generated media artifacts.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_engine::media::codec::{encode_mjpeg_avi, encode_png_bytes, encode_wav_bytes};
use ion_engine::{
    EngineError, ImageOutput, ImageRequest, ModelDescriptor, ModelRegistry, ProgressCallback,
    ProgressEvent, ProgressStage, ResidencyManager, VideoOutput, VideoRequest,
    default_media_loader,
};
use ion_hal::{Context, DeviceProfile};
use ion_model::{ModelKind, ModelManifest};
use tokio::sync::{Notify, OwnedRwLockReadGuard, RwLockWriteGuard, broadcast, mpsc, oneshot};

use super::telemetry::{RequestRecord, Telemetry, TelemetrySnapshot};
use super::types::{
    ImageDataItem, ImageGenerationApiResponse, JobStatusResponse, TextRuntimeOverrides,
    VideoGenerationApiResponse,
};
use super::worker::{ActiveJobStatus, ServerStatusSnapshot, WorkerHandle};
use crate::RuntimeArgs;

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_ARTIFACT_ID: AtomicU64 = AtomicU64::new(1);

const MAX_RETAINED_JOBS: usize = 64;
const MAX_ACTIVE_MEDIA_JOBS: usize = 16;

#[derive(Debug)]
pub enum HubError {
    ModelNotFound(String),
    InvalidRequest(String),
    JobNotFound(String),
    Overloaded(String),
    Cancelled(String),
    Internal(String),
}

impl HubError {
    pub fn message(&self) -> &str {
        match self {
            Self::ModelNotFound(s)
            | Self::InvalidRequest(s)
            | Self::JobNotFound(s)
            | Self::Overloaded(s)
            | Self::Cancelled(s)
            | Self::Internal(s) => s,
        }
    }
}

#[derive(Clone)]
pub struct StoredArtifact {
    pub content_type: &'static str,
    pub bytes: Arc<Vec<u8>>,
}

struct MediaWorker {
    tx: mpsc::UnboundedSender<MediaCommand>,
}

enum MediaCommand {
    Unload {
        reply: oneshot::Sender<Result<(), String>>,
    },
    Activate {
        model_id: String,
        reply: oneshot::Sender<Result<u64, String>>,
    },
    RunImage {
        model_id: String,
        req: ImageRequest,
        on_progress: ProgressCallback,
        cancel: Arc<AtomicBool>,
        reply: oneshot::Sender<(Result<ImageOutput, EngineError>, u64)>,
    },
    RunVideo {
        model_id: String,
        req: VideoRequest,
        on_progress: ProgressCallback,
        cancel: Arc<AtomicBool>,
        reply: oneshot::Sender<(Result<VideoOutput, EngineError>, u64)>,
    },
}

impl MediaWorker {
    fn spawn(ordinal: usize, registry: ModelRegistry) -> Self {
        let (tx, mut rx) = mpsc::unbounded_channel::<MediaCommand>();
        thread::Builder::new()
            .name("ion-media-worker".to_owned())
            .spawn(move || {
                let mut manager: Option<ResidencyManager> = None;

                while let Some(cmd) = rx.blocking_recv() {
                    match cmd {
                        MediaCommand::Unload { reply } => {
                            let res = if let Some(mut m) = manager.take() {
                                m.unload_active().map_err(|e| e.to_string())
                            } else {
                                Ok(())
                            };
                            let _ = reply.send(res);
                        }
                        MediaCommand::Activate { model_id, reply } => {
                            let res = ensure_residency_mgr(&mut manager, ordinal, &registry)
                                .and_then(|m| {
                                    m.ensure_media_active(&model_id)
                                        .map(|p| p.active_vram_bytes())
                                        .map_err(|e| e.to_string())
                                });
                            let _ = reply.send(res);
                        }
                        MediaCommand::RunImage {
                            model_id,
                            req,
                            on_progress,
                            cancel,
                            reply,
                        } => {
                            let out = match ensure_residency_mgr(&mut manager, ordinal, &registry) {
                                Ok(m) => {
                                    let res = if m.active_id() != Some(model_id.as_str()) {
                                        Err(EngineError::InvalidMediaRequest(format!(
                                            "media model `{model_id}` is not active on residency owner"
                                        )))
                                    } else {
                                        m.generate_image(
                                            &model_id,
                                            &req,
                                            Some(&on_progress),
                                            Some(cancel.as_ref()),
                                        )
                                    };
                                    (res, m.active_vram_bytes())
                                }
                                Err(msg) => (Err(EngineError::InvalidMediaRequest(msg)), 0),
                            };
                            // Drop decoded input images BEFORE unblocking the caller's JobSlotGuard.
                            drop(req);
                            let _ = reply.send(out);
                        }
                        MediaCommand::RunVideo {
                            model_id,
                            req,
                            on_progress,
                            cancel,
                            reply,
                        } => {
                            let out = match ensure_residency_mgr(&mut manager, ordinal, &registry) {
                                Ok(m) => {
                                    let res = if m.active_id() != Some(model_id.as_str()) {
                                        Err(EngineError::InvalidMediaRequest(format!(
                                            "media model `{model_id}` is not active on residency owner"
                                        )))
                                    } else {
                                        m.generate_video(
                                            &model_id,
                                            &req,
                                            Some(&on_progress),
                                            Some(cancel.as_ref()),
                                        )
                                    };
                                    (res, m.active_vram_bytes())
                                }
                                Err(msg) => (Err(EngineError::InvalidMediaRequest(msg)), 0),
                            };
                            drop(req);
                            let _ = reply.send(out);
                        }
                    }
                }
            })
            .expect("spawn media worker");
        Self { tx }
    }

    async fn unload(&self) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(MediaCommand::Unload { reply: tx })
            .map_err(|_| "media worker closed".to_owned())?;
        rx.await.map_err(|_| "media worker dropped".to_owned())?
    }

    async fn activate(&self, model_id: String) -> Result<u64, String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(MediaCommand::Activate {
                model_id,
                reply: tx,
            })
            .map_err(|_| "media worker closed".to_owned())?;
        rx.await.map_err(|_| "media worker dropped".to_owned())?
    }

    async fn run_image(
        &self,
        model_id: String,
        req: ImageRequest,
        on_progress: ProgressCallback,
        cancel: Arc<AtomicBool>,
    ) -> (Result<ImageOutput, EngineError>, u64) {
        let (tx, rx) = oneshot::channel();
        if self
            .tx
            .send(MediaCommand::RunImage {
                model_id,
                req,
                on_progress,
                cancel,
                reply: tx,
            })
            .is_err()
        {
            return (
                Err(EngineError::InvalidMediaRequest(
                    "media worker closed".to_owned(),
                )),
                0,
            );
        }
        rx.await.unwrap_or_else(|_| {
            (
                Err(EngineError::InvalidMediaRequest(
                    "media worker dropped".to_owned(),
                )),
                0,
            )
        })
    }

    async fn run_video(
        &self,
        model_id: String,
        req: VideoRequest,
        on_progress: ProgressCallback,
        cancel: Arc<AtomicBool>,
    ) -> (Result<VideoOutput, EngineError>, u64) {
        let (tx, rx) = oneshot::channel();
        if self
            .tx
            .send(MediaCommand::RunVideo {
                model_id,
                req,
                on_progress,
                cancel,
                reply: tx,
            })
            .is_err()
        {
            return (
                Err(EngineError::InvalidMediaRequest(
                    "media worker closed".to_owned(),
                )),
                0,
            );
        }
        rx.await.unwrap_or_else(|_| {
            (
                Err(EngineError::InvalidMediaRequest(
                    "media worker dropped".to_owned(),
                )),
                0,
            )
        })
    }
}

struct JobEntry {
    status: JobStatusResponse,
    events: broadcast::Sender<JobStatusResponse>,
    cancel: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    artifact_ids: Vec<String>,
}

struct JobStore {
    map: HashMap<String, JobEntry>,
    completed_order: VecDeque<String>,
    /// Counts live spawned job tasks owning request payloads (released strictly
    /// when each task drops its [`JobSlotGuard`] after releasing its payload).
    active_slots: usize,
}

impl JobStore {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            completed_order: VecDeque::new(),
            active_slots: 0,
        }
    }

    fn insert_queued(
        &mut self,
        id: String,
        status: JobStatusResponse,
    ) -> Result<(Arc<AtomicBool>, Arc<Notify>), HubError> {
        if self.active_slots >= MAX_ACTIVE_MEDIA_JOBS {
            return Err(HubError::Overloaded(format!(
                "too many queued media jobs (limit {MAX_ACTIVE_MEDIA_JOBS})"
            )));
        }
        let (tx, _) = broadcast::channel(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        self.map.insert(
            id,
            JobEntry {
                status,
                events: tx,
                cancel: Arc::clone(&cancel),
                cancel_notify: Arc::clone(&cancel_notify),
                artifact_ids: Vec::new(),
            },
        );
        self.active_slots += 1;
        Ok((cancel, cancel_notify))
    }

    /// Atomically claims a queued job as `"running"` once it owns the residency
    /// gate and before model activation. Returns `false` if already cancelled/terminal.
    fn try_claim_running(&mut self, job_id: &str) -> bool {
        let Some(entry) = self.map.get_mut(job_id) else {
            return false;
        };
        if is_terminal_status(&entry.status.status) || entry.cancel.load(Ordering::SeqCst) {
            return false;
        }
        entry.status.status = "running".to_owned();
        let _ = entry.events.send(entry.status.clone());
        true
    }

    fn release_slot(&mut self) {
        self.active_slots = self.active_slots.saturating_sub(1);
    }

    /// Transitions a non-terminal job to a final terminal state (immutable once set).
    /// Returns any artifact IDs belonging to older jobs evicted from retention.
    fn mark_terminal(
        &mut self,
        job_id: &str,
        final_status: JobStatusResponse,
        artifact_ids: Vec<String>,
    ) -> Vec<String> {
        let mut evicted_artifacts = Vec::new();
        if let Some(entry) = self.map.get_mut(job_id) {
            if is_terminal_status(&entry.status.status) {
                // Terminal states are strictly final; never overwrite `cancelled` with `failed`.
                return evicted_artifacts;
            }
            entry.status = final_status.clone();
            entry.artifact_ids = artifact_ids;
            let _ = entry.events.send(final_status);
            self.completed_order.push_back(job_id.to_owned());
            while self.completed_order.len() > MAX_RETAINED_JOBS {
                if let Some(evicted_id) = self.completed_order.pop_front()
                    && let Some(evicted_entry) = self.map.remove(&evicted_id)
                {
                    evicted_artifacts.extend(evicted_entry.artifact_ids);
                }
            }
        }
        evicted_artifacts
    }
}

struct JobSlotGuard {
    inner: Arc<HubInner>,
}

impl Drop for JobSlotGuard {
    fn drop(&mut self) {
        self.inner.jobs.lock().unwrap().release_slot();
    }
}

pub fn is_terminal_status(status: &str) -> bool {
    matches!(status, "completed" | "failed" | "cancelled")
}

/// Artifact store whose retention is coupled strictly to owning [`JobStore`] entries
/// so every retained completed job keeps valid artifact URLs (video + audio + preview).
struct ArtifactStore {
    map: HashMap<String, StoredArtifact>,
}

impl ArtifactStore {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
        }
    }

    fn insert(&mut self, id: String, artifact: StoredArtifact) {
        self.map.insert(id, artifact);
    }

    fn remove_many(&mut self, ids: &[String]) {
        for id in ids {
            self.map.remove(id);
        }
    }

    fn get(&self, id: &str) -> Option<StoredArtifact> {
        self.map.get(id).cloned()
    }
}

/// Atomic snapshot of the currently activated GPU model and active media job,
/// protected by one lock so `/v1/status`, `/v1/models`, and switches never tear.
struct ActiveServerState {
    model_id: Option<String>,
    text_worker: Option<WorkerHandle>,
    media_vram_bytes: u64,
    active_job: Option<ActiveJobStatus>,
}

/// Shared multi-model server state for Axum handlers.
#[derive(Clone)]
pub struct ServerHub {
    inner: Arc<HubInner>,
}

struct HubInner {
    ordinal: usize,
    device_name: String,
    device_sm: String,
    vram_total_bytes: u64,
    runtime_args: RwLock<RuntimeArgs>,
    registry: ModelRegistry,
    active_state: RwLock<ActiveServerState>,
    /// Residency gate: concurrent text completions share a read lock while model
    /// switches and media jobs hold an exclusive write lock, guaranteeing zero
    /// GPU overlap across model kinds (Rule 2).
    residency_gate: Arc<tokio::sync::RwLock<()>>,
    media_worker: MediaWorker,
    jobs: Mutex<JobStore>,
    artifacts: Mutex<ArtifactStore>,
    telemetry: Telemetry,
}

impl ServerHub {
    pub async fn start(
        specs: &[String],
        initial_model: Option<&str>,
        ordinal: usize,
        runtime_args: RuntimeArgs,
        lazy: bool,
    ) -> anyhow::Result<Self> {
        let registry = ModelRegistry::from_specs(specs)?;
        let default_id = match initial_model {
            Some(wanted) => registry.get(wanted)?.id.clone(),
            None => registry.default_id().to_owned(),
        };
        let (device_name, device_sm, vram_total_bytes) = probe_device_info(ordinal);
        let first_manifest = registry.get(&default_id)?.clone();

        let media_worker = MediaWorker::spawn(ordinal, registry.clone());
        let hub = Self {
            inner: Arc::new(HubInner {
                ordinal,
                device_name,
                device_sm,
                vram_total_bytes,
                runtime_args: RwLock::new(runtime_args),
                registry,
                active_state: RwLock::new(ActiveServerState {
                    model_id: None,
                    text_worker: None,
                    media_vram_bytes: 0,
                    active_job: None,
                }),
                residency_gate: Arc::new(tokio::sync::RwLock::new(())),
                media_worker,
                jobs: Mutex::new(JobStore::new()),
                artifacts: Mutex::new(ArtifactStore::new()),
                telemetry: Telemetry::new(ordinal),
            }),
        };

        // Activate the initial model before binding HTTP unless `--lazy` was requested.
        if !lazy {
            let _guard = hub.inner.residency_gate.write().await;
            hub.switch_residency_locked(&first_manifest, false, None)
                .await
                .map_err(|e| anyhow::anyhow!("initial model activation failed: {}", e.message()))?;
            drop(_guard);
        }
        Ok(hub)
    }

    pub fn active_model_id(&self) -> Option<String> {
        self.inner.active_state.read().unwrap().model_id.clone()
    }

    pub fn descriptors(&self) -> Vec<ModelDescriptor> {
        let active = self.active_model_id();
        self.inner.registry.descriptors(active.as_deref())
    }

    /// Resolves an optional requested model ID.
    ///
    /// Preserves the exact distinction between an omitted ID (`None` -> active
    /// model) and an explicit empty string (`Some("")` -> `ModelNotFound`, HTTP 404).
    pub fn resolve_model_id(&self, requested: Option<&str>) -> Result<ModelManifest, HubError> {
        let id = match requested {
            Some(explicit) => explicit.to_owned(),
            None => self
                .active_model_id()
                .unwrap_or_else(|| self.inner.registry.default_id().to_owned()),
        };
        self.inner
            .registry
            .get(&id)
            .cloned()
            .map_err(|e| HubError::ModelNotFound(e.to_string()))
    }

    /// Switches active GPU residency to `model_id` (optionally updating text
    /// engine runtime overrides and reloading if they changed) inside a detached
    /// task while holding `residency_gate` (Rule 2).
    pub async fn select_model(
        &self,
        model_id: &str,
        overrides: &TextRuntimeOverrides,
    ) -> Result<ServerStatusSnapshot, HubError> {
        if let Some(ctx) = overrides.context
            && !(512..=1_048_576).contains(&ctx)
        {
            return Err(HubError::InvalidRequest(format!(
                "context must be between 512 and 1048576, got {ctx}"
            )));
        }
        let manifest = self
            .inner
            .registry
            .get(model_id)
            .cloned()
            .map_err(|e| HubError::ModelNotFound(e.to_string()))?;

        let hub = self.clone();
        let target = manifest.clone();
        let overrides = overrides.clone();
        let handle = tokio::spawn(async move {
            let _guard = hub.inner.residency_gate.write().await;
            let force_reload = hub.apply_text_overrides(&overrides);
            hub.switch_residency_locked(&target, force_reload, None)
                .await?;
            Ok(hub.status_snapshot())
        });
        handle
            .await
            .map_err(|e| HubError::Internal(format!("residency switch task panicked: {e}")))?
    }

    fn apply_text_overrides(&self, overrides: &TextRuntimeOverrides) -> bool {
        let mut args = self.inner.runtime_args.write().unwrap();
        let mut changed = false;
        if let Some(ctx) = overrides.context
            && args.context != ctx
        {
            args.context = ctx;
            changed = true;
        }
        if let Some(spec_on) = overrides.speculate {
            let wanted = if spec_on { None } else { Some(0) };
            if args.speculate != wanted {
                args.speculate = wanted;
                changed = true;
            }
        }
        if let Some(ple) = overrides.preload_ple
            && args.preload_ple != ple
        {
            args.preload_ple = ple;
            changed = true;
        }
        changed
    }

    /// Unloads whichever model is currently resident on the GPU and returns the
    /// updated status snapshot without shutting down the server.
    pub async fn unload_active(&self) -> Result<ServerStatusSnapshot, HubError> {
        let hub = self.clone();
        let handle = tokio::spawn(async move {
            let _guard = hub.inner.residency_gate.write().await;
            hub.unload_residency_locked(None).await?;
            Ok(hub.status_snapshot())
        });
        handle
            .await
            .map_err(|e| HubError::Internal(format!("residency unload task panicked: {e}")))?
    }

    async fn unload_residency_locked(
        &self,
        switching_job_id: Option<&str>,
    ) -> Result<(), HubError> {
        let old_text = {
            let mut st = self.inner.active_state.write().unwrap();
            st.model_id = None;
            st.media_vram_bytes = 0;
            if st.active_job.as_ref().map(|job| job.job_id.as_str()) != switching_job_id {
                st.active_job = None;
            }
            st.text_worker.take()
        };
        if let Some(old_text) = old_text {
            tokio::task::spawn_blocking(move || old_text.shutdown_and_join())
                .await
                .map_err(|e| HubError::Internal(format!("text worker shutdown failed: {e}")))?;
        }
        self.inner
            .media_worker
            .unload()
            .await
            .map_err(HubError::Internal)?;
        Ok(())
    }

    /// Internal switch executed while the caller already holds the exclusive
    /// `residency_gate` write guard.
    async fn switch_residency_locked(
        &self,
        manifest: &ModelManifest,
        force_reload: bool,
        job_id: Option<&str>,
    ) -> Result<ModelManifest, HubError> {
        let already_active = !force_reload && {
            let st = self.inner.active_state.read().unwrap();
            let has_text = st.text_worker.is_some();
            st.model_id.as_deref() == Some(manifest.id.as_str())
                && ((manifest.kind == ModelKind::Text && has_text)
                    || (manifest.kind != ModelKind::Text && !has_text))
        };
        if already_active {
            if manifest.kind != ModelKind::Text {
                match self.inner.media_worker.activate(manifest.id.clone()).await {
                    Ok(vram) => {
                        let mut st = self.inner.active_state.write().unwrap();
                        if st.model_id.as_deref() == Some(manifest.id.as_str()) {
                            st.media_vram_bytes = vram;
                        }
                    }
                    Err(err) => {
                        let mut st = self.inner.active_state.write().unwrap();
                        st.model_id = None;
                        st.media_vram_bytes = 0;
                        return Err(HubError::Internal(err));
                    }
                }
            }
            return Ok(manifest.clone());
        }

        if let Some(job_id) = job_id {
            self.emit_switching_progress(job_id, &manifest.id);
        }
        self.unload_residency_locked(job_id).await?;

        let load_started = self.inner.telemetry.load_started(&manifest.id);
        let loaded = self.load_target(manifest).await;
        let recorder = self.inner.telemetry.recorder();
        match &loaded {
            Ok(weight_format) => {
                // A media pipeline reads its weights inside its first job, so activating
                // it here says nothing about how long the model takes to load.
                let weights_load =
                    (manifest.kind == ModelKind::Text).then(|| load_started.elapsed());
                recorder.load_finished(&manifest.id, weights_load, weight_format.clone());
            }
            Err(_) => recorder.load_failed(&manifest.id),
        }
        loaded?;
        Ok(manifest.clone())
    }

    /// Brings up `manifest` on the freed GPU and publishes `active_state` only on
    /// success. Returns the weight format a text engine reports.
    async fn load_target(&self, manifest: &ModelManifest) -> Result<Option<String>, HubError> {
        match manifest.kind {
            ModelKind::Text => {
                let path = manifest.root.display().to_string();
                let public_id = manifest.id.clone();
                let ordinal = self.inner.ordinal;
                let args = self.inner.runtime_args.read().unwrap().clone();
                let recorder = self.inner.telemetry.recorder().clone();
                let worker = tokio::task::spawn_blocking(move || {
                    WorkerHandle::spawn(path, public_id, ordinal, args, recorder)
                })
                .await
                .map_err(|e| HubError::Internal(format!("spawn text worker failed: {e}")))?
                .map_err(|e| HubError::Internal(e.to_string()))?;
                let weight_format = worker.status_snapshot().weight_format;
                let mut st = self.inner.active_state.write().unwrap();
                st.model_id = Some(manifest.id.clone());
                st.text_worker = Some(worker);
                st.media_vram_bytes = 0;
                Ok(Some(weight_format))
            }
            ModelKind::Image | ModelKind::Video => {
                let vram = self
                    .inner
                    .media_worker
                    .activate(manifest.id.clone())
                    .await
                    .map_err(HubError::Internal)?;
                let mut st = self.inner.active_state.write().unwrap();
                st.model_id = Some(manifest.id.clone());
                st.text_worker = None;
                st.media_vram_bytes = vram;
                Ok(None)
            }
        }
    }

    /// Acquires the resident text [`WorkerHandle`] together with a shared
    /// residency read guard so no concurrent switch can unload the worker
    /// while generation runs.
    pub async fn acquire_text_worker(
        &self,
        requested: Option<&str>,
    ) -> Result<(WorkerHandle, String, OwnedRwLockReadGuard<()>), HubError> {
        let manifest = self.resolve_model_id(requested)?;
        if manifest.kind != ModelKind::Text {
            return Err(HubError::InvalidRequest(format!(
                "model `{}` is {:?}, not a text model",
                manifest.id, manifest.kind
            )));
        }
        loop {
            let guard = Arc::clone(&self.inner.residency_gate).read_owned().await;
            {
                let st = self.inner.active_state.read().unwrap();
                if st.model_id.as_deref() == Some(manifest.id.as_str())
                    && let Some(worker) = st.text_worker.clone()
                {
                    return Ok((worker, manifest.id, guard));
                }
            }
            drop(guard);
            self.select_model(&manifest.id, &TextRuntimeOverrides::default())
                .await?;
        }
    }

    pub fn status_snapshot(&self) -> ServerStatusSnapshot {
        let st = self.inner.active_state.read().unwrap();
        let active_id = st.model_id.clone();
        let active_job = st.active_job.clone();
        let manifest = active_id
            .as_deref()
            .and_then(|id| self.inner.registry.get(id).ok());

        if let Some(worker) = st.text_worker.as_ref() {
            let mut snap = worker.status_snapshot();
            snap.model_id = active_id.unwrap_or_else(|| worker.model_id.clone());
            snap.model_kind = Some(ModelKind::Text);
            snap.capabilities = manifest.map_or_else(Vec::new, |m| m.capabilities.clone());
            snap.active_job = active_job;
            if snap.vram_total_bytes == 0 {
                snap.vram_total_bytes = self.inner.vram_total_bytes;
            }
            return snap;
        }

        let quant = manifest
            .and_then(|m| m.components.get("transformer"))
            .and_then(|c| c.quant.clone())
            .unwrap_or_else(|| {
                if manifest.is_some() {
                    "media".to_owned()
                } else {
                    "unloaded".to_owned()
                }
            });
        ServerStatusSnapshot {
            model_id: active_id.unwrap_or_default(),
            model_kind: manifest.map(|m| m.kind),
            capabilities: manifest.map_or_else(Vec::new, |m| m.capabilities.clone()),
            active_job,
            architecture: manifest.map_or_else(|| "none".into(), |m| m.family.clone()),
            weight_format: quant,
            device_name: self.inner.device_name.clone(),
            device_sm: self.inner.device_sm.clone(),
            vram_used_bytes: st.media_vram_bytes,
            vram_total_bytes: self.inner.vram_total_bytes,
            ..Default::default()
        }
    }

    /// Live telemetry for `GET /v1/telemetry`. Never waits on `residency_gate`,
    /// so it answers during loads and generations.
    pub fn telemetry_snapshot(&self) -> TelemetrySnapshot {
        self.inner
            .telemetry
            .snapshot(&self.inner.registry, self.status_snapshot())
    }

    pub fn render_metrics(&self) -> String {
        let st = self.inner.active_state.read().unwrap();
        if let Some(worker) = st.text_worker.as_ref() {
            return worker.metrics.render_prometheus();
        }
        let vram = st.media_vram_bytes;
        format!("# TYPE ion_media_vram_bytes gauge\nion_media_vram_bytes {vram}\n")
    }

    /// Admits a hub-owned image generation job that holds its admission slot
    /// until the task releases the decoded request payload, and holds the
    /// exclusive GPU residency gate while executing.
    pub fn submit_image_job(
        &self,
        manifest: ModelManifest,
        req: ImageRequest,
    ) -> Result<
        (
            String,
            oneshot::Receiver<Result<ImageGenerationApiResponse, HubError>>,
        ),
        HubError,
    > {
        let (job_id, cancel, cancel_notify, slot_guard) = self.create_job(&manifest.id)?;
        let (done_tx, done_rx) = oneshot::channel();
        let hub = self.clone();
        let jid = job_id.clone();

        tokio::spawn(async move {
            let _slot = slot_guard;
            let result = hub
                .run_image_job_owned(&jid, &manifest, req, cancel, cancel_notify)
                .await;
            let _ = done_tx.send(result);
        });
        Ok((job_id, done_rx))
    }

    /// Admits a hub-owned video generation job that holds its admission slot
    /// until the task releases the decoded request payload, and holds the
    /// exclusive GPU residency gate while executing.
    pub fn submit_video_job(
        &self,
        manifest: ModelManifest,
        req: VideoRequest,
    ) -> Result<
        (
            String,
            oneshot::Receiver<Result<VideoGenerationApiResponse, HubError>>,
        ),
        HubError,
    > {
        let (job_id, cancel, cancel_notify, slot_guard) = self.create_job(&manifest.id)?;
        let (done_tx, done_rx) = oneshot::channel();
        let hub = self.clone();
        let jid = job_id.clone();

        tokio::spawn(async move {
            let _slot = slot_guard;
            let result = hub
                .run_video_job_owned(&jid, &manifest, req, cancel, cancel_notify)
                .await;
            let _ = done_tx.send(result);
        });
        Ok((job_id, done_rx))
    }

    pub fn cancel_job(&self, job_id: &str) -> Result<JobStatusResponse, HubError> {
        let (status, evicted) = {
            let mut store = self.inner.jobs.lock().unwrap();
            let Some(entry) = store.map.get_mut(job_id) else {
                return Err(HubError::JobNotFound(format!("unknown job `{job_id}`")));
            };
            entry.cancel.store(true, Ordering::SeqCst);
            entry.cancel_notify.notify_waiters();
            if entry.status.status == "queued" {
                let mut cancelled = entry.status.clone();
                cancelled.status = "cancelled".to_owned();
                cancelled.error = Some("generation cancelled".to_owned());
                let evicted =
                    self.finish_job_entry(&mut store, job_id, cancelled.clone(), Vec::new(), None);
                (cancelled, evicted)
            } else {
                (entry.status.clone(), Vec::new())
            }
        };
        if !evicted.is_empty() {
            self.inner.artifacts.lock().unwrap().remove_many(&evicted);
        }
        Ok(status)
    }

    pub fn get_job(&self, job_id: &str) -> Option<JobStatusResponse> {
        self.inner
            .jobs
            .lock()
            .unwrap()
            .map
            .get(job_id)
            .map(|e| e.status.clone())
    }

    pub fn subscribe_job(
        &self,
        job_id: &str,
    ) -> Option<(JobStatusResponse, broadcast::Receiver<JobStatusResponse>)> {
        self.inner
            .jobs
            .lock()
            .unwrap()
            .map
            .get(job_id)
            .map(|e| (e.status.clone(), e.events.subscribe()))
    }

    pub fn store_artifact(&self, content_type: &'static str, bytes: Vec<u8>) -> String {
        let id = format!("art-{}", NEXT_ARTIFACT_ID.fetch_add(1, Ordering::Relaxed));
        self.inner.artifacts.lock().unwrap().insert(
            id.clone(),
            StoredArtifact {
                content_type,
                bytes: Arc::new(bytes),
            },
        );
        id
    }

    pub fn get_artifact(&self, id: &str) -> Option<StoredArtifact> {
        self.inner.artifacts.lock().unwrap().get(id)
    }

    fn create_job(
        &self,
        model_id: &str,
    ) -> Result<(String, Arc<AtomicBool>, Arc<Notify>, JobSlotGuard), HubError> {
        let id = format!("job-{}", NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed));
        let initial = JobStatusResponse {
            job_id: id.clone(),
            model_id: model_id.to_owned(),
            status: "queued".to_owned(),
            progress: None,
            error: None,
            artifact_id: None,
            artifact_url: None,
            audio_artifact_id: None,
            audio_artifact_url: None,
            preview_artifact_id: None,
            preview_artifact_url: None,
            width: None,
            height: None,
            frames: None,
            fps: None,
            seed: None,
            elapsed_ms: None,
        };
        let (cancel, notify) = self
            .inner
            .jobs
            .lock()
            .unwrap()
            .insert_queued(id.clone(), initial)?;
        let slot_guard = JobSlotGuard {
            inner: Arc::clone(&self.inner),
        };
        Ok((id, cancel, notify, slot_guard))
    }

    /// Moves a job to its terminal status and records it as a finished request
    /// the one time that transition happens.
    fn finish_job_entry(
        &self,
        store: &mut JobStore,
        job_id: &str,
        final_status: JobStatusResponse,
        artifact_ids: Vec<String>,
        steps: Option<u32>,
    ) -> Vec<String> {
        let record = store.map.get(job_id).and_then(|entry| {
            let kind = self.inner.registry.get(&final_status.model_id).ok()?.kind;
            RequestRecord::media(kind, &entry.status, &final_status, steps)
        });
        if let Some(record) = record {
            self.inner
                .telemetry
                .recorder()
                .record(&final_status.model_id, record);
        }
        store.mark_terminal(job_id, final_status, artifact_ids)
    }

    fn emit_switching_progress(&self, job_id: &str, model_id: &str) {
        let ev = ProgressEvent {
            stage: ProgressStage::Switching,
            step: 0,
            total_steps: 1,
            vram_used_mib: 0,
            vram_total_mib: self.inner.vram_total_bytes / (1024 * 1024),
            elapsed_ms: 0,
            message: format!("Loading {model_id} on GPU..."),
            preview_b64: None,
        };
        self.update_job_progress(job_id, model_id, ev);
    }

    fn update_job_progress(&self, job_id: &str, model_id: &str, ev: ProgressEvent) {
        {
            let mut st = self.inner.active_state.write().unwrap();
            let switching = ev.stage == ProgressStage::Switching;
            if switching || (st.model_id.as_deref() == Some(model_id) && st.text_worker.is_none()) {
                if !switching {
                    st.media_vram_bytes = ev.vram_used_mib * 1024 * 1024;
                }
                st.active_job = Some(ActiveJobStatus {
                    job_id: job_id.to_owned(),
                    model_id: model_id.to_owned(),
                    stage: ev.stage,
                    step: ev.step,
                    total_steps: ev.total_steps,
                    message: ev.message.clone(),
                });
            }
        }
        if let Some(entry) = self.inner.jobs.lock().unwrap().map.get_mut(job_id)
            && !is_terminal_status(&entry.status.status)
        {
            entry.status.status = "running".to_owned();
            entry.status.progress = Some(ev);
            let _ = entry.events.send(entry.status.clone());
        }
    }

    fn clear_active_job_if_owner(
        &self,
        job_id: &str,
        model_id: &str,
        post_vram_bytes: Option<u64>,
    ) {
        let mut st = self.inner.active_state.write().unwrap();
        if st.active_job.as_ref().is_some_and(|a| a.job_id == job_id) {
            st.active_job = None;
        }
        if let Some(vram) = post_vram_bytes
            && st.model_id.as_deref() == Some(model_id)
            && st.text_worker.is_none()
        {
            st.media_vram_bytes = vram;
        }
    }

    /// Atomically resolves completion vs late cancellation under `jobs.lock()`
    /// before publishing artifacts. Returns `true` if `"completed"` was committed,
    /// or `false` if cancellation won (removing any newly stored orphan artifacts).
    fn try_finish_job(
        &self,
        job_id: &str,
        model_id: &str,
        post_vram_bytes: Option<u64>,
        final_status: JobStatusResponse,
        artifact_ids: Vec<String>,
        steps: u32,
    ) -> bool {
        self.clear_active_job_if_owner(job_id, model_id, post_vram_bytes);
        let (committed, to_remove) = {
            let mut store = self.inner.jobs.lock().unwrap();
            let cancelled = store.map.get(job_id).is_none_or(|e| {
                e.cancel.load(Ordering::SeqCst) || is_terminal_status(&e.status.status)
            });
            if cancelled {
                let mut evicted = if let Some(existing) = store.map.get(job_id) {
                    let mut next = existing.status.clone();
                    next.status = "cancelled".to_owned();
                    next.error = Some("generation cancelled".to_owned());
                    self.finish_job_entry(&mut store, job_id, next, Vec::new(), None)
                } else {
                    Vec::new()
                };
                evicted.extend(artifact_ids);
                (false, evicted)
            } else {
                let evicted = self.finish_job_entry(
                    &mut store,
                    job_id,
                    final_status,
                    artifact_ids,
                    Some(steps),
                );
                (true, evicted)
            }
        };
        if !to_remove.is_empty() {
            self.inner.artifacts.lock().unwrap().remove_many(&to_remove);
        }
        committed
    }

    fn fail_or_cancel_job(
        &self,
        job_id: &str,
        model_id: &str,
        post_vram_bytes: Option<u64>,
        cancelled: bool,
        err: String,
    ) {
        self.clear_active_job_if_owner(job_id, model_id, post_vram_bytes);
        let evicted = {
            let mut store = self.inner.jobs.lock().unwrap();
            if let Some(existing) = store.map.get(job_id) {
                let mut next = existing.status.clone();
                next.status = if cancelled {
                    "cancelled".to_owned()
                } else {
                    "failed".to_owned()
                };
                next.error = Some(err);
                self.finish_job_entry(&mut store, job_id, next, Vec::new(), None)
            } else {
                Vec::new()
            }
        };
        if !evicted.is_empty() {
            self.inner.artifacts.lock().unwrap().remove_many(&evicted);
        }
    }

    async fn run_image_job_owned(
        &self,
        job_id: &str,
        manifest: &ModelManifest,
        req: ImageRequest,
        cancel: Arc<AtomicBool>,
        cancel_notify: Arc<Notify>,
    ) -> Result<ImageGenerationApiResponse, HubError> {
        let Some(_guard) =
            acquire_write_or_cancel(&self.inner.residency_gate, &cancel, &cancel_notify).await
        else {
            drop(req);
            self.fail_or_cancel_job(
                job_id,
                &manifest.id,
                None,
                true,
                "generation cancelled".to_owned(),
            );
            return Err(HubError::Cancelled("generation cancelled".to_owned()));
        };
        if !self.inner.jobs.lock().unwrap().try_claim_running(job_id) {
            drop(req);
            self.fail_or_cancel_job(
                job_id,
                &manifest.id,
                None,
                true,
                "generation cancelled".to_owned(),
            );
            return Err(HubError::Cancelled("generation cancelled".to_owned()));
        }
        if let Err(err) = self
            .switch_residency_locked(manifest, false, Some(job_id))
            .await
        {
            drop(req);
            let cancelled = cancel.load(Ordering::SeqCst);
            let msg = if cancelled {
                "generation cancelled".to_owned()
            } else {
                err.message().to_owned()
            };
            self.fail_or_cancel_job(job_id, &manifest.id, None, cancelled, msg.clone());
            return Err(if cancelled {
                HubError::Cancelled(msg)
            } else {
                err
            });
        }

        let hub = self.clone();
        let jid = job_id.to_owned();
        let mid = manifest.id.clone();
        let cb: ProgressCallback = Arc::new(move |ev| hub.update_job_progress(&jid, &mid, ev));

        let (res, post_vram) = self
            .inner
            .media_worker
            .run_image(manifest.id.clone(), req, cb, Arc::clone(&cancel))
            .await;
        let out = match res {
            Ok(o) => o,
            Err(EngineError::Cancelled) => {
                self.fail_or_cancel_job(
                    job_id,
                    &manifest.id,
                    Some(post_vram),
                    true,
                    "generation cancelled".to_owned(),
                );
                return Err(HubError::Cancelled("generation cancelled".to_owned()));
            }
            Err(e) => {
                let msg = e.to_string();
                self.fail_or_cancel_job(job_id, &manifest.id, Some(post_vram), false, msg.clone());
                return Err(HubError::Internal(msg));
            }
        };

        let png = match encode_png_bytes(&out.image) {
            Ok(b) => b,
            Err(e) => {
                let msg = e.to_string();
                self.fail_or_cancel_job(job_id, &manifest.id, Some(post_vram), false, msg.clone());
                return Err(HubError::Internal(msg));
            }
        };
        if cancel.load(Ordering::SeqCst) {
            self.fail_or_cancel_job(
                job_id,
                &manifest.id,
                Some(post_vram),
                true,
                "generation cancelled".to_owned(),
            );
            return Err(HubError::Cancelled("generation cancelled".to_owned()));
        }
        let b64 = BASE64.encode(&png);
        let art_id = self.store_artifact("image/png", png);
        let art_url = format!("/v1/artifacts/{art_id}");

        if !self.try_finish_job(
            job_id,
            &manifest.id,
            Some(post_vram),
            JobStatusResponse {
                job_id: job_id.to_owned(),
                model_id: manifest.id.clone(),
                status: "completed".to_owned(),
                progress: None,
                error: None,
                artifact_id: Some(art_id.clone()),
                artifact_url: Some(art_url.clone()),
                audio_artifact_id: None,
                audio_artifact_url: None,
                preview_artifact_id: Some(art_id.clone()),
                preview_artifact_url: Some(art_url.clone()),
                width: Some(out.image.width),
                height: Some(out.image.height),
                frames: Some(1),
                fps: None,
                seed: Some(out.seed),
                elapsed_ms: Some(out.elapsed_ms),
            },
            vec![art_id.clone()],
            out.steps,
        ) {
            return Err(HubError::Cancelled("generation cancelled".to_owned()));
        }

        Ok(ImageGenerationApiResponse {
            created: unix_now(),
            model: manifest.id.clone(),
            seed: out.seed,
            steps: out.steps,
            elapsed_ms: out.elapsed_ms,
            artifact_id: art_id,
            artifact_url: art_url,
            data: vec![ImageDataItem {
                b64_json: b64,
                width: out.image.width,
                height: out.image.height,
            }],
        })
    }

    async fn run_video_job_owned(
        &self,
        job_id: &str,
        manifest: &ModelManifest,
        req: VideoRequest,
        cancel: Arc<AtomicBool>,
        cancel_notify: Arc<Notify>,
    ) -> Result<VideoGenerationApiResponse, HubError> {
        let Some(_guard) =
            acquire_write_or_cancel(&self.inner.residency_gate, &cancel, &cancel_notify).await
        else {
            drop(req);
            self.fail_or_cancel_job(
                job_id,
                &manifest.id,
                None,
                true,
                "generation cancelled".to_owned(),
            );
            return Err(HubError::Cancelled("generation cancelled".to_owned()));
        };
        if !self.inner.jobs.lock().unwrap().try_claim_running(job_id) {
            drop(req);
            self.fail_or_cancel_job(
                job_id,
                &manifest.id,
                None,
                true,
                "generation cancelled".to_owned(),
            );
            return Err(HubError::Cancelled("generation cancelled".to_owned()));
        }
        if let Err(err) = self
            .switch_residency_locked(manifest, false, Some(job_id))
            .await
        {
            drop(req);
            let cancelled = cancel.load(Ordering::SeqCst);
            let msg = if cancelled {
                "generation cancelled".to_owned()
            } else {
                err.message().to_owned()
            };
            self.fail_or_cancel_job(job_id, &manifest.id, None, cancelled, msg.clone());
            return Err(if cancelled {
                HubError::Cancelled(msg)
            } else {
                err
            });
        }

        let hub = self.clone();
        let jid = job_id.to_owned();
        let mid = manifest.id.clone();
        let cb: ProgressCallback = Arc::new(move |ev| hub.update_job_progress(&jid, &mid, ev));

        let (res, post_vram) = self
            .inner
            .media_worker
            .run_video(manifest.id.clone(), req, cb, Arc::clone(&cancel))
            .await;
        let out = match res {
            Ok(o) => o,
            Err(EngineError::Cancelled) => {
                self.fail_or_cancel_job(
                    job_id,
                    &manifest.id,
                    Some(post_vram),
                    true,
                    "generation cancelled".to_owned(),
                );
                return Err(HubError::Cancelled("generation cancelled".to_owned()));
            }
            Err(e) => {
                let msg = e.to_string();
                self.fail_or_cancel_job(job_id, &manifest.id, Some(post_vram), false, msg.clone());
                return Err(HubError::Internal(msg));
            }
        };

        let width = out.frames.first().map_or(0, |f| f.width);
        let height = out.frames.first().map_or(0, |f| f.height);
        let avi = match encode_mjpeg_avi(&out) {
            Ok(b) => b,
            Err(e) => {
                let msg = e.to_string();
                self.fail_or_cancel_job(job_id, &manifest.id, Some(post_vram), false, msg.clone());
                return Err(HubError::Internal(msg));
            }
        };
        if cancel.load(Ordering::SeqCst) {
            self.fail_or_cancel_job(
                job_id,
                &manifest.id,
                Some(post_vram),
                true,
                "generation cancelled".to_owned(),
            );
            return Err(HubError::Cancelled("generation cancelled".to_owned()));
        }
        let art_id = self.store_artifact("video/x-msvideo", avi);
        let art_url = format!("/v1/artifacts/{art_id}");

        let preview_id = out
            .frames
            .first()
            .and_then(|f| encode_png_bytes(f).ok())
            .map(|png| self.store_artifact("image/png", png));
        let preview_url = preview_id.as_ref().map(|id| format!("/v1/artifacts/{id}"));

        let audio_id = out
            .audio
            .as_ref()
            .map(|a| self.store_artifact("audio/wav", encode_wav_bytes(a)));
        let audio_url = audio_id.as_ref().map(|id| format!("/v1/artifacts/{id}"));

        let mut owned_artifacts = vec![art_id.clone()];
        if let Some(pid) = &preview_id {
            owned_artifacts.push(pid.clone());
        }
        if let Some(aid) = &audio_id {
            owned_artifacts.push(aid.clone());
        }

        if !self.try_finish_job(
            job_id,
            &manifest.id,
            Some(post_vram),
            JobStatusResponse {
                job_id: job_id.to_owned(),
                model_id: manifest.id.clone(),
                status: "completed".to_owned(),
                progress: None,
                error: None,
                artifact_id: Some(art_id.clone()),
                artifact_url: Some(art_url.clone()),
                audio_artifact_id: audio_id.clone(),
                audio_artifact_url: audio_url.clone(),
                preview_artifact_id: preview_id.clone(),
                preview_artifact_url: preview_url.clone(),
                width: Some(width),
                height: Some(height),
                frames: Some(out.frames.len() as u32),
                fps: Some(out.fps),
                seed: Some(out.seed),
                elapsed_ms: Some(out.elapsed_ms),
            },
            owned_artifacts,
            out.steps,
        ) {
            return Err(HubError::Cancelled("generation cancelled".to_owned()));
        }

        Ok(VideoGenerationApiResponse {
            created: unix_now(),
            model: manifest.id.clone(),
            seed: out.seed,
            steps: out.steps,
            elapsed_ms: out.elapsed_ms,
            width,
            height,
            frames: out.frames.len() as u32,
            fps: out.fps,
            artifact_id: art_id,
            artifact_url: art_url,
            audio_artifact_id: audio_id,
            audio_artifact_url: audio_url,
            preview_artifact_id: preview_id,
            preview_artifact_url: preview_url,
        })
    }
}

/// Acquires the exclusive residency write lock, waking immediately if the queued
/// job is cancelled so its decoded payload and admission slot are released now.
async fn acquire_write_or_cancel<'a>(
    gate: &'a tokio::sync::RwLock<()>,
    cancel: &AtomicBool,
    cancel_notify: &Notify,
) -> Option<RwLockWriteGuard<'a, ()>> {
    let notified = cancel_notify.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    if cancel.load(Ordering::SeqCst) {
        return None;
    }
    tokio::select! {
        biased;
        _ = notified => None,
        guard = gate.write() => {
            if cancel.load(Ordering::SeqCst) {
                None
            } else {
                Some(guard)
            }
        }
    }
}

#[allow(clippy::arc_with_non_send_sync)]
fn ensure_residency_mgr<'a>(
    slot: &'a mut Option<ResidencyManager>,
    ordinal: usize,
    registry: &ModelRegistry,
) -> Result<&'a mut ResidencyManager, String> {
    if slot.is_none() {
        let ctx = Arc::new(Context::new(ordinal).map_err(|e| e.to_string())?);
        *slot = Some(ResidencyManager::new(
            ctx,
            registry.clone(),
            default_media_loader(),
        ));
    }
    Ok(slot.as_mut().expect("initialized"))
}

fn probe_device_info(ordinal: usize) -> (String, String, u64) {
    let Ok(ctx) = Context::new(ordinal) else {
        return (format!("cuda:{ordinal}"), "unknown".to_owned(), 0);
    };
    match DeviceProfile::probe(&ctx, ordinal) {
        Ok(p) => (p.name, p.sm.to_string(), p.vram_bytes),
        Err(_) => (format!("cuda:{ordinal}"), "unknown".to_owned(), 0),
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
