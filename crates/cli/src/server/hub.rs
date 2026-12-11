mod artifacts;
mod jobs;
mod media_jobs;
mod media_worker;
mod residency;

use std::sync::{Arc, Mutex, RwLock};

use ion_engine::{ModelDescriptor, ModelRegistry};

use self::jobs::JobStore;
use self::media_worker::MediaWorker;
use self::residency::{ActiveServerState, probe_device_info};
use super::telemetry::{Telemetry, TelemetrySnapshot};
use crate::RuntimeArgs;

pub use self::jobs::is_terminal_status;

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
    residency_gate: Arc<tokio::sync::RwLock<()>>,
    media_worker: MediaWorker,
    jobs: Mutex<JobStore>,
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
                jobs: Mutex::new(JobStore::default()),
                telemetry: Telemetry::new(ordinal),
            }),
        };

        if !lazy {
            let _guard = hub.inner.residency_gate.write().await;
            hub.switch_residency_locked(&first_manifest, false, None)
                .await
                .map_err(|e| anyhow::anyhow!("initial model activation failed: {}", e.message()))?;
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
}
