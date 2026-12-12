use std::sync::Arc;

use ion_hal::{Context, DeviceProfile};
use ion_model::{ModelKind, ModelManifest};
use tokio::sync::OwnedRwLockReadGuard;

use super::{HubError, ServerHub};
use crate::server::types::TextRuntimeOverrides;
use crate::server::worker::{ActiveJobStatus, ServerStatusSnapshot, WorkerHandle};

pub(super) struct ActiveServerState {
    pub(super) model_id: Option<String>,
    pub(super) text_worker: Option<WorkerHandle>,
    pub(super) media_vram_bytes: u64,
    pub(super) active_job: Option<ActiveJobStatus>,
}

impl ServerHub {
    pub fn resolve_model_id(
        &self,
        requested: Option<&str>,
        kind: ModelKind,
    ) -> Result<ModelManifest, HubError> {
        let registry = &self.inner.registry;
        let id = match requested {
            Some(explicit) => explicit.to_owned(),
            None => {
                let fallback = self
                    .active_model_id()
                    .unwrap_or_else(|| registry.default_id().to_owned());
                registry
                    .get(&fallback)
                    .ok()
                    .filter(|manifest| manifest.kind == kind)
                    .or_else(|| registry.iter().find(|manifest| manifest.kind == kind))
                    .map_or(fallback.clone(), |manifest| manifest.id.clone())
            }
        };
        registry
            .get(&id)
            .cloned()
            .map_err(|e| HubError::ModelNotFound(e.to_string()))
    }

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
        let overrides = overrides.clone();
        let handle = tokio::spawn(async move {
            let _guard = hub.inner.residency_gate.write().await;
            let force_reload = hub.apply_text_overrides(&overrides);
            hub.switch_residency_locked(&manifest, force_reload, None)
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

    pub(super) async fn switch_residency_locked(
        &self,
        manifest: &ModelManifest,
        force_reload: bool,
        job_id: Option<&str>,
    ) -> Result<(), HubError> {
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
            return Ok(());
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
                let weights_load =
                    (manifest.kind == ModelKind::Text).then(|| load_started.elapsed());
                recorder.load_finished(&manifest.id, weights_load, weight_format.clone());
            }
            Err(_) => recorder.load_failed(&manifest.id),
        }
        loaded?;
        Ok(())
    }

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
            ModelKind::Image | ModelKind::Video | ModelKind::Mesh => {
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

    pub async fn acquire_text_worker(
        &self,
        requested: Option<&str>,
    ) -> Result<(WorkerHandle, String, OwnedRwLockReadGuard<()>), HubError> {
        let manifest = self.resolve_model_id(requested, ModelKind::Text)?;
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
}

pub(super) fn probe_device_info(ordinal: usize) -> (String, String, u64) {
    let Ok(ctx) = Context::new(ordinal) else {
        return (format!("cuda:{ordinal}"), "unknown".to_owned(), 0);
    };
    match DeviceProfile::probe(&ctx, ordinal) {
        Ok(p) => (p.name, p.sm.to_string(), p.vram_bytes),
        Err(_) => (format!("cuda:{ordinal}"), "unknown".to_owned(), 0),
    }
}
