use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ion_engine::ProgressEvent;
use tokio::sync::{Notify, broadcast};

use super::artifacts::{ArtifactStore, PendingArtifact, StoredArtifact};
use super::{HubError, HubInner, ServerHub};
use crate::server::telemetry::RequestRecord;
use crate::server::types::JobStatusResponse;

const MAX_RETAINED_JOBS: usize = 64;
const MAX_ACTIVE_MEDIA_JOBS: usize = 16;
static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

pub(super) const CANCELLED_MESSAGE: &str = "generation cancelled";

struct JobEntry {
    status: JobStatusResponse,
    events: broadcast::Sender<JobStatusResponse>,
    cancel: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
}

pub(super) struct MediaJob {
    pub(super) id: String,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) cancel_notify: Arc<Notify>,
    inner: Arc<HubInner>,
}

impl Drop for MediaJob {
    fn drop(&mut self) {
        self.inner.jobs.lock().unwrap().active_slots -= 1;
    }
}

#[derive(Default)]
pub(super) struct JobStore {
    map: HashMap<String, JobEntry>,
    completed_order: VecDeque<String>,
    active_slots: usize,
    artifacts: ArtifactStore,
}

impl JobStore {
    pub(super) fn try_claim_running(&mut self, id: &str) -> bool {
        let Some(entry) = self.map.get_mut(id) else {
            return false;
        };
        if entry.status.status != "queued" || entry.cancel.load(Ordering::SeqCst) {
            return false;
        }
        entry.status.status = "running".to_owned();
        entry.notify();
        true
    }

    pub(super) fn update_progress(&mut self, id: &str, progress: ProgressEvent) {
        if let Some(entry) = self.map.get_mut(id)
            && entry.status.status == "running"
        {
            entry.status.progress = Some(progress);
            entry.notify();
        }
    }

    fn retain_completed(&mut self, id: &str) {
        self.completed_order.push_back(id.to_owned());
        if self.completed_order.len() > MAX_RETAINED_JOBS
            && let Some(oldest) = self.completed_order.pop_front()
            && let Some(entry) = self.map.remove(&oldest)
        {
            let status = entry.status;
            for id in [
                status.artifact_id,
                status.preview_artifact_id,
                status.audio_artifact_id,
            ]
            .into_iter()
            .flatten()
            {
                self.artifacts.remove(&id);
            }
        }
    }
}

impl JobEntry {
    fn notify(&self) {
        if self.events.receiver_count() != 0 {
            let _ = self.events.send(self.status.clone());
        }
    }
}

pub fn is_terminal_status(status: &str) -> bool {
    matches!(status, "completed" | "failed" | "cancelled")
}

impl ServerHub {
    pub(super) fn create_job(&self, model_id: &str) -> Result<MediaJob, HubError> {
        let mut store = self.inner.jobs.lock().unwrap();
        if store.active_slots >= MAX_ACTIVE_MEDIA_JOBS {
            return Err(HubError::Overloaded(format!(
                "too many queued media jobs (limit {MAX_ACTIVE_MEDIA_JOBS})"
            )));
        }
        let id = format!("job-{}", NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed));
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        let (events, _) = broadcast::channel(64);
        store.map.insert(
            id.clone(),
            JobEntry {
                status: JobStatusResponse {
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
                },
                events,
                cancel: Arc::clone(&cancel),
                cancel_notify: Arc::clone(&cancel_notify),
            },
        );
        store.active_slots += 1;
        Ok(MediaJob {
            id,
            cancel,
            cancel_notify,
            inner: Arc::clone(&self.inner),
        })
    }

    pub fn cancel_job(&self, job_id: &str) -> Result<JobStatusResponse, HubError> {
        let mut store = self.inner.jobs.lock().unwrap();
        let Some(entry) = store.map.get(job_id) else {
            return Err(HubError::JobNotFound(format!("unknown job `{job_id}`")));
        };
        entry.cancel.store(true, Ordering::SeqCst);
        entry.cancel_notify.notify_waiters();
        let mut status = entry.status.clone();
        if status.status == "queued" {
            status.status = "cancelled".to_owned();
            status.error = Some(CANCELLED_MESSAGE.to_owned());
            self.finish_job(&mut store, status.clone(), None);
        }
        Ok(status)
    }

    pub fn get_job(&self, job_id: &str) -> Option<JobStatusResponse> {
        let store = self.inner.jobs.lock().unwrap();
        Some(store.map.get(job_id)?.status.clone())
    }

    pub fn subscribe_job(
        &self,
        job_id: &str,
    ) -> Option<(JobStatusResponse, broadcast::Receiver<JobStatusResponse>)> {
        let store = self.inner.jobs.lock().unwrap();
        let entry = store.map.get(job_id)?;
        Some((entry.status.clone(), entry.events.subscribe()))
    }

    pub fn get_artifact(&self, id: &str) -> Option<StoredArtifact> {
        self.inner.jobs.lock().unwrap().artifacts.get(id)
    }

    pub(super) fn complete_job(
        &self,
        status: JobStatusResponse,
        artifacts: Vec<PendingArtifact>,
        steps: u32,
    ) -> Result<(), HubError> {
        let mut store = self.inner.jobs.lock().unwrap();
        let cancelled = store.map.get(&status.job_id).is_none_or(|entry| {
            is_terminal_status(&entry.status.status) || entry.cancel.load(Ordering::SeqCst)
        });
        if cancelled {
            let err = HubError::Cancelled(CANCELLED_MESSAGE.to_owned());
            self.fail_job_locked(&mut store, &status.job_id, &err);
            return Err(err);
        }
        if let Err(err) = store.artifacts.publish(artifacts) {
            self.fail_job_locked(&mut store, &status.job_id, &err);
            return Err(err);
        }
        self.finish_job(&mut store, status, Some(steps));
        Ok(())
    }

    pub(super) fn fail_job(&self, id: &str, err: &HubError) {
        self.fail_job_locked(&mut self.inner.jobs.lock().unwrap(), id, err);
    }

    fn fail_job_locked(&self, store: &mut JobStore, id: &str, err: &HubError) {
        let Some(entry) = store.map.get(id) else {
            return;
        };
        if is_terminal_status(&entry.status.status) {
            return;
        }
        let mut status = entry.status.clone();
        status.status = if matches!(err, HubError::Cancelled(_)) {
            "cancelled".to_owned()
        } else {
            "failed".to_owned()
        };
        status.error = Some(err.message().to_owned());
        self.finish_job(store, status, None);
    }

    fn finish_job(&self, store: &mut JobStore, status: JobStatusResponse, steps: Option<u32>) {
        let id = status.job_id.clone();
        let entry = store.map.get_mut(&id).expect("tracked job");
        let record = self
            .inner
            .registry
            .get(&status.model_id)
            .ok()
            .and_then(|manifest| {
                RequestRecord::media(manifest.kind, &entry.status, &status, steps)
            });
        if let Some(record) = record {
            self.inner
                .telemetry
                .recorder()
                .record(&status.model_id, record);
        }
        entry.status = status;
        entry.notify();
        store.retain_completed(&id);
    }
}
