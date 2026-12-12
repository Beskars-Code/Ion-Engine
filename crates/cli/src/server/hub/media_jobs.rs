use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_engine::media::codec::{encode_mjpeg_avi, encode_png_bytes, encode_wav_bytes};
use ion_engine::{
    EngineError, ImageOutput, ImageRequest, MeshRequest, ProgressCallback, ProgressEvent,
    ProgressStage, VideoOutput, VideoRequest,
};
use ion_model::ModelManifest;
use tokio::sync::{RwLockWriteGuard, oneshot};

use super::artifacts::PendingArtifact;
use super::jobs::{CANCELLED_MESSAGE, MediaJob};
use super::media_worker::MediaCommand;
use super::{HubError, ServerHub};
use crate::server::types::{
    ImageDataItem, ImageGenerationApiResponse, JobStatusResponse, VideoGenerationApiResponse,
};
use crate::server::worker::ActiveJobStatus;

type JobResult<T> = Result<(String, oneshot::Receiver<Result<T, HubError>>), HubError>;

impl ServerHub {
    pub fn submit_image_job(
        &self,
        manifest: ModelManifest,
        req: ImageRequest,
    ) -> JobResult<ImageGenerationApiResponse> {
        let job = self.create_job(&manifest.id)?;
        let (done_tx, done_rx) = oneshot::channel();
        let hub = self.clone();
        let job_id = job.id.clone();

        tokio::spawn(async move {
            let result = hub.run_image_job(&job, &manifest, req).await;
            let _ = done_tx.send(result);
        });
        Ok((job_id, done_rx))
    }

    pub fn submit_video_job(
        &self,
        manifest: ModelManifest,
        req: VideoRequest,
    ) -> JobResult<VideoGenerationApiResponse> {
        let job = self.create_job(&manifest.id)?;
        let (done_tx, done_rx) = oneshot::channel();
        let hub = self.clone();
        let job_id = job.id.clone();

        tokio::spawn(async move {
            let result = hub.run_video_job(&job, &manifest, req).await;
            let _ = done_tx.send(result);
        });
        Ok((job_id, done_rx))
    }

    pub fn submit_mesh_job(
        &self,
        manifest: ModelManifest,
        req: MeshRequest,
    ) -> JobResult<JobStatusResponse> {
        let job = self.create_job(&manifest.id)?;
        let (done_tx, done_rx) = oneshot::channel();
        let hub = self.clone();
        let job_id = job.id.clone();

        tokio::spawn(async move {
            let result = hub.run_mesh_job(&job, &manifest, req).await;
            let _ = done_tx.send(result);
        });
        Ok((job_id, done_rx))
    }

    async fn begin_media_job(
        &self,
        job: &MediaJob,
        manifest: &ModelManifest,
    ) -> Result<RwLockWriteGuard<'_, ()>, HubError> {
        let notified = job.cancel_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if job.cancel.load(Ordering::SeqCst) {
            return Err(cancelled());
        }
        let guard = tokio::select! {
            biased;
            _ = notified => return Err(cancelled()),
            guard = self.inner.residency_gate.write() => guard,
        };
        if !self.inner.jobs.lock().unwrap().try_claim_running(&job.id) {
            return Err(cancelled());
        }
        let activation = self
            .switch_residency_locked(manifest, false, Some(&job.id))
            .await;
        let activation = if job.cancel.load(Ordering::SeqCst) {
            Err(cancelled())
        } else {
            activation
        };
        if let Err(err) = activation {
            self.clear_media_job(job, &manifest.id, None);
            self.fail_job(&job.id, &err);
            return Err(err);
        }
        Ok(guard)
    }

    async fn run_image_job(
        &self,
        job: &MediaJob,
        manifest: &ModelManifest,
        req: ImageRequest,
    ) -> Result<ImageGenerationApiResponse, HubError> {
        let _guard = self.begin_media_job(job, manifest).await?;
        let (output, vram) = self
            .inner
            .media_worker
            .run(|reply| MediaCommand::RunImage {
                model_id: manifest.id.clone(),
                req,
                on_progress: self.progress_callback(job, manifest),
                cancel: Arc::clone(&job.cancel),
                reply,
            })
            .await;
        let result = match output {
            Ok(out) if !job.cancel.load(Ordering::SeqCst) => {
                let cancel = Arc::clone(&job.cancel);
                tokio::task::spawn_blocking(move || encode_image(out, &cancel))
                    .await
                    .map_err(|err| HubError::Internal(err.to_string()))
                    .and_then(|encoded| encoded.map_err(media_error))
            }
            Ok(_) => Err(cancelled()),
            Err(err) => Err(media_error(err)),
        };
        self.clear_media_job(job, &manifest.id, Some(vram));
        let (out, artifact) = result.inspect_err(|err| self.fail_job(&job.id, err))?;
        let url = artifact.url();
        let status = JobStatusResponse {
            job_id: job.id.clone(),
            model_id: manifest.id.clone(),
            status: "completed".to_owned(),
            progress: None,
            error: None,
            artifact_id: Some(artifact.id.clone()),
            artifact_url: Some(url.clone()),
            audio_artifact_id: None,
            audio_artifact_url: None,
            preview_artifact_id: Some(artifact.id.clone()),
            preview_artifact_url: Some(url.clone()),
            width: Some(out.image.width),
            height: Some(out.image.height),
            frames: Some(1),
            fps: None,
            seed: Some(out.seed),
            elapsed_ms: Some(out.elapsed_ms),
            vertex_count: None,
            face_count: None,
        };
        let artifact_id = artifact.id.clone();
        self.complete_job(status, vec![artifact], out.steps)?;

        Ok(ImageGenerationApiResponse {
            created: unix_now(),
            model: manifest.id.clone(),
            seed: out.seed,
            steps: out.steps,
            elapsed_ms: out.elapsed_ms,
            artifact_id,
            artifact_url: url,
            data: vec![out.image],
        })
    }

    async fn run_video_job(
        &self,
        job: &MediaJob,
        manifest: &ModelManifest,
        req: VideoRequest,
    ) -> Result<VideoGenerationApiResponse, HubError> {
        let _guard = self.begin_media_job(job, manifest).await?;
        let (output, vram) = self
            .inner
            .media_worker
            .run(|reply| MediaCommand::RunVideo {
                model_id: manifest.id.clone(),
                req,
                on_progress: self.progress_callback(job, manifest),
                cancel: Arc::clone(&job.cancel),
                reply,
            })
            .await;
        let result = match output {
            Ok(out) if !job.cancel.load(Ordering::SeqCst) => {
                let cancel = Arc::clone(&job.cancel);
                tokio::task::spawn_blocking(move || encode_video(out, &cancel))
                    .await
                    .map_err(|err| HubError::Internal(err.to_string()))
                    .and_then(|encoded| encoded.map_err(media_error))
            }
            Ok(_) => Err(cancelled()),
            Err(err) => Err(media_error(err)),
        };
        self.clear_media_job(job, &manifest.id, Some(vram));
        let out = result.inspect_err(|err| self.fail_job(&job.id, err))?;
        let resp = VideoGenerationApiResponse {
            created: unix_now(),
            model: manifest.id.clone(),
            seed: out.seed,
            steps: out.steps,
            elapsed_ms: out.elapsed_ms,
            width: out.width,
            height: out.height,
            frames: out.frames,
            fps: out.fps,
            artifact_url: out.video.url(),
            artifact_id: out.video.id.clone(),
            audio_artifact_id: out.audio.as_ref().map(|a| a.id.clone()),
            audio_artifact_url: out.audio.as_ref().map(PendingArtifact::url),
            preview_artifact_id: out.preview.as_ref().map(|a| a.id.clone()),
            preview_artifact_url: out.preview.as_ref().map(PendingArtifact::url),
        };
        let status = JobStatusResponse {
            job_id: job.id.clone(),
            model_id: manifest.id.clone(),
            status: "completed".to_owned(),
            progress: None,
            error: None,
            artifact_id: Some(resp.artifact_id.clone()),
            artifact_url: Some(resp.artifact_url.clone()),
            audio_artifact_id: resp.audio_artifact_id.clone(),
            audio_artifact_url: resp.audio_artifact_url.clone(),
            preview_artifact_id: resp.preview_artifact_id.clone(),
            preview_artifact_url: resp.preview_artifact_url.clone(),
            width: Some(resp.width),
            height: Some(resp.height),
            frames: Some(resp.frames),
            fps: Some(resp.fps),
            seed: Some(resp.seed),
            elapsed_ms: Some(resp.elapsed_ms),
            vertex_count: None,
            face_count: None,
        };
        let mut artifacts = vec![out.video];
        artifacts.extend(out.preview);
        artifacts.extend(out.audio);
        self.complete_job(status, artifacts, resp.steps)?;
        Ok(resp)
    }

    async fn run_mesh_job(
        &self,
        job: &MediaJob,
        manifest: &ModelManifest,
        req: MeshRequest,
    ) -> Result<JobStatusResponse, HubError> {
        let _guard = self.begin_media_job(job, manifest).await?;
        let (output, vram) = self
            .inner
            .media_worker
            .run(|reply| MediaCommand::RunMesh {
                model_id: manifest.id.clone(),
                req,
                on_progress: self.progress_callback(job, manifest),
                cancel: Arc::clone(&job.cancel),
                reply,
            })
            .await;
        let result = match output {
            Ok(out) if !job.cancel.load(Ordering::SeqCst) => Ok(out),
            Ok(_) => Err(cancelled()),
            Err(err) => Err(media_error(err)),
        };
        self.clear_media_job(job, &manifest.id, Some(vram));
        let out = result.inspect_err(|err| self.fail_job(&job.id, err))?;
        let artifact = PendingArtifact::new("model/gltf-binary", out.glb);
        let status = JobStatusResponse {
            status: "completed".to_owned(),
            artifact_id: Some(artifact.id.clone()),
            artifact_url: Some(artifact.url()),
            vertex_count: Some(out.vertex_count),
            face_count: Some(out.face_count),
            seed: Some(out.seed),
            elapsed_ms: Some(out.elapsed_ms),
            ..JobStatusResponse::queued(job.id.clone(), manifest.id.clone())
        };
        self.complete_job(status.clone(), vec![artifact], 0)?;
        Ok(status)
    }

    fn progress_callback(&self, job: &MediaJob, manifest: &ModelManifest) -> ProgressCallback {
        let hub = self.clone();
        let job_id = job.id.clone();
        let model_id = manifest.id.clone();
        Arc::new(move |event| hub.update_job_progress(&job_id, &model_id, event))
    }

    fn clear_media_job(&self, job: &MediaJob, model_id: &str, vram: Option<u64>) {
        let mut state = self.inner.active_state.write().unwrap();
        if state
            .active_job
            .as_ref()
            .is_some_and(|a| a.job_id == job.id)
        {
            state.active_job = None;
        }
        if let Some(vram) = vram
            && state.model_id.as_deref() == Some(model_id)
            && state.text_worker.is_none()
        {
            state.media_vram_bytes = vram;
        }
    }

    pub(super) fn emit_switching_progress(&self, job_id: &str, model_id: &str) {
        let progress = ProgressEvent {
            stage: ProgressStage::Switching,
            step: 0,
            total_steps: 1,
            vram_used_mib: 0,
            vram_total_mib: self.inner.vram_total_bytes / (1024 * 1024),
            elapsed_ms: 0,
            message: format!("Loading {model_id} on GPU..."),
            preview_b64: None,
        };
        self.update_job_progress(job_id, model_id, progress);
    }

    fn update_job_progress(&self, job_id: &str, model_id: &str, progress: ProgressEvent) {
        {
            let mut state = self.inner.active_state.write().unwrap();
            let switching = progress.stage == ProgressStage::Switching;
            if switching
                || (state.model_id.as_deref() == Some(model_id) && state.text_worker.is_none())
            {
                if !switching {
                    state.media_vram_bytes = progress.vram_used_mib * 1024 * 1024;
                }
                state.active_job = Some(ActiveJobStatus {
                    job_id: job_id.to_owned(),
                    model_id: model_id.to_owned(),
                    stage: progress.stage,
                    step: progress.step,
                    total_steps: progress.total_steps,
                    message: progress.message.clone(),
                });
            }
        }
        self.inner
            .jobs
            .lock()
            .unwrap()
            .update_progress(job_id, progress);
    }
}

struct EncodedImage {
    image: ImageDataItem,
    seed: u64,
    steps: u32,
    elapsed_ms: u64,
}

fn encode_image(
    out: ImageOutput,
    cancel: &AtomicBool,
) -> Result<(EncodedImage, PendingArtifact), EngineError> {
    let png = encode_png_bytes(&out.image)?;
    if cancel.load(Ordering::SeqCst) {
        return Err(EngineError::Cancelled);
    }
    let image = EncodedImage {
        image: ImageDataItem {
            b64_json: BASE64.encode(&png),
            width: out.image.width,
            height: out.image.height,
        },
        seed: out.seed,
        steps: out.steps,
        elapsed_ms: out.elapsed_ms,
    };
    Ok((image, PendingArtifact::new("image/png", png)))
}

struct EncodedVideo {
    video: PendingArtifact,
    preview: Option<PendingArtifact>,
    audio: Option<PendingArtifact>,
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
    seed: u64,
    steps: u32,
    elapsed_ms: u64,
}

fn encode_video(out: VideoOutput, cancel: &AtomicBool) -> Result<EncodedVideo, EngineError> {
    let first = out
        .frames
        .first()
        .ok_or_else(|| EngineError::InvalidMediaRequest("video output has no frames".into()))?;
    let video = PendingArtifact::new("video/x-msvideo", encode_mjpeg_avi(&out)?);
    if cancel.load(Ordering::SeqCst) {
        return Err(EngineError::Cancelled);
    }
    let preview = encode_png_bytes(first)
        .ok()
        .map(|png| PendingArtifact::new("image/png", png));
    let audio = out
        .audio
        .as_ref()
        .map(|audio| PendingArtifact::new("audio/wav", encode_wav_bytes(audio)));
    Ok(EncodedVideo {
        video,
        preview,
        audio,
        width: first.width,
        height: first.height,
        frames: out.frames.len() as u32,
        fps: out.fps,
        seed: out.seed,
        steps: out.steps,
        elapsed_ms: out.elapsed_ms,
    })
}

fn media_error(err: EngineError) -> HubError {
    match err {
        EngineError::Cancelled => cancelled(),
        _ => HubError::Internal(err.to_string()),
    }
}

fn cancelled() -> HubError {
    HubError::Cancelled(CANCELLED_MESSAGE.to_owned())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}
