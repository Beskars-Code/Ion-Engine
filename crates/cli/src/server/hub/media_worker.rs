use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread;

use ion_engine::{
    EngineError, ImageOutput, ImageRequest, ModelRegistry, ProgressCallback, ResidencyManager,
    VideoOutput, VideoRequest, default_media_loader,
};
use ion_hal::Context;
use tokio::sync::{mpsc, oneshot};

pub(super) struct MediaWorker {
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
    pub(super) fn spawn(ordinal: usize, registry: ModelRegistry) -> Self {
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

    pub(super) async fn unload(&self) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(MediaCommand::Unload { reply: tx })
            .map_err(|_| "media worker closed".to_owned())?;
        rx.await.map_err(|_| "media worker dropped".to_owned())?
    }

    pub(super) async fn activate(&self, model_id: String) -> Result<u64, String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(MediaCommand::Activate {
                model_id,
                reply: tx,
            })
            .map_err(|_| "media worker closed".to_owned())?;
        rx.await.map_err(|_| "media worker dropped".to_owned())?
    }

    pub(super) async fn run_image(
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

    pub(super) async fn run_video(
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

fn ensure_residency_mgr<'a>(
    slot: &'a mut Option<ResidencyManager>,
    ordinal: usize,
    registry: &ModelRegistry,
) -> Result<&'a mut ResidencyManager, String> {
    if slot.is_none() {
        let ctx = Context::new(ordinal).map_err(|e| e.to_string())?.into();
        *slot = Some(ResidencyManager::new(
            ctx,
            registry.clone(),
            default_media_loader(),
        ));
    }
    Ok(slot.as_mut().expect("initialized"))
}
