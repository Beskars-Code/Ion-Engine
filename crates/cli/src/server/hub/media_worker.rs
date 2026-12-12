use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread;

use ion_engine::{
    EngineError, ImageOutput, ImageRequest, MeshOutput, MeshRequest, ModelRegistry,
    ProgressCallback, ResidencyManager, VideoOutput, VideoRequest, default_media_loader,
};
use ion_hal::Context;
use tokio::sync::{mpsc, oneshot};

pub(super) struct MediaWorker {
    tx: mpsc::UnboundedSender<MediaCommand>,
}

pub(super) enum MediaCommand {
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
    RunMesh {
        model_id: String,
        req: MeshRequest,
        on_progress: ProgressCallback,
        cancel: Arc<AtomicBool>,
        reply: oneshot::Sender<(Result<MeshOutput, EngineError>, u64)>,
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
                            let out =
                                run_resident(&mut manager, ordinal, &registry, &model_id, |m| {
                                    m.generate_image(
                                        &model_id,
                                        &req,
                                        Some(&on_progress),
                                        Some(cancel.as_ref()),
                                    )
                                });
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
                            let out =
                                run_resident(&mut manager, ordinal, &registry, &model_id, |m| {
                                    m.generate_video(
                                        &model_id,
                                        &req,
                                        Some(&on_progress),
                                        Some(cancel.as_ref()),
                                    )
                                });
                            drop(req);
                            let _ = reply.send(out);
                        }
                        MediaCommand::RunMesh {
                            model_id,
                            req,
                            on_progress,
                            cancel,
                            reply,
                        } => {
                            let out =
                                run_resident(&mut manager, ordinal, &registry, &model_id, |m| {
                                    m.generate_mesh(
                                        &model_id,
                                        &req,
                                        Some(&on_progress),
                                        Some(cancel.as_ref()),
                                    )
                                });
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

    /// Sends one generation to the worker thread and waits for its result and the VRAM the
    /// model holds afterwards.
    pub(super) async fn run<T>(
        &self,
        command: impl FnOnce(oneshot::Sender<(Result<T, EngineError>, u64)>) -> MediaCommand,
    ) -> (Result<T, EngineError>, u64) {
        let (tx, rx) = oneshot::channel();
        let gone = |what: &str| (Err(EngineError::InvalidMediaRequest(what.to_owned())), 0);
        if self.tx.send(command(tx)).is_err() {
            return gone("media worker closed");
        }
        rx.await.unwrap_or_else(|_| gone("media worker dropped"))
    }
}

/// Runs one generation on the resident media model and reports the VRAM it holds afterwards.
fn run_resident<T>(
    manager: &mut Option<ResidencyManager>,
    ordinal: usize,
    registry: &ModelRegistry,
    model_id: &str,
    generate: impl FnOnce(&mut ResidencyManager) -> Result<T, EngineError>,
) -> (Result<T, EngineError>, u64) {
    let manager = match ensure_residency_mgr(manager, ordinal, registry) {
        Ok(manager) => manager,
        Err(msg) => return (Err(EngineError::InvalidMediaRequest(msg)), 0),
    };
    let result = if manager.active_id() == Some(model_id) {
        generate(manager)
    } else {
        Err(EngineError::InvalidMediaRequest(format!(
            "media model `{model_id}` is not active on residency owner"
        )))
    };
    (result, manager.active_vram_bytes())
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
