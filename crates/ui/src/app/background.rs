use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use gpui::Context;
use ion_engine::{WorkflowArtifact, WorkflowStage};
use ion_model::ModelKind;

use super::{BgUpdate, IonStudioApp, Page, TOAST_DURATION_SECS};
use crate::media::VideoFrames;
use crate::workflow::SessionItem;

impl IonStudioApp {
    pub(super) fn start_poll_loop(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let mut ui_tick = 0u32;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(33))
                    .await;
                ui_tick = ui_tick.wrapping_add(1);
                let ok = this.update(cx, |app, cx| {
                    let mut changed = app.drain_inbox(cx);
                    if app.tick_media_playback(cx) {
                        changed = true;
                    }
                    if app.window_active && ui_tick % 4 == 0 {
                        app.tick_input_blinks(cx);
                    }
                    if let Some(at) = app.saved_note_at
                        && at.elapsed().as_secs_f64() >= TOAST_DURATION_SECS
                    {
                        app.saved_note = None;
                        app.saved_note_at = None;
                        changed = true;
                    }
                    if app.window_active && app.running && ui_tick % 3 == 0 {
                        changed = true;
                    }
                    if !app.running {
                        app.refresh_ticks = app.refresh_ticks.wrapping_add(1);
                        let poll_interval = if app.connected { 75 } else { 8 };
                        if app.refresh_ticks >= poll_interval && !app.refresh_in_flight {
                            app.refresh_ticks = 0;
                            app.spawn_refresh();
                        }
                    }
                    if changed {
                        cx.notify();
                    }
                });
                if ok.is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    fn drain_inbox(&mut self, cx: &mut Context<Self>) -> bool {
        let items: Vec<BgUpdate> = {
            let mut guard = self.inbox.lock().unwrap();
            if guard.is_empty() {
                return false;
            }
            guard.drain(..).collect()
        };
        for ev in items {
            self.apply_update(ev, cx);
        }
        self.keep_selection_in_view();
        true
    }

    fn apply_update(&mut self, ev: BgUpdate, cx: &mut Context<Self>) {
        match ev {
            BgUpdate::Refreshed {
                generation,
                models,
                status,
            } => {
                self.refresh_in_flight = false;
                if generation != self.sync_generation {
                    return;
                }
                if !self.connected
                    && self
                        .error_banner
                        .as_deref()
                        .is_some_and(|message| message.starts_with("Server unreachable:"))
                {
                    self.error_banner = None;
                }
                self.connected = true;
                self.autostarted_at = None;
                self.models = models;
                self.status = status;
                self.sync_text_engine_from_status(false);

                let selection_missing = self.selected_model_id.is_empty()
                    || !self.models.iter().any(|m| m.id == self.selected_model_id);
                if selection_missing {
                    let initial_id = if !self.status.model_id.is_empty()
                        && self.models.iter().any(|m| m.id == self.status.model_id)
                    {
                        Some(self.status.model_id.clone())
                    } else {
                        self.models
                            .iter()
                            .find(|model| model.active)
                            .map(|model| model.id.clone())
                            .or_else(|| self.first_model_of_kind(ModelKind::Image))
                            .or_else(|| self.models.first().map(|m| m.id.clone()))
                    };
                    if let Some(id) = initial_id {
                        self.select_model_ui(id, cx);
                    }
                }
            }
            BgUpdate::RefreshFailed { generation, msg } => {
                self.refresh_in_flight = false;
                if generation != self.sync_generation {
                    return;
                }
                self.connected = false;
                if !self.is_booting() {
                    self.error_banner = Some(format!("Server unreachable: {msg}"));
                }
            }
            BgUpdate::ResidencyChanged {
                generation,
                status,
                note,
            } => {
                if generation != self.sync_generation {
                    return;
                }
                self.sync_generation = self.sync_generation.wrapping_add(1);
                self.switching = false;
                self.running = false;
                self.run_started_at = None;
                self.progress = None;
                self.live_preview = None;
                self.error_banner = None;
                self.set_toast(note);
                self.status = status;
                self.sync_text_engine_from_status(true);
            }
            BgUpdate::JobStarted(job_id) => {
                self.active_job_id = Some(job_id);
            }
            BgUpdate::ChatReasoningExpected => self.chat.expect_reasoning(),
            BgUpdate::ChatDelta(piece) => {
                self.chat.push_delta(&piece);
                if let Some(progress) = &mut self.progress {
                    progress.stage = "generating".to_owned();
                }
            }
            BgUpdate::ChatDone {
                model_id,
                prompt,
                reply,
                elapsed_ms,
                tokens,
            } => {
                self.running = false;
                self.run_started_at = None;
                self.progress = None;
                self.error_banner = None;
                let submitted = self.chat.finish(&reply, elapsed_ms, tokens);
                if let Some(draft) = self.drafts.get_mut(&ModelKind::Text)
                    && submitted == Some(draft.prompt.as_str())
                {
                    draft.prompt.clear();
                    if self.selected_kind == ModelKind::Text {
                        self.prompt_input.update(cx, |input, cx| input.clear(cx));
                    }
                }
                let id = format!("txt-{}", self.session.items.len() + 1);
                self.session.record(
                    SessionItem {
                        id,
                        model_id,
                        prompt,
                        negative_prompt: None,
                        seed: None,
                        artifact: WorkflowArtifact::Text { content: reply },
                        artifact_url: None,
                        audio_url: None,
                        preview_png: None,
                        preview_image: None,
                        video_frames: VideoFrames::default(),
                        mesh: None,
                        waveform_bars: Vec::new(),
                        wav_bytes: None,
                        audio_duration_secs: 0.0,
                        parent_ids: Vec::new(),
                        elapsed_ms,
                    },
                    WorkflowStage::TextGenerate,
                    Vec::new(),
                );
                self.spawn_refresh();
            }
            BgUpdate::MediaProgress {
                update,
                preview_image,
            } => {
                if update.vram_mib > 0 {
                    self.status.vram_used_bytes = update.vram_mib * 1024 * 1024;
                }
                if update.vram_total_mib > 0 {
                    self.status.vram_total_bytes = update.vram_total_mib * 1024 * 1024;
                }
                if let Some(img_arc) = preview_image {
                    self.live_preview = Some(img_arc);
                }
                self.progress = Some(update);
            }
            BgUpdate::MediaDone {
                prompt,
                negative_prompt,
                kind,
                input_node_ids,
                job,
                preview_image,
                video_frames,
                mesh,
                waveform_bars,
                audio_duration_secs,
            } => {
                self.running = false;
                self.run_started_at = None;
                self.active_job_id = None;
                self.progress = None;
                self.live_preview = None;
                self.error_banner = None;
                let (artifact, stage) = match kind {
                    ModelKind::Image => (
                        WorkflowArtifact::Image {
                            artifact_id: job.artifact_id.clone(),
                            width: job.width,
                            height: job.height,
                        },
                        WorkflowStage::DecodeImage,
                    ),
                    ModelKind::Video => (
                        WorkflowArtifact::Video {
                            artifact_id: job.artifact_id.clone(),
                            width: job.width,
                            height: job.height,
                            frames: job.frames,
                            fps: job.fps,
                            has_audio: job.audio_url.is_some(),
                        },
                        WorkflowStage::DecodeVideo,
                    ),
                    ModelKind::Mesh => (
                        WorkflowArtifact::Mesh {
                            artifact_id: job.artifact_id.clone(),
                            vertices: job.vertex_count,
                            faces: job.face_count,
                        },
                        WorkflowStage::DecodeMesh,
                    ),
                    ModelKind::Text => (
                        WorkflowArtifact::Text {
                            content: String::new(),
                        },
                        WorkflowStage::TextGenerate,
                    ),
                };
                let is_video_clip = video_frames.len() > 1;
                let wav_bytes = job.wav_bytes.map(Arc::new);
                let item_id = job.job_id.clone();
                self.session.record(
                    SessionItem {
                        id: item_id.clone(),
                        model_id: job.model_id,
                        prompt,
                        negative_prompt,
                        seed: job.seed,
                        artifact,
                        artifact_url: Some(job.artifact_url),
                        audio_url: job.audio_url,
                        preview_png: job.preview_png.map(Arc::new),
                        preview_image,
                        video_frames,
                        mesh,
                        waveform_bars,
                        wav_bytes: wav_bytes.clone(),
                        audio_duration_secs,
                        parent_ids: input_node_ids.clone(),
                        elapsed_ms: job.elapsed_ms,
                    },
                    stage,
                    input_node_ids,
                );
                self.video_frame_idx = 0;
                self.last_frame_advance = Instant::now();
                self.video_playing = is_video_clip;
                self.audio_player.stop();
                self.audio_playhead = None;
                if is_video_clip
                    && self.window_active
                    && self.page == Page::Studio
                    && self.selected_kind == ModelKind::Video
                    && let Some(wav) = wav_bytes
                {
                    self.audio_player.play(item_id, wav, audio_duration_secs);
                }
                self.spawn_refresh();
            }
            BgUpdate::JobError(msg) => {
                if self.text_run_active() {
                    let elapsed_ms = self
                        .run_started_at
                        .map_or(0, |t| t.elapsed().as_millis() as u64);
                    self.chat.interrupt(elapsed_ms);
                }
                self.running = false;
                self.switching = false;
                self.run_started_at = None;
                self.active_job_id = None;
                self.progress = None;
                self.live_preview = None;
                self.error_banner = Some(msg);
                self.spawn_refresh();
            }
            BgUpdate::VideoFramesReady { request, frames } => {
                let current_frame = (self.shown_item_id() == Some(request.item_id.as_str()))
                    .then_some(self.video_frame_idx);
                self.video_cache.finish(request, frames, current_frame, cx);
            }
            BgUpdate::NoticeError(error) => self.error_banner = Some(error),
            BgUpdate::AttachmentPicked { kind, result } => self.finish_attachment(kind, result),
            BgUpdate::SaveFinished(result) => {
                self.file_dialog_open = false;
                match result {
                    Ok(Some(note)) => self.set_toast(note),
                    Ok(None) => {}
                    Err(error) => self.error_banner = Some(error),
                }
            }
        }
    }

    pub(super) fn cancel_active_job(&mut self, cx: &mut Context<Self>) {
        if self.run_kind == ModelKind::Text {
            self.chat_cancel.store(true, Ordering::Relaxed);
            self.set_toast("Stopping text stream...");
            cx.notify();
            return;
        }
        let Some(job_id) = self.active_job_id.clone() else {
            return;
        };
        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        self.set_toast("Stopping job...");
        cx.notify();
        std::thread::spawn(move || {
            if let Err(e) = client.cancel_job(&job_id) {
                inbox
                    .lock()
                    .unwrap()
                    .push(BgUpdate::NoticeError(format!("Stop failed: {e}")));
            }
        });
    }
}
