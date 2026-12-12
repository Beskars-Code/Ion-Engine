use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use gpui::Context;
use ion_model::{ModelCapability, ModelKind};

use super::{BgUpdate, IonStudioApp, mesh_done};
use crate::client::{ImageJobParams, JobProgressUpdate, MeshJobParams, VideoJobParams};
use crate::media::{VideoFrames, extract_wav_waveform};
use crate::workflow::decode_render_image;

impl IonStudioApp {
    pub(super) fn submit_prompt(&mut self, cx: &mut Context<Self>) {
        if !self.can_submit(cx) {
            return;
        }
        let prompt = if self.using_mesh_views() {
            String::new()
        } else {
            self.prompt_input.read(cx).text().trim().to_owned()
        };
        let neg_raw = self.negative_input.read(cx).text().trim().to_owned();
        let seed_raw = self.seed_input.read(cx).text().trim().to_owned();
        self.draft_mut().prompt = self.prompt_input.read(cx).text().to_owned();
        self.draft_mut().negative_prompt = self.negative_input.read(cx).text().to_owned();
        self.draft_mut().seed_text = seed_raw;

        let selected_model = self.selected_model().cloned();
        if let Some(err) = self
            .draft()
            .attachment_validation_error(selected_model.as_ref())
        {
            self.error_banner = Some(err);
            cx.notify();
            return;
        }

        self.show_model_menu = false;
        self.running = true;
        self.run_started_at = Some(Instant::now());
        self.live_preview = None;
        self.active_job_id = None;
        self.error_banner = None;
        self.saved_note = None;
        self.saved_note_at = None;
        self.audio_player.stop();
        self.audio_playhead = None;
        self.video_playing = false;

        let model_id = self.selected_model_id.clone();
        let kind = self.selected_kind;
        let needs_load = self.status.model_id != model_id;
        let d = self.draft().clone();
        let has_audio_cap = selected_model
            .as_ref()
            .is_some_and(|m| m.has_capability(ModelCapability::Audio));
        let has_flf_cap = selected_model
            .as_ref()
            .is_some_and(|m| m.has_capability(ModelCapability::FirstLastFrame));

        self.run_kind = kind;
        self.run_has_inputs = !d.attached.is_empty();
        self.run_has_audio = kind == ModelKind::Video && d.audio && has_audio_cap;
        self.run_dims_label = match kind {
            ModelKind::Image => format!(
                "{}x{}  {}s  CFG {:.1}",
                d.width, d.height, d.steps, d.guidance
            ),
            ModelKind::Video => format!(
                "{}x{}  {}f @ {}fps  {}s  CFG {:.1}",
                d.width, d.height, d.frames, d.fps, d.steps, d.guidance
            ),
            ModelKind::Mesh => d.compact_summary(ModelKind::Mesh, false),
            ModelKind::Text => model_id.clone(),
        };

        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        let input_node_ids: Vec<String> = d
            .attached
            .iter()
            .filter_map(|a| a.source_node_id.clone())
            .collect();
        let initial_stage = if needs_load {
            "switching"
        } else if kind == ModelKind::Text {
            "generating"
        } else {
            "loading_encoder"
        };
        self.progress = Some(JobProgressUpdate {
            stage: initial_stage.to_owned(),
            step: 0,
            total_steps: match kind {
                ModelKind::Text => 1,
                ModelKind::Mesh => 0,
                _ => d.steps,
            },
            vram_mib: self.status.vram_used_bytes / (1024 * 1024),
            vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
            elapsed_ms: 0,
            message: String::new(),
            preview_png: None,
        });
        match kind {
            ModelKind::Text => {
                let history = self.chat.start(d.prompt.clone(), model_id.clone());
                let cancel = Arc::new(AtomicBool::new(false));
                self.chat_cancel = Arc::clone(&cancel);

                let max_tokens = d.max_tokens;
                let temperature = d.temperature;
                let reasoning_effort = d.reasoning_effort;
                let runtime_cfg = self.text_runtime_config();
                let need_select = !self.is_selected_loaded() || self.text_engine_dirty();
                let resident_has_implicit_reasoning = self.status.architecture == "Qwen4Moe";
                std::thread::spawn(move || {
                    let inbox_delta = Arc::clone(&inbox);
                    let implicit_reasoning = if need_select {
                        match client.select_model(&model_id, runtime_cfg) {
                            Ok(status) => status.architecture == "Qwen4Moe",
                            Err(e) => {
                                inbox
                                    .lock()
                                    .unwrap()
                                    .push(BgUpdate::JobError(format!("Model load failed: {e}")));
                                return;
                            }
                        }
                    } else {
                        resident_has_implicit_reasoning
                    };
                    if implicit_reasoning && reasoning_effort != "off" {
                        inbox.lock().unwrap().push(BgUpdate::ChatReasoningExpected);
                    }
                    let t0 = Instant::now();
                    let res = client.stream_chat(
                        &model_id,
                        &history,
                        max_tokens,
                        temperature,
                        Some(reasoning_effort),
                        &cancel,
                        move |piece| {
                            inbox_delta
                                .lock()
                                .unwrap()
                                .push(BgUpdate::ChatDelta(piece.to_owned()));
                        },
                    );
                    let msg = match res {
                        Ok(done) => BgUpdate::ChatDone {
                            model_id,
                            prompt,
                            reply: done.reply,
                            elapsed_ms: t0.elapsed().as_millis() as u64,
                            tokens: done.completion_tokens,
                        },
                        Err(e) => BgUpdate::JobError(e.to_string()),
                    };
                    inbox.lock().unwrap().push(msg);
                });
            }
            ModelKind::Image => {
                let negative_prompt = (!neg_raw.is_empty()).then_some(neg_raw);
                std::thread::spawn(move || {
                    let lora = Some(d.lora_param());
                    let params = ImageJobParams {
                        model_id,
                        prompt: prompt.clone(),
                        negative_prompt: negative_prompt.clone(),
                        input_pngs: d
                            .attached
                            .iter()
                            .map(|a| a.png_bytes.as_ref().clone())
                            .collect(),
                        width: d.width,
                        height: d.height,
                        steps: d.steps,
                        guidance: d.guidance,
                        seed: d.parsed_seed(),
                        lora,
                    };
                    let inbox_id = Arc::clone(&inbox);
                    let inbox_cb = Arc::clone(&inbox);
                    let res = client.run_image_job(
                        &params,
                        move |jid| inbox_id.lock().unwrap().push(BgUpdate::JobStarted(jid)),
                        move |p| {
                            let preview_image =
                                p.preview_png.as_deref().and_then(decode_render_image);
                            inbox_cb.lock().unwrap().push(BgUpdate::MediaProgress {
                                update: p,
                                preview_image,
                            });
                        },
                    );
                    let msg = match res {
                        Ok(job) => {
                            let preview_image =
                                job.preview_png.as_deref().and_then(decode_render_image);
                            BgUpdate::MediaDone {
                                prompt,
                                negative_prompt,
                                kind: ModelKind::Image,
                                input_node_ids,
                                job,
                                preview_image,
                                video_frames: VideoFrames::default(),
                                mesh: None,
                                waveform_bars: Vec::new(),
                                audio_duration_secs: 0.0,
                            }
                        }
                        Err(e) => BgUpdate::JobError(e.to_string()),
                    };
                    inbox.lock().unwrap().push(msg);
                });
            }
            ModelKind::Video => {
                let negative_prompt = (!neg_raw.is_empty()).then_some(neg_raw);
                std::thread::spawn(move || {
                    let first_frame = d.attached.first().map(|a| a.png_bytes.as_ref().clone());
                    let (last_frame, ref_skip) = if has_flf_cap {
                        (d.attached.get(1).map(|a| a.png_bytes.as_ref().clone()), 2)
                    } else {
                        (None, 1)
                    };
                    let reference_frames: Vec<Vec<u8>> = d
                        .attached
                        .iter()
                        .skip(ref_skip)
                        .map(|a| a.png_bytes.as_ref().clone())
                        .collect();
                    let lora = Some(d.lora_param());
                    let params = VideoJobParams {
                        model_id,
                        prompt: prompt.clone(),
                        negative_prompt: negative_prompt.clone(),
                        first_frame,
                        last_frame,
                        reference_frames,
                        width: d.width,
                        height: d.height,
                        frames: d.frames,
                        fps: d.fps,
                        steps: d.steps,
                        guidance: d.guidance,
                        audio: d.audio && has_audio_cap,
                        seed: d.parsed_seed(),
                        lora,
                    };
                    let inbox_id = Arc::clone(&inbox);
                    let inbox_cb = Arc::clone(&inbox);
                    let res = client.run_video_job(
                        &params,
                        move |jid| inbox_id.lock().unwrap().push(BgUpdate::JobStarted(jid)),
                        move |p| {
                            let preview_image =
                                p.preview_png.as_deref().and_then(decode_render_image);
                            inbox_cb.lock().unwrap().push(BgUpdate::MediaProgress {
                                update: p,
                                preview_image,
                            });
                        },
                    );
                    let msg = match res {
                        Ok(mut job) => {
                            let preview_image =
                                job.preview_png.as_deref().and_then(decode_render_image);
                            let video_frames = job
                                .avi_bytes
                                .take()
                                .map(VideoFrames::from_avi)
                                .unwrap_or_default();
                            let (waveform_bars, audio_duration_secs) = job
                                .wav_bytes
                                .as_deref()
                                .map(|w| extract_wav_waveform(w, 64))
                                .unwrap_or_else(|| (Vec::new(), 0.0));
                            BgUpdate::MediaDone {
                                prompt,
                                negative_prompt,
                                kind: ModelKind::Video,
                                input_node_ids,
                                job,
                                preview_image,
                                video_frames,
                                mesh: None,
                                waveform_bars,
                                audio_duration_secs,
                            }
                        }
                        Err(e) => BgUpdate::JobError(e.to_string()),
                    };
                    inbox.lock().unwrap().push(msg);
                });
            }
            ModelKind::Mesh => {
                let params = MeshJobParams {
                    model_id,
                    prompt: prompt.clone(),
                    input_pngs: d
                        .attached
                        .iter()
                        .map(|a| a.png_bytes.as_ref().clone())
                        .collect(),
                    seed: d.parsed_seed(),
                    texture_size: d.texture_size,
                    target_faces: d.target_faces,
                    sampler: d.mesh_sampler,
                };
                std::thread::spawn(move || {
                    let inbox_id = Arc::clone(&inbox);
                    let inbox_cb = Arc::clone(&inbox);
                    let res = client.run_mesh_job(
                        &params,
                        move |jid| inbox_id.lock().unwrap().push(BgUpdate::JobStarted(jid)),
                        move |p| {
                            let preview_image =
                                p.preview_png.as_deref().and_then(decode_render_image);
                            inbox_cb.lock().unwrap().push(BgUpdate::MediaProgress {
                                update: p,
                                preview_image,
                            });
                        },
                    );
                    let msg = match res.and_then(mesh_done) {
                        Ok((job, model)) => BgUpdate::MediaDone {
                            prompt,
                            negative_prompt: None,
                            kind: ModelKind::Mesh,
                            input_node_ids,
                            job,
                            preview_image: Some(model.thumbnail()),
                            video_frames: VideoFrames::default(),
                            mesh: Some(Arc::new(model)),
                            waveform_bars: Vec::new(),
                            audio_duration_secs: 0.0,
                        },
                        Err(e) => BgUpdate::JobError(e.to_string()),
                    };
                    inbox.lock().unwrap().push(msg);
                });
            }
        }
        cx.notify();
    }
}
