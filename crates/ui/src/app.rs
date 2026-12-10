//! Zed GPUI root studio view (`IonStudioApp`) matching `docs/design.md`.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    App, AppContext as _, ClipboardItem, Context, Entity, FocusHandle, Focusable,
    InteractiveElement, IntoElement, KeyBinding, KeyDownEvent, MouseButton, MouseDownEvent,
    ObjectFit, ParentElement, Render, RenderImage, SharedString, StatefulInteractiveElement,
    Styled, StyledImage, Subscription, Window, actions, div, img, px, relative,
};
use ion_engine::{WorkflowArtifact, WorkflowStage};
use ion_model::{ModelCapability, ModelKind};

use crate::client::{
    CompletedMediaJob, ImageJobParams, JobProgressUpdate, ServedModel, ServedStatus, StudioClient,
    VideoJobParams,
};
use crate::draft::{
    CHAT_MAX_TOKEN_PRESETS, CHAT_TEMP_PRESETS, DEFAULT_NEGATIVE_PROMPT, IMAGE_QUALITY_PRESETS,
    IMAGE_RESOLUTIONS, ModeDraft, VIDEO_FRAME_PRESETS, VIDEO_QUALITY_PRESETS, VIDEO_RESOLUTIONS,
};
use crate::media::{AudioPlayer, DecodedVideoFrame, decode_avi_frames, extract_wav_waveform};
use crate::text_input::{TextInput, TextInputConfig, TextInputEvent};
use crate::theme;
use crate::viz;
use crate::workflow::{AttachedImage, SessionItem, WorkflowSession, decode_render_image};

const MAX_VRAM_SAMPLES: usize = 32;
const TOAST_DURATION_SECS: f64 = 4.0;

actions!(ion_studio, [FocusNext, FocusPrev]);

/// Registers window-level Tab focus navigation bindings.
pub fn register_keybindings(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("tab", FocusNext, None),
        KeyBinding::new("shift-tab", FocusPrev, None),
    ]);
}

#[derive(Clone)]
struct ChatEntry {
    role: &'static str,
    content: String,
    model_id: String,
    elapsed_ms: u64,
    tokens: u32,
}

enum BgUpdate {
    Refreshed {
        generation: u64,
        models: Vec<ServedModel>,
        status: ServedStatus,
    },
    RefreshFailed {
        generation: u64,
        msg: String,
    },
    ResidencyChanged {
        generation: u64,
        status: ServedStatus,
        note: String,
    },
    JobStarted(String),
    ChatDelta(String),
    ChatDone {
        model_id: String,
        prompt: String,
        reply: String,
        elapsed_ms: u64,
        tokens: u32,
    },
    MediaProgress {
        update: JobProgressUpdate,
        preview_image: Option<Arc<RenderImage>>,
    },
    MediaDone {
        prompt: String,
        negative_prompt: Option<String>,
        kind: ModelKind,
        input_node_ids: Vec<String>,
        job: CompletedMediaJob,
        preview_image: Option<Arc<RenderImage>>,
        video_frames: Vec<DecodedVideoFrame>,
        waveform_bars: Vec<f32>,
        audio_duration_secs: f32,
    },
    JobError(String),
    NoticeError(String),
    SavedNote(String),
}

pub struct IonStudioApp {
    client: StudioClient,
    focus_handle: FocusHandle,
    _subscriptions: Vec<Subscription>,
    // Focusable native text inputs shared across modes (synced into `drafts[selected_kind]`).
    prompt_input: Entity<TextInput>,
    negative_input: Entity<TextInput>,
    seed_input: Entity<TextInput>,
    // Server catalog vs resident GPU state (decoupled so UI switching never stalls VRAM).
    connected: bool,
    autostarted_at: Option<Instant>,
    models: Vec<ServedModel>,
    status: ServedStatus,
    selected_kind: ModelKind,
    selected_model_id: String,
    last_model_by_kind: HashMap<ModelKind, String>,
    drafts: HashMap<ModelKind, ModeDraft>,
    sync_generation: u64,
    switching: bool,
    show_model_menu: bool,
    refresh_ticks: u32,
    refresh_in_flight: bool,
    vram_history_mib: VecDeque<u64>,
    // Session history and multi-turn chat thread.
    session: WorkflowSession,
    chat_messages: Vec<ChatEntry>,
    streaming_chat_reply: Option<String>,
    streaming_chat_model: String,
    chat_cancel: Arc<AtomicBool>,
    // Active run telemetry.
    running: bool,
    run_kind: ModelKind,
    run_has_inputs: bool,
    run_has_audio: bool,
    run_started_at: Option<Instant>,
    run_dims_label: String,
    active_job_id: Option<String>,
    progress: Option<JobProgressUpdate>,
    live_preview: Option<Arc<RenderImage>>,
    error_banner: Option<String>,
    saved_note: Option<String>,
    saved_note_at: Option<Instant>,
    show_advanced: bool,
    // Video & audio playback state for the currently selected clip.
    video_frame_idx: usize,
    video_playing: bool,
    last_frame_advance: Instant,
    audio_player: AudioPlayer,
    audio_playhead: Option<f32>,
    // Background worker inbox polled on a lightweight UI timer.
    inbox: Arc<Mutex<Vec<BgUpdate>>>,
}

impl IonStudioApp {
    pub fn new(
        client: StudioClient,
        autostarted: bool,
        startup_error: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        let prompt_input = cx.new(|cx| {
            TextInput::new(
                TextInputConfig {
                    placeholder: prompt_placeholder(ModelKind::Image).into(),
                    multiline: true,
                    numeric_only: false,
                    monospace: false,
                    font_size_px: 13.5,
                    line_height_px: 20.0,
                    min_lines: 1,
                    max_lines: 5,
                    tab_index: 1,
                },
                cx,
            )
        });
        let negative_input = cx.new(|cx| {
            TextInput::new(
                TextInputConfig {
                    placeholder: "Negative prompt (things to avoid, e.g. deformed hands, blurry)"
                        .into(),
                    multiline: true,
                    numeric_only: false,
                    monospace: false,
                    font_size_px: 12.5,
                    line_height_px: 18.0,
                    min_lines: 1,
                    max_lines: 3,
                    tab_index: 2,
                },
                cx,
            )
        });
        let seed_input = cx.new(|cx| {
            TextInput::new(
                TextInputConfig {
                    placeholder: "random".into(),
                    multiline: false,
                    numeric_only: true,
                    monospace: true,
                    font_size_px: 12.0,
                    line_height_px: 18.0,
                    min_lines: 1,
                    max_lines: 1,
                    tab_index: 3,
                },
                cx,
            )
        });

        let sub_prompt = cx.subscribe_in(
            &prompt_input,
            window,
            |this, input, ev: &TextInputEvent, window, cx| match ev {
                TextInputEvent::Change => {
                    let val = input.read(cx).text().to_owned();
                    this.draft_mut().prompt = val;
                    cx.notify();
                }
                TextInputEvent::Submit => this.submit_prompt(cx),
                TextInputEvent::Blur => {
                    window.focus(&this.focus_handle);
                    this.show_model_menu = false;
                    cx.notify();
                }
            },
        );
        let sub_neg = cx.subscribe_in(
            &negative_input,
            window,
            |this, input, ev: &TextInputEvent, window, cx| match ev {
                TextInputEvent::Change => {
                    let val = input.read(cx).text().to_owned();
                    this.draft_mut().negative_prompt = val;
                    cx.notify();
                }
                TextInputEvent::Submit => this.submit_prompt(cx),
                TextInputEvent::Blur => {
                    window.focus(&this.focus_handle);
                    cx.notify();
                }
            },
        );
        let sub_seed = cx.subscribe_in(
            &seed_input,
            window,
            |this, input, ev: &TextInputEvent, window, cx| match ev {
                TextInputEvent::Change => {
                    let val = input.read(cx).text().to_owned();
                    this.draft_mut().seed_text = val;
                    cx.notify();
                }
                TextInputEvent::Submit => this.submit_prompt(cx),
                TextInputEvent::Blur => {
                    window.focus(&this.focus_handle);
                    cx.notify();
                }
            },
        );

        prompt_input.update(cx, |ti, cx| ti.focus(window, cx));

        let mut drafts = HashMap::new();
        drafts.insert(ModelKind::Image, ModeDraft::for_kind(ModelKind::Image));
        drafts.insert(ModelKind::Video, ModeDraft::for_kind(ModelKind::Video));
        drafts.insert(ModelKind::Text, ModeDraft::for_kind(ModelKind::Text));

        let mut app = Self {
            client,
            focus_handle,
            _subscriptions: vec![sub_prompt, sub_neg, sub_seed],
            prompt_input,
            negative_input,
            seed_input,
            connected: false,
            autostarted_at: autostarted.then(Instant::now),
            models: Vec::new(),
            status: ServedStatus::default(),
            selected_kind: ModelKind::Image,
            selected_model_id: String::new(),
            last_model_by_kind: HashMap::new(),
            drafts,
            sync_generation: 0,
            switching: false,
            show_model_menu: false,
            refresh_ticks: 0,
            refresh_in_flight: false,
            vram_history_mib: VecDeque::with_capacity(MAX_VRAM_SAMPLES),
            session: WorkflowSession::default(),
            chat_messages: Vec::new(),
            streaming_chat_reply: None,
            streaming_chat_model: String::new(),
            chat_cancel: Arc::new(AtomicBool::new(false)),
            running: false,
            run_kind: ModelKind::Image,
            run_has_inputs: false,
            run_has_audio: false,
            run_started_at: None,
            run_dims_label: String::new(),
            active_job_id: None,
            progress: None,
            live_preview: None,
            error_banner: startup_error,
            saved_note: autostarted.then(|| "Starting local Ion server...".to_owned()),
            saved_note_at: autostarted.then(Instant::now),
            show_advanced: false,
            video_frame_idx: 0,
            video_playing: false,
            last_frame_advance: Instant::now(),
            audio_player: AudioPlayer::default(),
            audio_playhead: None,
            inbox: Arc::new(Mutex::new(Vec::new())),
        };
        app.spawn_refresh();
        app.start_poll_loop(cx);
        app
    }

    fn start_poll_loop(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let mut ui_tick = 0u32;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(33))
                    .await;
                ui_tick = ui_tick.wrapping_add(1);
                let ok = this.update(cx, |app, cx| {
                    let mut changed = app.drain_inbox(cx);
                    if app.tick_media_playback() {
                        changed = true;
                    }
                    if ui_tick % 4 == 0 {
                        app.tick_input_blinks(cx);
                    }
                    if let Some(at) = app.saved_note_at
                        && at.elapsed().as_secs_f64() >= TOAST_DURATION_SECS
                    {
                        app.saved_note = None;
                        app.saved_note_at = None;
                        changed = true;
                    }
                    if app.running && ui_tick % 3 == 0 {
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

    fn tick_input_blinks(&self, cx: &mut Context<Self>) {
        self.prompt_input.update(cx, |ti, cx| {
            ti.tick_blink(cx);
        });
        if self.show_advanced {
            self.negative_input.update(cx, |ti, cx| {
                ti.tick_blink(cx);
            });
            self.seed_input.update(cx, |ti, cx| {
                ti.tick_blink(cx);
            });
        }
    }

    fn any_input_focused(&self, window: &Window, cx: &App) -> bool {
        self.prompt_input.read(cx).is_focused(window)
            || self.negative_input.read(cx).is_focused(window)
            || self.seed_input.read(cx).is_focused(window)
    }

    fn draft(&self) -> &ModeDraft {
        self.drafts
            .get(&self.selected_kind)
            .expect("draft exists for every ModelKind")
    }

    fn draft_mut(&mut self) -> &mut ModeDraft {
        self.drafts
            .entry(self.selected_kind)
            .or_insert_with(|| ModeDraft::for_kind(self.selected_kind))
    }

    fn selected_model(&self) -> Option<&ServedModel> {
        self.models.iter().find(|m| m.id == self.selected_model_id)
    }

    fn is_selected_loaded(&self) -> bool {
        !self.selected_model_id.is_empty() && self.status.model_id == self.selected_model_id
    }

    fn selected_has_capability(&self, cap: ModelCapability) -> bool {
        if let Some(m) = self.selected_model() {
            return m.has_capability(cap);
        }
        if self.is_selected_loaded() {
            return self.status.capabilities.contains(&cap);
        }
        false
    }

    fn selected_supports_inputs(&self) -> bool {
        self.selected_model()
            .is_some_and(ServedModel::supports_input_images)
    }

    fn selected_has_loras(&self) -> bool {
        self.selected_model().is_some_and(|m| !m.loras.is_empty())
    }

    fn first_model_of_kind(&self, kind: ModelKind) -> Option<String> {
        self.models
            .iter()
            .find(|m| m.kind.unwrap_or(ModelKind::Text) == kind)
            .map(|m| m.id.clone())
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.saved_note = Some(msg.into());
        self.saved_note_at = Some(Instant::now());
    }

    /// Loads current `draft()` text strings into the three `TextInput` entities.
    fn sync_inputs_from_draft(&self, cx: &mut Context<Self>) {
        let d = self.draft().clone();
        let placeholder = prompt_placeholder(self.selected_kind);
        self.prompt_input.update(cx, |ti, cx| {
            ti.set_placeholder(placeholder, cx);
            if ti.text() != d.prompt {
                ti.set_text(d.prompt, cx);
            }
        });
        self.negative_input.update(cx, |ti, cx| {
            if ti.text() != d.negative_prompt {
                ti.set_text(d.negative_prompt, cx);
            }
        });
        self.seed_input.update(cx, |ti, cx| {
            if ti.text() != d.seed_text {
                ti.set_text(d.seed_text, cx);
            }
        });
    }

    /// Instant, zero-RPC UI mode switch. Preserves drafts for every mode and
    /// never triggers a GPU load/unload until the user clicks Generate or Send.
    fn switch_mode_ui(&mut self, kind: ModelKind, cx: &mut Context<Self>) {
        if self.selected_kind == kind {
            return;
        }
        let target_id = self
            .last_model_by_kind
            .get(&kind)
            .filter(|id| self.models.iter().any(|m| &m.id == *id))
            .cloned()
            .or_else(|| self.first_model_of_kind(kind));
        let Some(model_id) = target_id else {
            return;
        };
        self.select_model_ui(model_id, cx);
    }

    /// Instant, zero-RPC UI model selection. Updates capabilities & defaults
    /// from `/v1/models` without touching GPU residency.
    fn select_model_ui(&mut self, model_id: String, cx: &mut Context<Self>) {
        self.show_model_menu = false;
        let Some(model) = self.models.iter().find(|m| m.id == model_id).cloned() else {
            return;
        };
        let next_kind = model.kind.unwrap_or(ModelKind::Text);
        let kind_changed = next_kind != self.selected_kind;
        self.selected_kind = next_kind;
        self.selected_model_id = model_id.clone();
        self.last_model_by_kind.insert(next_kind, model_id);
        self.draft_mut().sync_from_model(&model);
        if kind_changed {
            self.sync_inputs_from_draft(cx);
        }
        self.error_banner = None;
        cx.notify();
    }

    fn record_vram_sample(&mut self, bytes: u64) {
        let mib = bytes / (1024 * 1024);
        if mib == 0 && !self.connected {
            return;
        }
        if self.vram_history_mib.len() >= MAX_VRAM_SAMPLES {
            self.vram_history_mib.pop_front();
        }
        self.vram_history_mib.push_back(mib);
    }

    fn tick_media_playback(&mut self) -> bool {
        let mut changed = false;
        let selected_id = self.session.selected().map(|s| s.id.clone());
        if let Some(id) = selected_id.as_deref() {
            let next_playhead = self.audio_player.poll_progress(id);
            if next_playhead != self.audio_playhead {
                self.audio_playhead = next_playhead;
                changed = true;
            }
        } else if self.audio_playhead.is_some() {
            self.audio_player.stop();
            self.audio_playhead = None;
            changed = true;
        }

        if self.running || !self.video_playing {
            return changed;
        }
        let Some(item) = self.session.selected() else {
            self.video_playing = false;
            return changed;
        };
        let frame_count = item.video_frames.len();
        if frame_count <= 1 {
            self.video_playing = false;
            return changed;
        }
        let fps = match item.artifact {
            WorkflowArtifact::Video { fps, .. } => fps.max(1),
            _ => 24,
        };
        let frame_period = Duration::from_secs_f64(1.0 / f64::from(fps));
        if self.last_frame_advance.elapsed() >= frame_period {
            self.last_frame_advance = Instant::now();
            self.video_frame_idx = (self.video_frame_idx + 1) % frame_count;
            changed = true;
        }
        changed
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
        true
    }

    fn apply_update(&mut self, ev: BgUpdate, cx: &mut Context<Self>) {
        match ev {
            BgUpdate::Refreshed {
                generation,
                mut models,
                status,
            } => {
                self.refresh_in_flight = false;
                if generation != self.sync_generation {
                    return;
                }
                self.connected = true;
                self.autostarted_at = None;
                for m in &mut models {
                    m.active = !status.model_id.is_empty() && m.id == status.model_id;
                }
                self.models = models;
                let vram_used = status.vram_used_bytes;
                self.status = status;
                self.record_vram_sample(vram_used);

                // Initialize UI selection ONCE on first connect (or if the selected ID vanished).
                // Never override the user's current UI selection on background status refreshes!
                let selection_missing = self.selected_model_id.is_empty()
                    || !self.models.iter().any(|m| m.id == self.selected_model_id);
                if selection_missing {
                    let initial_id = if !self.status.model_id.is_empty()
                        && self.models.iter().any(|m| m.id == self.status.model_id)
                    {
                        Some(self.status.model_id.clone())
                    } else {
                        self.first_model_of_kind(ModelKind::Image)
                            .or_else(|| self.models.first().map(|m| m.id.clone()))
                    };
                    if let Some(id) = initial_id {
                        self.select_model_ui(id, cx);
                    }
                }
                self.error_banner = None;
            }
            BgUpdate::RefreshFailed { generation, msg } => {
                self.refresh_in_flight = false;
                if generation != self.sync_generation {
                    return;
                }
                self.connected = false;
                let still_booting = self
                    .autostarted_at
                    .is_some_and(|t| t.elapsed() < Duration::from_secs(6));
                if !still_booting {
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
                for m in &mut self.models {
                    m.active = !status.model_id.is_empty() && m.id == status.model_id;
                }
                let vram_used = status.vram_used_bytes;
                self.status = status;
                self.record_vram_sample(vram_used);
            }
            BgUpdate::JobStarted(job_id) => {
                self.active_job_id = Some(job_id);
            }
            BgUpdate::ChatDelta(piece) => {
                if let Some(buf) = self.streaming_chat_reply.as_mut() {
                    buf.push_str(&piece);
                } else {
                    self.streaming_chat_reply = Some(piece);
                }
                if let Some(p) = self.progress.as_mut() {
                    p.stage = "generating".to_owned();
                    p.message = "Streaming response".to_owned();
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
                self.streaming_chat_reply = None;
                self.error_banner = None;
                self.chat_messages.push(ChatEntry {
                    role: "assistant",
                    content: reply.clone(),
                    model_id: model_id.clone(),
                    elapsed_ms,
                    tokens,
                });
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
                        video_frames: Vec::new(),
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
                    let bytes = update.vram_mib * 1024 * 1024;
                    self.status.vram_used_bytes = bytes;
                    self.record_vram_sample(bytes);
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
                        preview_png: job.preview_png,
                        preview_image,
                        video_frames,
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
                if is_video_clip && let Some(wav) = wav_bytes {
                    self.audio_player
                        .play(item_id, wav, audio_duration_secs);
                }
                self.spawn_refresh();
            }
            BgUpdate::JobError(msg) => {
                // Keep any partial streamed chat text so user doesn't lose output on Stop.
                if let Some(partial) = self.streaming_chat_reply.take()
                    && !partial.trim().is_empty()
                {
                    let elapsed_ms = self
                        .run_started_at
                        .map_or(0, |t| t.elapsed().as_millis() as u64);
                    self.chat_messages.push(ChatEntry {
                        role: "assistant",
                        content: format!("{partial}\n[stopped]"),
                        model_id: self.streaming_chat_model.clone(),
                        elapsed_ms,
                        tokens: 0,
                    });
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
            BgUpdate::NoticeError(msg) => {
                self.error_banner = Some(msg);
            }
            BgUpdate::SavedNote(note) => {
                self.set_toast(note);
            }
        }
    }

    fn select_session_item(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= self.session.items.len() {
            return;
        }
        self.session.selected_index = Some(index);
        self.video_frame_idx = 0;
        self.last_frame_advance = Instant::now();
        self.audio_player.stop();
        self.audio_playhead = None;
        let item = &self.session.items[index];
        self.video_playing = item.video_frames.len() > 1;
        // If user clicks a Text item while on Image/Video (or vice versa), show it naturally.
        match item.artifact {
            WorkflowArtifact::Text { .. } if self.selected_kind != ModelKind::Text => {
                self.switch_mode_ui(ModelKind::Text, cx);
            }
            WorkflowArtifact::Image { .. } | WorkflowArtifact::Video { .. }
                if self.selected_kind == ModelKind::Text =>
            {
                let target = if matches!(item.artifact, WorkflowArtifact::Video { .. }) {
                    ModelKind::Video
                } else {
                    ModelKind::Image
                };
                self.switch_mode_ui(target, cx);
            }
            _ => {}
        }
        cx.notify();
    }

    fn toggle_video_play(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected().cloned() else {
            return;
        };
        if item.video_frames.len() <= 1 {
            return;
        }
        self.video_playing = !self.video_playing;
        self.last_frame_advance = Instant::now();
        if self.video_playing {
            if self.video_frame_idx == 0
                && let Some(wav) = &item.wav_bytes
            {
                self.audio_player
                    .play(item.id.clone(), Arc::clone(wav), item.audio_duration_secs);
            }
        } else {
            self.audio_player.stop();
            self.audio_playhead = None;
        }
        cx.notify();
    }

    fn step_video_frame(&mut self, delta: isize, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected() else {
            return;
        };
        let len = item.video_frames.len();
        if len <= 1 {
            return;
        }
        self.video_playing = false;
        self.audio_player.stop();
        self.audio_playhead = None;
        let next = (self.video_frame_idx as isize + delta).rem_euclid(len as isize) as usize;
        self.video_frame_idx = next;
        cx.notify();
    }

    fn scrub_video_frame(&mut self, frame_idx: usize, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected() else {
            return;
        };
        if item.video_frames.is_empty() {
            return;
        }
        self.video_playing = false;
        self.audio_player.stop();
        self.audio_playhead = None;
        self.video_frame_idx = frame_idx.min(item.video_frames.len() - 1);
        cx.notify();
    }

    fn toggle_audio_playback(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected().cloned() else {
            return;
        };
        if self.audio_player.is_playing_item(&item.id) {
            self.audio_player.stop();
            self.audio_playhead = None;
        } else if let Some(wav) = item.wav_bytes {
            if !self
                .audio_player
                .play(item.id, wav, item.audio_duration_secs)
            {
                self.error_banner = Some("Audio playback is unavailable on this host".to_owned());
            }
        }
        cx.notify();
    }

    fn spawn_refresh(&mut self) {
        if self.refresh_in_flight || self.switching {
            return;
        }
        self.refresh_in_flight = true;
        let generation = self.sync_generation;
        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        std::thread::spawn(move || {
            let msg = match (client.list_models(), client.status()) {
                (Ok(models), Ok(status)) => BgUpdate::Refreshed {
                    generation,
                    models,
                    status,
                },
                (Err(e), _) | (_, Err(e)) => BgUpdate::RefreshFailed {
                    generation,
                    msg: e.to_string(),
                },
            };
            inbox.lock().unwrap().push(msg);
        });
    }

    /// Optional explicit preload when user clicks "Load now" in the dropdown/sidebar.
    fn load_selected_now(&mut self, cx: &mut Context<Self>) {
        self.show_model_menu = false;
        if self.running || self.switching || self.selected_model_id.is_empty() || self.is_selected_loaded() {
            cx.notify();
            return;
        }
        let model_id = self.selected_model_id.clone();
        self.sync_generation = self.sync_generation.wrapping_add(1);
        let generation = self.sync_generation;
        self.switching = true;
        self.running = true;
        self.run_kind = self.selected_kind;
        self.run_started_at = Some(Instant::now());
        self.run_dims_label = model_id.clone();
        self.live_preview = None;
        self.error_banner = None;
        self.progress = Some(JobProgressUpdate {
            stage: "switching".to_owned(),
            step: 0,
            total_steps: 1,
            vram_mib: self.status.vram_used_bytes / (1024 * 1024),
            vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
            elapsed_ms: 0,
            message: format!("Loading {model_id} on GPU..."),
            preview_png: None,
        });
        cx.notify();

        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        std::thread::spawn(move || {
            let msg = match client.select_model(&model_id) {
                Ok(status) => BgUpdate::ResidencyChanged {
                    generation,
                    status,
                    note: format!("Loaded {model_id} on GPU"),
                },
                Err(e) => BgUpdate::JobError(format!("Model load failed: {e}")),
            };
            inbox.lock().unwrap().push(msg);
        });
    }

    /// Explicit VRAM unload button so user can free GPU memory without stopping `ion serve`.
    fn unload_gpu_model(&mut self, cx: &mut Context<Self>) {
        self.show_model_menu = false;
        if self.running || self.switching || self.status.model_id.is_empty() {
            cx.notify();
            return;
        }
        self.sync_generation = self.sync_generation.wrapping_add(1);
        let generation = self.sync_generation;
        self.switching = true;
        self.running = true;
        self.run_started_at = Some(Instant::now());
        self.run_dims_label = "Unloading GPU".to_owned();
        self.error_banner = None;
        self.progress = Some(JobProgressUpdate {
            stage: "switching".to_owned(),
            step: 0,
            total_steps: 1,
            vram_mib: self.status.vram_used_bytes / (1024 * 1024),
            vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
            elapsed_ms: 0,
            message: "Unloading model from GPU VRAM...".to_owned(),
            preview_png: None,
        });
        cx.notify();

        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        std::thread::spawn(move || {
            let msg = match client.unload_model() {
                Ok(status) => BgUpdate::ResidencyChanged {
                    generation,
                    status,
                    note: "Unloaded GPU VRAM".to_owned(),
                },
                Err(e) => BgUpdate::JobError(format!("Unload failed: {e}")),
            };
            inbox.lock().unwrap().push(msg);
        });
    }

    fn cancel_active_job(&mut self, cx: &mut Context<Self>) {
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

    fn attach_image_dialog(&mut self, cx: &mut Context<Self>) {
        let max_att = self.selected_model().map_or(0, ServedModel::max_attachments);
        if self.draft().attached.len() >= max_att {
            self.error_banner = Some(format!(
                "At most {max_att} attached images are supported for this model"
            ));
            cx.notify();
            return;
        }
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
            .pick_file()
        {
            match fs::read(&path) {
                Ok(bytes) => {
                    let dims = match ion_engine::media::codec::inspect_image_dimensions(&bytes) {
                        Ok(d) => d,
                        Err(e) => {
                            self.error_banner = Some(format!("Invalid image: {e}"));
                            cx.notify();
                            return;
                        }
                    };
                    let preview = decode_render_image(&bytes);
                    let label = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("image")
                        .to_owned();
                    self.draft_mut().attached.push(AttachedImage {
                        label,
                        png_bytes: bytes,
                        dims,
                        preview,
                        source_node_id: None,
                    });
                    self.error_banner = None;
                    cx.notify();
                }
                Err(e) => {
                    self.error_banner = Some(format!("Cannot read image: {e}"));
                    cx.notify();
                }
            }
        }
    }

    fn build_attachment_from_selected(&self) -> Option<AttachedImage> {
        let item = self.session.selected()?;
        let (raw_bytes, preview, label) = if !item.video_frames.is_empty() {
            let idx = self.video_frame_idx.min(item.video_frames.len() - 1);
            let frame = &item.video_frames[idx];
            (
                frame.encoded_bytes.clone(),
                Some(Arc::clone(&frame.image)),
                format!("{}_f{}.jpg", item.id, idx + 1),
            )
        } else {
            let png = item.preview_png.clone()?;
            (png, item.preview_image.clone(), format!("{}.png", item.id))
        };
        let dims = ion_engine::media::codec::inspect_image_dimensions(&raw_bytes).unwrap_or((0, 0));
        Some(AttachedImage {
            label,
            png_bytes: raw_bytes,
            dims,
            preview,
            source_node_id: Some(item.id.clone()),
        })
    }

    fn use_selected_as_input(&mut self, cx: &mut Context<Self>) {
        let max_att = self.selected_model().map_or(0, ServedModel::max_attachments);
        if self.draft().attached.len() >= max_att {
            self.error_banner = Some(format!(
                "At most {max_att} attached images are supported for this model"
            ));
            cx.notify();
            return;
        }
        let Some(att) = self.build_attachment_from_selected() else {
            return;
        };
        let label = att.label.clone();
        self.draft_mut().attached.push(att);
        self.error_banner = None;
        self.set_toast(format!("Attached {label}"));
        cx.notify();
    }

    /// One-click handoff: attaches the currently viewed Image as First Frame in the
    /// Video draft and lazily switches to Video mode with zero GPU stall!
    fn animate_selected_in_video(&mut self, cx: &mut Context<Self>) {
        let Some(video_model_id) = self
            .last_model_by_kind
            .get(&ModelKind::Video)
            .cloned()
            .or_else(|| self.first_model_of_kind(ModelKind::Video))
        else {
            return;
        };
        let Some(att) = self.build_attachment_from_selected() else {
            return;
        };
        let label = att.label.clone();
        let video_draft = self
            .drafts
            .entry(ModelKind::Video)
            .or_insert_with(|| ModeDraft::for_kind(ModelKind::Video));
        if video_draft.attached.is_empty() {
            video_draft.attached.push(att);
        } else {
            video_draft.attached[0] = att;
        }
        self.select_model_ui(video_model_id, cx);
        self.set_toast(format!("Set {label} as First Frame (Video)"));
        cx.notify();
    }

    fn reuse_selected_prompt(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected().cloned() else {
            return;
        };
        let neg = item.negative_prompt.unwrap_or_default();
        let seed_str = item.seed.map_or_else(String::new, |s| s.to_string());
        {
            let d = self.draft_mut();
            d.prompt = item.prompt.clone();
            d.negative_prompt = neg.clone();
            if !seed_str.is_empty() {
                d.seed_text = seed_str.clone();
            }
        }
        self.prompt_input
            .update(cx, |ti, cx| ti.set_text(item.prompt, cx));
        self.negative_input
            .update(cx, |ti, cx| ti.set_text(neg, cx));
        if !seed_str.is_empty() {
            self.seed_input
                .update(cx, |ti, cx| ti.set_text(seed_str, cx));
        }
        self.set_toast("Loaded prompt & seed into composer");
        cx.notify();
    }

    fn copy_selected_prompt(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected() else {
            return;
        };
        cx.write_to_clipboard(ClipboardItem::new_string(item.prompt.clone()));
        self.set_toast("Copied prompt");
        cx.notify();
    }

    fn reuse_selected_seed(&mut self, cx: &mut Context<Self>) {
        let Some(seed) = self.session.selected().and_then(|s| s.seed) else {
            return;
        };
        let seed_str = seed.to_string();
        self.draft_mut().seed_text = seed_str.clone();
        self.seed_input.update(cx, |ti, cx| ti.set_text(seed_str, cx));
        self.set_toast(format!("Seed set to {seed}"));
        cx.notify();
    }

    fn save_selected_output(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected().cloned() else {
            return;
        };
        let Some(url) = item.artifact_url else {
            return;
        };
        let is_video = matches!(item.artifact, WorkflowArtifact::Video { .. });
        let (ext, filter_name) = if is_video {
            ("avi", "MJPEG AVI Video")
        } else {
            ("png", "PNG Image")
        };
        let Some(dest) = rfd::FileDialog::new()
            .add_filter(filter_name, &[ext])
            .set_file_name(format!("{}.{ext}", item.id))
            .save_file()
        else {
            return;
        };
        let client = self.client.clone();
        let inbox = Arc::clone(&self.inbox);
        let audio_url = item.audio_url.clone();
        self.set_toast("Saving...");
        std::thread::spawn(move || {
            let msg = match client.download_artifact(&url) {
                Ok(bytes) => match fs::write(&dest, bytes) {
                    Ok(()) => {
                        let mut note = format!("Saved {}", dest.display());
                        if let Some(a_url) = audio_url
                            && let Ok(wav) = client.download_artifact(&a_url)
                        {
                            let wav_path = dest.with_extension("wav");
                            if fs::write(&wav_path, wav).is_ok() {
                                note = format!("{note} (+ .wav)");
                            }
                        }
                        BgUpdate::SavedNote(note)
                    }
                    Err(e) => BgUpdate::NoticeError(format!("Write failed: {e}")),
                },
                Err(e) => BgUpdate::NoticeError(format!("Download failed: {e}")),
            };
            inbox.lock().unwrap().push(msg);
        });
        cx.notify();
    }

    fn submit_prompt(&mut self, cx: &mut Context<Self>) {
        let prompt = self.prompt_input.read(cx).text().trim().to_owned();
        if self.running || prompt.is_empty() || !self.connected || self.selected_model_id.is_empty()
        {
            return;
        }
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
            ModelKind::Image => format!("{}x{}  {}s  CFG {:.1}", d.width, d.height, d.steps, d.guidance),
            ModelKind::Video => format!(
                "{}x{}  {}f @ {}fps  {}s  CFG {:.1}",
                d.width, d.height, d.frames, d.fps, d.steps, d.guidance
            ),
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
        let initial_msg = if needs_load {
            format!("Loading {model_id} on GPU...")
        } else if kind == ModelKind::Text {
            "Generating response...".to_owned()
        } else {
            "Queued on GPU".to_owned()
        };

        match kind {
            ModelKind::Text => {
                self.chat_messages.push(ChatEntry {
                    role: "user",
                    content: prompt.clone(),
                    model_id: model_id.clone(),
                    elapsed_ms: 0,
                    tokens: 0,
                });
                // Clear prompt box immediately on chat send so user can type the next turn.
                self.draft_mut().prompt.clear();
                self.prompt_input.update(cx, |ti, cx| ti.clear(cx));

                self.streaming_chat_reply = Some(String::new());
                self.streaming_chat_model = model_id.clone();
                let cancel = Arc::new(AtomicBool::new(false));
                self.chat_cancel = Arc::clone(&cancel);

                self.progress = Some(JobProgressUpdate {
                    stage: initial_stage.to_owned(),
                    step: 0,
                    total_steps: 1,
                    vram_mib: self.status.vram_used_bytes / (1024 * 1024),
                    vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
                    elapsed_ms: 0,
                    message: initial_msg,
                    preview_png: None,
                });

                let history: Vec<(String, String)> = self
                    .chat_messages
                    .iter()
                    .map(|m| (m.role.to_owned(), m.content.clone()))
                    .collect();
                let max_tokens = d.max_tokens;
                let temperature = d.temperature;
                std::thread::spawn(move || {
                    let t0 = Instant::now();
                    let inbox_delta = Arc::clone(&inbox);
                    let res = client.stream_chat(
                        &model_id,
                        &history,
                        max_tokens,
                        temperature,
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
                self.progress = Some(JobProgressUpdate {
                    stage: initial_stage.to_owned(),
                    step: 0,
                    total_steps: d.steps,
                    vram_mib: self.status.vram_used_bytes / (1024 * 1024),
                    vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
                    elapsed_ms: 0,
                    message: initial_msg,
                    preview_png: None,
                });
                let negative_prompt = (!neg_raw.is_empty()).then_some(neg_raw);
                let lora = if d.use_turbo_lora {
                    selected_model.as_ref().and_then(ServedModel::default_lora)
                } else {
                    Some("none".to_owned())
                };
                let params = ImageJobParams {
                    model_id,
                    prompt: prompt.clone(),
                    negative_prompt: negative_prompt.clone(),
                    input_pngs: d.attached.iter().map(|a| a.png_bytes.clone()).collect(),
                    width: d.width,
                    height: d.height,
                    steps: d.steps,
                    guidance: d.guidance,
                    seed: d.parsed_seed(),
                    lora,
                };
                std::thread::spawn(move || {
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
                                video_frames: Vec::new(),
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
                self.progress = Some(JobProgressUpdate {
                    stage: initial_stage.to_owned(),
                    step: 0,
                    total_steps: d.steps,
                    vram_mib: self.status.vram_used_bytes / (1024 * 1024),
                    vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
                    elapsed_ms: 0,
                    message: initial_msg,
                    preview_png: None,
                });
                let negative_prompt = (!neg_raw.is_empty()).then_some(neg_raw);
                let first_frame = d.attached.first().map(|a| a.png_bytes.clone());
                let (last_frame, ref_skip) = if has_flf_cap {
                    (d.attached.get(1).map(|a| a.png_bytes.clone()), 2)
                } else {
                    (None, 1)
                };
                let reference_frames: Vec<Vec<u8>> = d
                    .attached
                    .iter()
                    .skip(ref_skip)
                    .map(|a| a.png_bytes.clone())
                    .collect();
                let lora = if d.use_turbo_lora {
                    selected_model.as_ref().and_then(ServedModel::default_lora)
                } else {
                    Some("none".to_owned())
                };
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
                std::thread::spawn(move || {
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
                        Ok(job) => {
                            let preview_image =
                                job.preview_png.as_deref().and_then(decode_render_image);
                            let video_frames = job
                                .avi_bytes
                                .as_deref()
                                .map(decode_avi_frames)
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
                                waveform_bars,
                                audio_duration_secs,
                            }
                        }
                        Err(e) => BgUpdate::JobError(e.to_string()),
                    };
                    inbox.lock().unwrap().push(msg);
                });
            }
        }
        cx.notify();
    }

    fn on_key_down(&mut self, ev: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        // Never intercept typing, space, or arrow keys while any TextInput is focused.
        if self.any_input_focused(window, cx) {
            return;
        }
        match ev.keystroke.key.as_str() {
            "escape" => {
                if self.show_model_menu {
                    self.show_model_menu = false;
                } else {
                    self.error_banner = None;
                }
                cx.notify();
            }
            "space"
                if !self.running
                    && self
                        .session
                        .selected()
                        .is_some_and(|s| s.video_frames.len() > 1) =>
            {
                self.toggle_video_play(cx);
                cx.stop_propagation();
            }
            "left"
                if !self.running
                    && self
                        .session
                        .selected()
                        .is_some_and(|s| s.video_frames.len() > 1) =>
            {
                self.step_video_frame(-1, cx);
                cx.stop_propagation();
            }
            "right"
                if !self.running
                    && self
                        .session
                        .selected()
                        .is_some_and(|s| s.video_frames.len() > 1) =>
            {
                self.step_video_frame(1, cx);
                cx.stop_propagation();
            }
            _ => {}
        }
    }

    fn on_root_mouse_down(
        &mut self,
        _: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let mut changed = false;
        if self.show_model_menu {
            self.show_model_menu = false;
            changed = true;
        }
        if self.any_input_focused(window, cx) {
            window.focus(&self.focus_handle);
            changed = true;
        }
        if changed {
            cx.notify();
        }
    }

    // ---- Rendering ----

    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let status_dot = if !self.connected {
            theme::err()
        } else if self.running {
            theme::warn()
        } else {
            theme::ok()
        };

        let mut mode_tabs = div()
            .flex()
            .items_center()
            .p(px(2.0))
            .gap(px(2.0))
            .rounded_sm()
            .bg(theme::canvas())
            .border_1()
            .border_color(theme::border());

        for (kind, label) in [
            (ModelKind::Image, "Image"),
            (ModelKind::Video, "Video"),
            (ModelKind::Text, "Text"),
        ] {
            let available = self.first_model_of_kind(kind).is_some();
            let is_selected = self.connected && self.selected_kind == kind;
            let is_loaded_kind = self.connected
                && !self.status.model_id.is_empty()
                && self.status.model_kind == Some(kind);
            let mut tab = div()
                .id(SharedString::from(format!("mode-tab-{label}")))
                .flex()
                .items_center()
                .gap_1()
                .px_3()
                .py_1()
                .rounded_sm()
                .bg(if is_selected {
                    theme::accent()
                } else {
                    theme::canvas()
                })
                .text_color(if is_selected {
                    theme::accent_ink()
                } else if available {
                    theme::text_primary()
                } else {
                    theme::text_muted()
                })
                .text_xs()
                .cursor_pointer()
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(cx.listener(move |this, _, _, cx| {
                    if this.selected_kind == kind {
                        this.show_model_menu = !this.show_model_menu;
                        cx.notify();
                    } else {
                        this.switch_mode_ui(kind, cx);
                    }
                }));
            if is_loaded_kind {
                tab = tab.child(
                    div()
                        .size(px(6.0))
                        .rounded_full()
                        .bg(if is_selected {
                            theme::accent_ink()
                        } else {
                            theme::ok()
                        }),
                );
            }
            mode_tabs = mode_tabs.child(tab.child(label));
        }

        let selected_tag = kind_tag(Some(self.selected_kind));
        let selected_label = if self.selected_model_id.is_empty() {
            "No model".to_owned()
        } else {
            self.selected_model_id.clone()
        };
        let selected_loaded = self.is_selected_loaded();
        let vram_gib = self.status.vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let total_gib = self.status.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let vram_short = if self.status.vram_total_bytes > 0 {
            format!("{vram_gib:.1}/{total_gib:.0} GiB")
        } else {
            format!("{vram_gib:.1} GiB")
        };

        let mut picker = div()
            .id("model-picker-trigger")
            .flex()
            .items_center()
            .gap_2()
            .px_3()
            .py_1()
            .rounded_sm()
            .bg(theme::input_bg())
            .border_1()
            .border_color(if self.show_model_menu {
                theme::accent()
            } else {
                theme::border()
            })
            .text_xs()
            .cursor_pointer()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_model_menu = !this.show_model_menu;
                cx.notify();
            }))
            .child(div().size(px(7.0)).rounded_full().bg(if selected_loaded {
                theme::ok()
            } else {
                theme::accent()
            }))
            .child(
                div()
                    .font_family(theme::mono_font())
                    .text_color(theme::accent())
                    .child(format!("[{selected_tag}]")),
            )
            .child(
                div()
                    .font_family(theme::mono_font())
                    .text_color(theme::text_primary())
                    .child(selected_label),
            );

        if self.connected && !self.selected_model_id.is_empty() && !selected_loaded {
            picker = picker.child(
                div()
                    .px_1()
                    .rounded_sm()
                    .bg(theme::accent_dim())
                    .font_family(theme::mono_font())
                    .text_color(theme::accent())
                    .child("loads on run"),
            );
        }
        picker = picker.child(
            div()
                .text_color(theme::text_muted())
                .child(format!("({}) v", self.models.len())),
        );

        div()
            .flex()
            .items_center()
            .justify_between()
            .px_4()
            .py_2()
            .bg(theme::surface())
            .border_b_1()
            .border_color(theme::border())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(theme::accent())
                            .font_family(theme::mono_font())
                            .text_color(theme::accent_ink())
                            .text_xs()
                            .child("ION"),
                    )
                    .child(mode_tabs)
                    .child(picker),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(theme::canvas())
                            .border_1()
                            .border_color(theme::border())
                            .child(div().size(px(8.0)).rounded_full().bg(status_dot))
                            .child(
                                div()
                                    .font_family(theme::mono_font())
                                    .text_xs()
                                    .text_color(theme::text_primary())
                                    .child(vram_short),
                            ),
                    )
                    .child(
                        div()
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(theme::text_muted())
                            .child(
                                self.client
                                    .base_url()
                                    .trim_start_matches("http://")
                                    .to_owned(),
                            ),
                    )
                    .child(
                        div()
                            .id("refresh-btn")
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(theme::input_bg())
                            .border_1()
                            .border_color(theme::border())
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, _| this.spawn_refresh()))
                            .child("Refresh"),
                    ),
            )
    }

    fn render_model_dropdown(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut items = div()
            .id("model-dropdown-scroll")
            .flex_1()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_1();

        for kind in [ModelKind::Image, ModelKind::Video, ModelKind::Text] {
            let group: Vec<&ServedModel> = self
                .models
                .iter()
                .filter(|m| m.kind.unwrap_or(ModelKind::Text) == kind)
                .collect();
            if group.is_empty() {
                continue;
            }
            let heading = match kind {
                ModelKind::Image => "IMAGE MODELS",
                ModelKind::Video => "VIDEO MODELS",
                ModelKind::Text => "TEXT MODELS",
            };
            items = items.child(
                div()
                    .px_2()
                    .pt_1()
                    .font_family(theme::mono_font())
                    .text_xs()
                    .text_color(theme::text_muted())
                    .child(heading),
            );
            for m in group {
                let id = m.id.clone();
                let is_selected = m.id == self.selected_model_id;
                let is_loaded = !self.status.model_id.is_empty() && m.id == self.status.model_id;
                let tag = kind_tag(m.kind);
                let mut right_badges = div().flex().items_center().gap_1();
                if is_loaded {
                    right_badges = right_badges.child(
                        div()
                            .px_1()
                            .rounded_sm()
                            .bg(theme::ok_dim())
                            .font_family(theme::mono_font())
                            .text_color(theme::ok())
                            .child("VRAM"),
                    );
                }
                right_badges = right_badges.child(
                    div()
                        .font_family(theme::mono_font())
                        .text_color(if is_selected {
                            theme::accent()
                        } else {
                            theme::text_muted()
                        })
                        .child(tag),
                );

                items = items.child(
                    div()
                        .id(SharedString::from(format!("model-opt-{id}")))
                        .flex()
                        .items_center()
                        .justify_between()
                        .px_2()
                        .py_1()
                        .rounded_sm()
                        .bg(if is_selected {
                            theme::accent_dim()
                        } else {
                            theme::input_bg()
                        })
                        .border_1()
                        .border_color(if is_selected {
                            theme::accent()
                        } else {
                            theme::border()
                        })
                        .text_xs()
                        .cursor_pointer()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_model_ui(id.clone(), cx);
                        }))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(div().size(px(7.0)).rounded_full().bg(if is_loaded {
                                    theme::ok()
                                } else if is_selected {
                                    theme::accent()
                                } else {
                                    theme::text_muted()
                                }))
                                .child(
                                    div()
                                        .font_family(theme::mono_font())
                                        .text_color(theme::text_primary())
                                        .child(m.id.clone()),
                                ),
                        )
                        .child(right_badges),
                );
            }
        }

        let mut footer = div()
            .pt_2()
            .mt_1()
            .border_t_1()
            .border_color(theme::border())
            .flex()
            .items_center()
            .justify_between()
            .gap_2();
        if !self.selected_model_id.is_empty() && !self.is_selected_loaded() {
            footer = footer.child(
                div()
                    .id("dropdown-load-now")
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(theme::accent_dim())
                    .border_1()
                    .border_color(theme::accent())
                    .text_xs()
                    .text_color(theme::accent())
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| this.load_selected_now(cx)))
                    .child("Load selected now"),
            );
        } else {
            footer = footer.child(
                div()
                    .font_family(theme::mono_font())
                    .text_xs()
                    .text_color(theme::text_muted())
                    .child("Switches lazily on run"),
            );
        }
        if !self.status.model_id.is_empty() {
            footer = footer.child(
                div()
                    .id("dropdown-unload-gpu")
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(theme::input_bg())
                    .border_1()
                    .border_color(theme::border())
                    .text_xs()
                    .text_color(theme::text_secondary())
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| this.unload_gpu_model(cx)))
                    .child("Unload GPU"),
            );
        }

        div()
            .absolute()
            .top(px(46.0))
            .left(px(248.0))
            .w(px(400.0))
            .max_h(px(460.0))
            .p_2()
            .rounded_md()
            .bg(theme::surface())
            .border_1()
            .border_color(theme::border_strong())
            .shadow_lg()
            .flex()
            .flex_col()
            .gap_1()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(items)
            .child(footer)
    }

    fn render_stage(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut stage = div()
            .flex_1()
            .min_h_0()
            .min_w_0()
            .flex()
            .flex_col()
            .p_4()
            .gap_3()
            .bg(theme::canvas())
            .overflow_hidden();

        // Text mode shows a live scrollable multi-turn conversation thread.
        if self.selected_kind == ModelKind::Text {
            return stage.child(self.render_chat_stage(cx));
        }

        if self.running
            && let Some(p) = &self.progress
        {
            let server_elapsed = p.elapsed_ms as f64 / 1000.0;
            let live_elapsed = self
                .run_started_at
                .map_or(server_elapsed, |t| t.elapsed().as_secs_f64().max(server_elapsed));
            stage = stage
                .child(viz::render_pipeline_strip(
                    self.run_kind,
                    self.run_has_inputs,
                    self.run_has_audio,
                    p,
                    live_elapsed,
                ))
                .child(viz::render_live_generation_stage(
                    self.run_kind,
                    p,
                    self.live_preview.as_ref(),
                    live_elapsed,
                    &self.run_dims_label,
                ));
            return stage;
        }

        if let Some(item) = self.session.selected() {
            match &item.artifact {
                WorkflowArtifact::Text { .. } => {
                    stage = stage.child(self.render_chat_stage(cx));
                }
                WorkflowArtifact::Image { width, height, .. } => {
                    if let Some(render_img) = &item.preview_image {
                        stage = stage.child(
                            div()
                                .flex_1()
                                .min_h_0()
                                .min_w_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .bg(theme::surface())
                                .border_1()
                                .border_color(theme::border())
                                .rounded_md()
                                .p_3()
                                .overflow_hidden()
                                .child(
                                    img(Arc::clone(render_img))
                                        .size_full()
                                        .object_fit(ObjectFit::Contain)
                                        .rounded_sm(),
                                ),
                        );
                    }
                    let seed_str = item
                        .seed
                        .map_or_else(String::new, |s| format!("  seed {s}"));
                    stage = stage.child(self.render_output_actions(
                        format!(
                            "{}  {}x{}{seed_str}  {:.2}s",
                            item.id,
                            width,
                            height,
                            item.elapsed_ms as f64 / 1000.0
                        ),
                        &item.prompt,
                        item.seed.is_some(),
                        true,
                        cx,
                    ));
                }
                WorkflowArtifact::Video {
                    width,
                    height,
                    frames,
                    fps,
                    has_audio,
                    ..
                } => {
                    let frame_count = item.video_frames.len();
                    let cur_idx = if frame_count > 0 {
                        self.video_frame_idx.min(frame_count - 1)
                    } else {
                        0
                    };
                    let active_img = item
                        .video_frames
                        .get(cur_idx)
                        .map(|f| &f.image)
                        .or(item.preview_image.as_ref());

                    if let Some(render_img) = active_img {
                        stage = stage.child(
                            div()
                                .flex_1()
                                .min_h_0()
                                .min_w_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .bg(theme::surface())
                                .border_1()
                                .border_color(theme::border())
                                .rounded_md()
                                .p_3()
                                .overflow_hidden()
                                .child(
                                    img(Arc::clone(render_img))
                                        .size_full()
                                        .object_fit(ObjectFit::Contain)
                                        .rounded_sm(),
                                ),
                        );
                    }

                    if frame_count > 1 {
                        stage = stage.child(self.render_video_transport(
                            cur_idx,
                            frame_count,
                            *fps,
                            cx,
                        ));
                    }

                    if !item.waveform_bars.is_empty() {
                        let scrub_frac = if frame_count > 1 {
                            cur_idx as f32 / (frame_count - 1) as f32
                        } else {
                            0.0
                        };
                        let playhead = self.audio_playhead.unwrap_or(scrub_frac);
                        let is_playing_audio = self.audio_player.is_playing_item(&item.id);
                        stage = stage.child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .px_3()
                                .py_2()
                                .rounded_sm()
                                .bg(theme::surface())
                                .border_1()
                                .border_color(theme::border())
                                .child(
                                    div()
                                        .id("audio-play-btn")
                                        .px_2()
                                        .py_1()
                                        .rounded_sm()
                                        .bg(if is_playing_audio {
                                            theme::accent()
                                        } else {
                                            theme::input_bg()
                                        })
                                        .border_1()
                                        .border_color(if is_playing_audio {
                                            theme::accent()
                                        } else {
                                            theme::border()
                                        })
                                        .font_family(theme::mono_font())
                                        .text_xs()
                                        .text_color(if is_playing_audio {
                                            theme::accent_ink()
                                        } else {
                                            theme::text_primary()
                                        })
                                        .cursor_pointer()
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_audio_playback(cx);
                                        }))
                                        .child(if is_playing_audio {
                                            "Stop audio"
                                        } else {
                                            "Play audio"
                                        }),
                                )
                                .child(viz::render_waveform_bars(&item.waveform_bars, playhead))
                                .child(
                                    div()
                                        .font_family(theme::mono_font())
                                        .text_xs()
                                        .text_color(theme::text_muted())
                                        .child(format!("{:.2}s", item.audio_duration_secs)),
                                ),
                        );
                    }

                    let audio_tag = if *has_audio { " +audio" } else { "" };
                    let seed_str = item
                        .seed
                        .map_or_else(String::new, |s| format!("  seed {s}"));
                    stage = stage.child(self.render_output_actions(
                        format!(
                            "{}  {}x{}  {}f @ {}fps{audio_tag}{seed_str}  {:.2}s",
                            item.id,
                            width,
                            height,
                            frames,
                            fps,
                            item.elapsed_ms as f64 / 1000.0
                        ),
                        &item.prompt,
                        item.seed.is_some(),
                        false,
                        cx,
                    ));
                }
                WorkflowArtifact::Audio { .. } => {}
            }
            return stage;
        }

        // Quiet empty stage (per docs/design.md: no marketing/empty-state filler prose).
        stage.child(
            div()
                .flex_1()
                .rounded_md()
                .bg(theme::surface())
                .border_1()
                .border_color(theme::border()),
        )
    }

    fn render_chat_stage(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut header_row = div()
            .flex()
            .items_center()
            .justify_between()
            .px_3()
            .py_2()
            .bg(theme::input_bg())
            .border_b_1()
            .border_color(theme::border())
            .child(
                div()
                    .font_family(theme::mono_font())
                    .text_xs()
                    .text_color(theme::accent())
                    .child(format!(
                        "CHAT  {}",
                        if self.selected_model_id.is_empty() {
                            "-"
                        } else {
                            &self.selected_model_id
                        }
                    )),
            );

        if !self.chat_messages.is_empty() && !self.running {
            header_row = header_row.child(
                div()
                    .id("clear-chat-btn")
                    .px_2()
                    .py(px(2.0))
                    .rounded_sm()
                    .bg(theme::surface())
                    .border_1()
                    .border_color(theme::border())
                    .text_xs()
                    .text_color(theme::text_secondary())
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.chat_messages.clear();
                        cx.notify();
                    }))
                    .child("Clear chat"),
            );
        }

        let mut list = div()
            .id("chat-scroll-pane")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_3()
            .p_4();

        for (idx, msg) in self.chat_messages.iter().enumerate() {
            let is_user = msg.role == "user";
            let content_copy = msg.content.clone();
            let mut meta_bar = div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .font_family(theme::mono_font())
                        .text_xs()
                        .text_color(if is_user {
                            theme::accent()
                        } else {
                            theme::ok()
                        })
                        .child(if is_user {
                            "USER".to_owned()
                        } else {
                            let tok_meta = if msg.tokens > 0 && msg.elapsed_ms > 0 {
                                let tps =
                                    msg.tokens as f64 / (msg.elapsed_ms as f64 / 1000.0).max(0.01);
                                format!("  {} tok  {tps:.1} tok/s", msg.tokens)
                            } else {
                                String::new()
                            };
                            format!(
                                "{}  {:.2}s{tok_meta}",
                                msg.model_id,
                                msg.elapsed_ms as f64 / 1000.0
                            )
                        }),
                );
            meta_bar = meta_bar.child(
                div()
                    .id(SharedString::from(format!("copy-chat-{idx}")))
                    .px_2()
                    .py(px(1.0))
                    .rounded_sm()
                    .bg(theme::canvas())
                    .border_1()
                    .border_color(theme::border())
                    .text_xs()
                    .text_color(theme::text_muted())
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        cx.write_to_clipboard(ClipboardItem::new_string(content_copy.clone()));
                        this.set_toast("Copied message");
                        cx.notify();
                    }))
                    .child("Copy"),
            );

            list = list.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_3()
                    .rounded_sm()
                    .bg(if is_user {
                        theme::input_bg()
                    } else {
                        theme::canvas()
                    })
                    .border_1()
                    .border_color(if is_user {
                        theme::border_strong()
                    } else {
                        theme::border()
                    })
                    .child(meta_bar)
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme::text_primary())
                            .child(msg.content.clone()),
                    ),
            );
        }

        if self.running && self.run_kind == ModelKind::Text {
            let live_elapsed = self
                .run_started_at
                .map_or(0.0, |t| t.elapsed().as_secs_f64());
            let status_txt = self
                .progress
                .as_ref()
                .map_or("Generating...", |p| p.message.as_str());
            let body = self
                .streaming_chat_reply
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or(status_txt)
                .to_owned();
            list = list.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_3()
                    .rounded_sm()
                    .bg(theme::canvas())
                    .border_1()
                    .border_color(theme::accent())
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_family(theme::mono_font())
                                    .text_xs()
                                    .text_color(theme::accent())
                                    .child(format!("{}  {live_elapsed:.1}s", self.streaming_chat_model)),
                            ),
                    )
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme::text_primary())
                            .child(body),
                    ),
            );
        }

        div()
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .rounded_md()
            .bg(theme::surface())
            .border_1()
            .border_color(theme::border())
            .overflow_hidden()
            .child(header_row)
            .child(list)
    }

    fn render_video_transport(
        &self,
        cur_idx: usize,
        frame_count: usize,
        fps: u32,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let mut timeline = div()
            .flex_1()
            .flex()
            .items_center()
            .gap(px(2.0))
            .h(px(20.0));
        let max_ticks = 32usize;
        let step = frame_count.div_ceil(max_ticks).max(1);
        for tick in (0..frame_count).step_by(step) {
            let active = tick <= cur_idx && cur_idx < tick + step;
            let passed = tick + step <= cur_idx;
            timeline = timeline.child(
                div()
                    .id(SharedString::from(format!("scrub-{tick}")))
                    .flex_1()
                    .h(if active { px(16.0) } else { px(8.0) })
                    .rounded_sm()
                    .bg(if active {
                        theme::accent()
                    } else if passed {
                        theme::accent_dim()
                    } else {
                        theme::border()
                    })
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.scrub_video_frame(tick, cx);
                    })),
            );
        }

        let frac = if frame_count > 1 {
            (cur_idx as f32 / (frame_count - 1) as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let cur_secs = cur_idx as f64 / f64::from(fps.max(1));
        let total_secs = frame_count.saturating_sub(1) as f64 / f64::from(fps.max(1));

        div()
            .flex()
            .flex_col()
            .gap_1()
            .px_3()
            .py_2()
            .rounded_sm()
            .bg(theme::surface())
            .border_1()
            .border_color(theme::border())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .id("video-prev-btn")
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(theme::input_bg())
                            .border_1()
                            .border_color(theme::border())
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(theme::text_primary())
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| this.step_video_frame(-1, cx)))
                            .child("<"),
                    )
                    .child(
                        div()
                            .id("video-play-btn")
                            .px_3()
                            .py_1()
                            .rounded_sm()
                            .bg(if self.video_playing {
                                theme::accent()
                            } else {
                                theme::input_bg()
                            })
                            .border_1()
                            .border_color(if self.video_playing {
                                theme::accent()
                            } else {
                                theme::border()
                            })
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(if self.video_playing {
                                theme::accent_ink()
                            } else {
                                theme::text_primary()
                            })
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| this.toggle_video_play(cx)))
                            .child(if self.video_playing { "Pause" } else { "Play" }),
                    )
                    .child(
                        div()
                            .id("video-next-btn")
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .bg(theme::input_bg())
                            .border_1()
                            .border_color(theme::border())
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(theme::text_primary())
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| this.step_video_frame(1, cx)))
                            .child(">"),
                    )
                    .child(timeline)
                    .child(
                        div()
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .child(format!(
                                "F {}/{frame_count}  {cur_secs:.2}/{total_secs:.2}s",
                                cur_idx + 1
                            )),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .h(px(2.0))
                    .bg(theme::border())
                    .child(div().h_full().w(relative(frac)).bg(theme::accent())),
            )
    }

    fn render_output_actions(
        &self,
        meta: String,
        prompt: &str,
        has_seed: bool,
        is_image_output: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let mut actions = div().flex().items_center().gap_2().flex_wrap();
        actions = actions.child(action_btn("reuse-prompt-btn", "Reuse").on_click(
            cx.listener(|this, _, _, cx| this.reuse_selected_prompt(cx)),
        ));
        actions = actions.child(action_btn("copy-prompt-btn", "Copy prompt").on_click(
            cx.listener(|this, _, _, cx| this.copy_selected_prompt(cx)),
        ));
        if has_seed {
            actions = actions.child(action_btn("reuse-seed-btn", "Reuse seed").on_click(
                cx.listener(|this, _, _, cx| this.reuse_selected_seed(cx)),
            ));
        }
        if self.selected_supports_inputs() {
            let label = if is_image_output {
                "Use as input"
            } else {
                "Use frame as input"
            };
            actions = actions.child(action_btn("use-input-btn", label).on_click(
                cx.listener(|this, _, _, cx| this.use_selected_as_input(cx)),
            ));
        }
        if is_image_output && self.first_model_of_kind(ModelKind::Video).is_some() {
            actions = actions.child(
                div()
                    .id("animate-video-btn")
                    .px_3()
                    .py_1()
                    .rounded_sm()
                    .bg(theme::accent_dim())
                    .border_1()
                    .border_color(theme::accent())
                    .text_xs()
                    .text_color(theme::accent())
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| this.animate_selected_in_video(cx)))
                    .child("Animate in Video"),
            );
        }
        actions = actions.child(
            div()
                .id("save-out-btn")
                .px_3()
                .py_1()
                .rounded_sm()
                .bg(theme::accent())
                .text_xs()
                .text_color(theme::accent_ink())
                .cursor_pointer()
                .on_click(cx.listener(|this, _, _, cx| this.save_selected_output(cx)))
                .child("Save..."),
        );

        div()
            .flex()
            .flex_col()
            .gap_1()
            .px_3()
            .py_2()
            .rounded_sm()
            .bg(theme::surface())
            .border_1()
            .border_color(theme::border())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .child(meta),
                    )
                    .child(actions),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme::text_muted())
                    .child(truncate_chars(prompt, 140)),
            )
    }

    fn render_composer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.draft();
        let selected_model = self.selected_model();
        let att_err = d.attachment_validation_error(selected_model);
        let prompt_non_empty = !self.prompt_input.read(cx).text().trim().is_empty();
        let can_run =
            self.connected && !self.running && prompt_non_empty && att_err.is_none() && !self.selected_model_id.is_empty();
        let can_stop = self.running
            && !self.switching
            && (self.active_job_id.is_some() || self.run_kind == ModelKind::Text);
        let cta_label = if can_stop {
            "Stop"
        } else if self.switching {
            "Loading..."
        } else if self.running {
            "Working..."
        } else {
            match self.selected_kind {
                ModelKind::Text => "Send",
                ModelKind::Image if !d.attached.is_empty() => "Edit Image",
                ModelKind::Image => "Generate",
                ModelKind::Video if !d.attached.is_empty() => "Animate",
                ModelKind::Video => "Generate",
            }
        };

        let mut box_col = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .bg(theme::surface())
            .border_t_1()
            .border_color(theme::border());

        if let Some(err_msg) = self.error_banner.as_ref().or(att_err.as_ref()) {
            let dismissable = self.error_banner.is_some();
            let mut banner = div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .px_3()
                .py_1()
                .rounded_sm()
                .bg(theme::err_dim())
                .border_1()
                .border_color(theme::err())
                .text_xs()
                .text_color(theme::err())
                .child(err_msg.clone());
            if dismissable {
                banner = banner.child(
                    div()
                        .id("dismiss-err-btn")
                        .px_1()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.error_banner = None;
                            cx.notify();
                        }))
                        .child("[x]"),
                );
            }
            box_col = box_col.child(banner);
        }
        if let Some(note) = &self.saved_note {
            box_col = box_col.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .px_3()
                    .py_1()
                    .rounded_sm()
                    .bg(theme::ok_dim())
                    .border_1()
                    .border_color(theme::ok())
                    .text_xs()
                    .text_color(theme::ok())
                    .child(note.clone())
                    .child(
                        div()
                            .id("dismiss-note-btn")
                            .px_1()
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.saved_note = None;
                                this.saved_note_at = None;
                                cx.notify();
                            }))
                            .child("[x]"),
                    ),
            );
        }

        if self.selected_supports_inputs() || !d.attached.is_empty() {
            let mut row = div().flex().items_center().gap_2().flex_wrap();
            if self.selected_supports_inputs() {
                row = row.child(
                    action_btn("attach-img-btn", "+ Attach image").on_click(
                        cx.listener(|this, _, _, cx| this.attach_image_dialog(cx)),
                    ),
                );
            }
            let supports_flf = self.selected_has_capability(ModelCapability::FirstLastFrame);
            for (idx, att) in d.attached.iter().enumerate() {
                let role = if self.selected_kind == ModelKind::Video {
                    match idx {
                        0 => "First: ",
                        1 if supports_flf => "Last: ",
                        _ => "Ref: ",
                    }
                } else {
                    ""
                };
                let mut chip = div()
                    .id(SharedString::from(format!("att-rm-{idx}")))
                    .flex()
                    .items_center()
                    .gap_1()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(theme::input_bg())
                    .border_1()
                    .border_color(theme::border())
                    .text_xs()
                    .text_color(theme::text_secondary())
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let list = &mut this.draft_mut().attached;
                        if idx < list.len() {
                            list.remove(idx);
                            cx.notify();
                        }
                    }));
                if let Some(thumb) = &att.preview {
                    chip = chip.child(img(Arc::clone(thumb)).size(px(18.0)).rounded_sm());
                }
                row = row.child(chip.child(format!("{role}{} [x]", att.label)));
            }
            box_col = box_col.child(row);
        }

        if self.show_advanced {
            box_col = box_col.child(self.render_advanced_drawer(cx));
        }

        let summary_pill = d.compact_summary(
            self.selected_kind,
            self.selected_has_capability(ModelCapability::Audio),
        );

        let mut input_row = div()
            .flex()
            .items_end()
            .gap_2()
            .child(div().flex_1().min_w_0().child(self.prompt_input.clone()));

        if !self.prompt_input.read(cx).is_empty() {
            input_row = input_row.child(
                div()
                    .id("clear-prompt-btn")
                    .px_2()
                    .py_2()
                    .rounded_sm()
                    .bg(theme::input_bg())
                    .border_1()
                    .border_color(theme::border())
                    .text_xs()
                    .text_color(theme::text_muted())
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.draft_mut().prompt.clear();
                        this.prompt_input.update(cx, |ti, cx| ti.clear(cx));
                        cx.notify();
                    }))
                    .child("Clear"),
            );
        }

        input_row = input_row.child(
            div()
                .id("adv-toggle-btn")
                .flex()
                .items_center()
                .gap_2()
                .px_2()
                .py_2()
                .rounded_sm()
                .bg(if self.show_advanced {
                    theme::accent_dim()
                } else {
                    theme::input_bg()
                })
                .border_1()
                .border_color(if self.show_advanced {
                    theme::accent()
                } else {
                    theme::border()
                })
                .text_xs()
                .cursor_pointer()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.show_advanced = !this.show_advanced;
                    cx.notify();
                }))
                .child(
                    div()
                        .font_family(theme::mono_font())
                        .text_color(theme::text_muted())
                        .child(summary_pill),
                )
                .child(
                    div()
                        .text_color(if self.show_advanced {
                            theme::accent()
                        } else {
                            theme::text_secondary()
                        })
                        .child(if self.show_advanced { "Hide" } else { "Settings" }),
                ),
        );

        box_col.child(
            input_row.child(
                div()
                    .id("run-btn")
                    .px_4()
                    .py_2()
                    .rounded_sm()
                    .bg(if can_stop {
                        theme::err()
                    } else if !can_run {
                        theme::border()
                    } else {
                        theme::accent()
                    })
                    .text_color(if !can_run && !can_stop {
                        theme::text_muted()
                    } else {
                        theme::accent_ink()
                    })
                    .text_sm()
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        if this.running {
                            this.cancel_active_job(cx);
                        } else {
                            this.submit_prompt(cx);
                        }
                    }))
                    .child(cta_label),
            ),
        )
    }

    fn render_advanced_drawer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let d = self.draft();
        let kind = self.selected_kind;

        if kind == ModelKind::Text {
            let mut tok_group = div().flex().items_center().gap_1();
            tok_group = tok_group.child(knob_label("Max tokens"));
            for &n in CHAT_MAX_TOKEN_PRESETS {
                let active = d.max_tokens == n;
                tok_group = tok_group.child(
                    pill_btn(format!("chat-tok-{n}"), format!("{n}"), active).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.draft_mut().max_tokens = n;
                            cx.notify();
                        }),
                    ),
                );
            }
            let mut temp_group = div().flex().items_center().gap_1();
            temp_group = temp_group.child(knob_label("Temp"));
            for &t in CHAT_TEMP_PRESETS {
                let active = (d.temperature - t).abs() < 0.05;
                temp_group = temp_group.child(
                    pill_btn(format!("chat-temp-{}", (t * 10.0) as u32), format!("{t:.1}"), active)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.draft_mut().temperature = t;
                            cx.notify();
                        })),
                );
            }
            return div()
                .flex()
                .items_center()
                .gap_4()
                .flex_wrap()
                .px_3()
                .py_2()
                .rounded_sm()
                .bg(theme::canvas())
                .border_1()
                .border_color(theme::border())
                .child(tok_group)
                .child(temp_group);
        }

        // Row 1: Quality presets + Resolution presets
        let mut row1 = div().flex().items_center().gap_3().flex_wrap();
        let quality_presets = if kind == ModelKind::Video {
            VIDEO_QUALITY_PRESETS
        } else {
            IMAGE_QUALITY_PRESETS
        };
        let has_loras = self.selected_has_loras();
        let mut q_group = div().flex().items_center().gap_1();
        q_group = q_group.child(knob_label("Preset"));
        for &preset in quality_presets {
            if preset.use_turbo_lora && !has_loras {
                continue;
            }
            let active = d.steps == preset.steps
                && (d.guidance - preset.guidance).abs() < 0.1
                && d.use_turbo_lora == preset.use_turbo_lora;
            q_group = q_group.child(
                pill_btn(preset.id, preset.label, active).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.draft_mut().apply_quality(preset);
                        cx.notify();
                    },
                )),
            );
        }
        row1 = row1.child(q_group);

        let res_presets = if kind == ModelKind::Video {
            VIDEO_RESOLUTIONS
        } else {
            IMAGE_RESOLUTIONS
        };
        let mut res_group = div().flex().items_center().gap_1();
        res_group = res_group.child(knob_label("Size"));
        for &res in res_presets {
            let active = d.width == res.width && d.height == res.height;
            res_group = res_group.child(
                pill_btn(
                    format!("res-{}-{}", res.width, res.height),
                    res.label,
                    active,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    let dr = this.draft_mut();
                    dr.width = res.width;
                    dr.height = res.height;
                    cx.notify();
                })),
            );
        }
        row1 = row1.child(res_group);

        // Row 2: Steps stepper, CFG stepper, LoRA, Frames, Audio, Seed input
        let mut row2 = div().flex().items_center().gap_3().flex_wrap();
        row2 = row2.child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .child(knob_label("Steps"))
                .child(step_btn("steps-dec", "-").on_click(cx.listener(|this, _, _, cx| {
                    let s = &mut this.draft_mut().steps;
                    *s = if *s > 12 { s.saturating_sub(4) } else { (*s).saturating_sub(1).max(1) };
                    cx.notify();
                })))
                .child(mono_value(format!("{}", d.steps)))
                .child(step_btn("steps-inc", "+").on_click(cx.listener(|this, _, _, cx| {
                    let s = &mut this.draft_mut().steps;
                    *s = if *s >= 12 { (*s + 4).min(100) } else { (*s + 1).min(100) };
                    cx.notify();
                }))),
        );

        row2 = row2.child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .child(knob_label("CFG"))
                .child(step_btn("cfg-dec", "-").on_click(cx.listener(|this, _, _, cx| {
                    let g = &mut this.draft_mut().guidance;
                    *g = ((*g - 0.5) * 2.0).round() / 2.0;
                    *g = g.max(1.0);
                    cx.notify();
                })))
                .child(mono_value(format!("{:.1}", d.guidance)))
                .child(step_btn("cfg-inc", "+").on_click(cx.listener(|this, _, _, cx| {
                    let g = &mut this.draft_mut().guidance;
                    *g = ((*g + 0.5) * 2.0).round() / 2.0;
                    *g = g.min(12.0);
                    cx.notify();
                }))),
        );

        if self.selected_has_loras() {
            row2 = row2.child(
                pill_btn(
                    "toggle-lora",
                    format!("Turbo LoRA {}", if d.use_turbo_lora { "on" } else { "off" }),
                    d.use_turbo_lora,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.draft_mut().toggle_turbo_lora(kind);
                    cx.notify();
                })),
            );
        }

        if kind == ModelKind::Video {
            let mut frames_group = div().flex().items_center().gap_1();
            frames_group = frames_group.child(knob_label("Frames"));
            for &f in VIDEO_FRAME_PRESETS {
                frames_group = frames_group.child(
                    pill_btn(format!("vid-f-{f}"), format!("{f}"), d.frames == f).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.draft_mut().frames = f;
                            cx.notify();
                        }),
                    ),
                );
            }
            row2 = row2.child(frames_group);
            if self.selected_has_capability(ModelCapability::Audio) {
                row2 = row2.child(
                    pill_btn(
                        "toggle-audio",
                        format!("Audio {}", if d.audio { "on" } else { "off" }),
                        d.audio,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.draft_mut().audio = !this.draft().audio;
                        cx.notify();
                    })),
                );
            }
        }

        let mut seed_group = div()
            .flex()
            .items_center()
            .gap_1()
            .child(knob_label("Seed"))
            .child(div().w(px(116.0)).child(self.seed_input.clone()))
            .child(step_btn("seed-rand", "Rand").on_click(cx.listener(|this, _, _, cx| {
                this.draft_mut().seed_text.clear();
                this.seed_input.update(cx, |ti, cx| ti.clear(cx));
                cx.notify();
            })));
        if self.session.selected().and_then(|s| s.seed).is_some() {
            seed_group = seed_group.child(step_btn("seed-last", "Last").on_click(cx.listener(
                |this, _, _, cx| {
                    this.reuse_selected_seed(cx);
                },
            )));
        }
        row2 = row2.child(seed_group);

        // Row 3: Negative Prompt input + quick quality preset fill
        let row3 = div()
            .flex()
            .items_center()
            .gap_2()
            .child(knob_label("Neg"))
            .child(div().flex_1().min_w_0().child(self.negative_input.clone()))
            .child(
                step_btn("neg-default", "Quality+").on_click(cx.listener(|this, _, _, cx| {
                    this.draft_mut().negative_prompt = DEFAULT_NEGATIVE_PROMPT.to_owned();
                    this.negative_input
                        .update(cx, |ti, cx| ti.set_text(DEFAULT_NEGATIVE_PROMPT, cx));
                    cx.notify();
                })),
            )
            .child(
                step_btn("neg-clear", "Clear").on_click(cx.listener(|this, _, _, cx| {
                    this.draft_mut().negative_prompt.clear();
                    this.negative_input.update(cx, |ti, cx| ti.clear(cx));
                    cx.notify();
                })),
            );

        div()
            .flex()
            .flex_col()
            .gap_2()
            .px_3()
            .py_2()
            .rounded_sm()
            .bg(theme::canvas())
            .border_1()
            .border_color(theme::border())
            .child(row1)
            .child(row2)
            .child(row3)
    }

    fn render_telemetry_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let history_vec: Vec<u64> = self.vram_history_mib.iter().copied().collect();
        let (state_text, state_bg, state_fg) = if !self.connected {
            ("Offline".to_owned(), theme::err_dim(), theme::err())
        } else if self.switching {
            ("Loading".to_owned(), theme::warn_dim(), theme::warn())
        } else if let Some(p) = &self.progress {
            let label = if p.stage == "denoising" && p.total_steps > 0 {
                format!("Denoising {}/{}", p.step, p.total_steps)
            } else {
                viz::human_stage_title(&p.stage).to_owned()
            };
            (label, theme::accent_dim(), theme::accent())
        } else if self.status.model_id.is_empty() {
            ("Unloaded".to_owned(), theme::input_bg(), theme::text_muted())
        } else {
            ("Idle".to_owned(), theme::ok_dim(), theme::ok())
        };

        let mut history = div()
            .id("workflow-history-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_2();

        for (i, item) in self.session.items.iter().enumerate().rev() {
            let selected = self.session.selected_index == Some(i);
            let (kind_badge, meta_text) = match &item.artifact {
                WorkflowArtifact::Image { width, height, .. } => {
                    ("IMG", format!("{width}x{height}"))
                }
                WorkflowArtifact::Video {
                    width,
                    height,
                    frames,
                    ..
                } => ("VID", format!("{width}x{height} {frames}f")),
                WorkflowArtifact::Text { .. } => ("TXT", item.model_id.clone()),
                WorkflowArtifact::Audio { .. } => ("AUD", "32kHz".to_owned()),
            };
            let prompt_short = truncate_chars(&item.prompt, 34);
            let chain = if item.parent_ids.is_empty() {
                String::new()
            } else {
                format!(" <- {}", item.parent_ids.join(","))
            };

            let thumb = if let Some(preview) = &item.preview_image {
                div()
                    .size(px(40.0))
                    .rounded_sm()
                    .overflow_hidden()
                    .bg(theme::canvas())
                    .border_1()
                    .border_color(theme::border())
                    .child(img(Arc::clone(preview)).size(px(40.0)))
            } else {
                div()
                    .size(px(40.0))
                    .rounded_sm()
                    .bg(theme::canvas())
                    .border_1()
                    .border_color(theme::border())
                    .flex()
                    .items_center()
                    .justify_center()
                    .font_family(theme::mono_font())
                    .text_xs()
                    .text_color(theme::accent())
                    .child(kind_badge)
            };

            history = history.child(
                div()
                    .id(SharedString::from(format!("hist-{i}")))
                    .flex()
                    .items_center()
                    .gap_2()
                    .p_2()
                    .rounded_sm()
                    .bg(if selected {
                        theme::surface_elevated()
                    } else {
                        theme::canvas()
                    })
                    .border_1()
                    .border_color(if selected {
                        theme::accent()
                    } else {
                        theme::border()
                    })
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_session_item(i, cx);
                    }))
                    .child(thumb)
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .overflow_hidden()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .font_family(theme::mono_font())
                                            .text_xs()
                                            .text_color(theme::accent())
                                            .child(format!("[{kind_badge}] {}", item.id)),
                                    )
                                    .child(
                                        div()
                                            .font_family(theme::mono_font())
                                            .text_xs()
                                            .text_color(theme::text_muted())
                                            .child(format!(
                                                "{:.1}s",
                                                item.elapsed_ms as f64 / 1000.0
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme::text_primary())
                                    .child(prompt_short),
                            )
                            .child(
                                div()
                                    .font_family(theme::mono_font())
                                    .text_xs()
                                    .text_color(theme::text_muted())
                                    .child(format!("{meta_text}{chain}")),
                            ),
                    ),
            );
        }

        let loaded_label = if self.status.model_id.is_empty() {
            "none (unloaded)".to_owned()
        } else {
            truncate_chars(&self.status.model_id, 24)
        };
        let selected_label = if self.selected_model_id.is_empty() {
            "-".to_owned()
        } else {
            truncate_chars(&self.selected_model_id, 24)
        };

        let mut residency_actions = div().flex().items_center().gap_2();
        if !self.selected_model_id.is_empty() && !self.is_selected_loaded() && !self.running {
            residency_actions = residency_actions.child(
                div()
                    .id("sidebar-load-btn")
                    .flex_1()
                    .py_1()
                    .rounded_sm()
                    .bg(theme::accent_dim())
                    .border_1()
                    .border_color(theme::accent())
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .text_color(theme::accent())
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| this.load_selected_now(cx)))
                    .child("Load model"),
            );
        }
        if !self.status.model_id.is_empty() && !self.running {
            residency_actions = residency_actions.child(
                div()
                    .id("sidebar-unload-btn")
                    .flex_1()
                    .py_1()
                    .rounded_sm()
                    .bg(theme::input_bg())
                    .border_1()
                    .border_color(theme::border())
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .text_color(theme::text_secondary())
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| this.unload_gpu_model(cx)))
                    .child("Unload VRAM"),
            );
        }

        div()
            .w(px(308.0))
            .min_h_0()
            .flex()
            .flex_col()
            .gap_3()
            .p_3()
            .bg(theme::surface())
            .border_l_1()
            .border_color(theme::border())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(theme::accent())
                            .child("ENGINE"),
                    )
                    .child(
                        div()
                            .px_2()
                            .py(px(2.0))
                            .rounded_sm()
                            .bg(state_bg)
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(state_fg)
                            .child(state_text),
                    ),
            )
            .child(metric_row("Selected", &selected_label))
            .child(metric_row("In VRAM", &loaded_label))
            .child(metric_row("Arch", &self.status.architecture))
            .child(metric_row("Quant", &self.status.weight_format))
            .child(metric_row(
                "GPU",
                &format!(
                    "{} {}",
                    compact_gpu_name(&self.status.device_name),
                    self.status.device_sm
                ),
            ))
            .child(viz::render_vram_panel(
                self.status.vram_used_bytes,
                self.status.vram_total_bytes,
                &history_vec,
            ))
            .child(residency_actions)
            .child(
                div()
                    .pt_2()
                    .border_t_1()
                    .border_color(theme::border())
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(theme::accent())
                            .child(format!("WORKFLOW ({})", self.session.items.len())),
                    )
                    .child(
                        div()
                            .font_family(theme::mono_font())
                            .text_xs()
                            .text_color(theme::text_muted())
                            .child(format!("{} nodes", self.session.graph.nodes.len())),
                    ),
            )
            .child(history)
    }
}

fn prompt_placeholder(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Image => "Describe the image... (Enter to generate, Shift+Enter for newline)",
        ModelKind::Video => "Describe the video scene and motion... (Enter to generate, Shift+Enter for newline)",
        ModelKind::Text => "Message... (Enter to send, Shift+Enter for newline)",
    }
}

fn kind_tag(kind: Option<ModelKind>) -> &'static str {
    match kind {
        Some(ModelKind::Image) => "IMG",
        Some(ModelKind::Video) => "VID",
        _ => "TXT",
    }
}

fn compact_gpu_name(name: &str) -> String {
    let trimmed = name
        .strip_prefix("NVIDIA GeForce ")
        .or_else(|| name.strip_prefix("NVIDIA "))
        .unwrap_or(name);
    truncate_chars(trimmed, 20)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

fn metric_row(label: &str, value: &str) -> impl IntoElement {
    div()
        .flex()
        .justify_between()
        .gap_2()
        .text_xs()
        .child(div().text_color(theme::text_muted()).child(label.to_owned()))
        .child(
            div()
                .font_family(theme::mono_font())
                .text_color(theme::text_primary())
                .child(value.to_owned()),
        )
}

fn knob_label(label: &'static str) -> impl IntoElement {
    div()
        .font_family(theme::mono_font())
        .text_xs()
        .text_color(theme::text_muted())
        .child(label)
}

fn mono_value(value: String) -> impl IntoElement {
    div()
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(theme::input_bg())
        .border_1()
        .border_color(theme::border())
        .font_family(theme::mono_font())
        .text_xs()
        .text_color(theme::text_primary())
        .child(value)
}

fn action_btn(id: &'static str, label: &'static str) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(theme::input_bg())
        .border_1()
        .border_color(theme::border())
        .text_xs()
        .text_color(theme::text_primary())
        .cursor_pointer()
        .child(label)
}

fn step_btn(id: &'static str, label: &'static str) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(theme::input_bg())
        .border_1()
        .border_color(theme::border())
        .font_family(theme::mono_font())
        .text_xs()
        .text_color(theme::text_secondary())
        .cursor_pointer()
        .child(label)
}

fn pill_btn(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    active: bool,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id.into())
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(if active {
            theme::accent_dim()
        } else {
            theme::input_bg()
        })
        .border_1()
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .font_family(theme::mono_font())
        .text_xs()
        .text_color(if active {
            theme::accent()
        } else {
            theme::text_primary()
        })
        .cursor_pointer()
        .child(label.into())
}

impl Focusable for IonStudioApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for IonStudioApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut root = div()
            .relative()
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|_, _: &FocusNext, window, _| window.focus_next()))
            .on_action(cx.listener(|_, _: &FocusPrev, window, _| window.focus_prev()))
            .on_key_down(cx.listener(Self::on_key_down))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_root_mouse_down))
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::canvas())
            .text_color(theme::text_primary())
            .child(self.render_header(cx))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_row()
                    .overflow_hidden()
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .overflow_hidden()
                            .child(self.render_stage(cx))
                            .child(self.render_composer(cx)),
                    )
                    .child(self.render_telemetry_sidebar(cx)),
            );

        if self.show_model_menu {
            root = root.child(self.render_model_dropdown(cx));
        }
        root
    }
}
