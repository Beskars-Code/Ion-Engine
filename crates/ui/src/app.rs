//! Zed GPUI root view (`IonStudioApp`): the state and behavior behind the creation views and
//! the Monitor page, per `docs/design.md`. The files in `app/` draw them.

mod chat;
mod composer;
mod media_stage;
mod model_picker;
mod notices;
mod settings;
mod sidebar;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    App, AppContext as _, ClipboardItem, Context, Div, Entity, FocusHandle, Focusable,
    InteractiveElement, IntoElement, KeyBinding, KeyDownEvent, MouseButton, MouseDownEvent,
    ParentElement, Render, RenderImage, ScrollHandle, Styled, Subscription, Window, actions, div,
    px,
};
use ion_engine::{WorkflowArtifact, WorkflowStage};
use ion_model::{ModelCapability, ModelKind};

use crate::client::{
    CompletedMediaJob, ImageJobParams, JobProgressUpdate, MeshJobParams, ServedModel, ServedStatus,
    StudioClient, VideoJobParams,
};
use crate::draft::{MESH_STAGES, ModeDraft};
use crate::media::{AudioPlayer, DecodedVideoFrame, decode_avi_frames, extract_wav_waveform};
use crate::mesh_view::{MeshModel, MeshView};
use crate::monitor::{MonitorEvent, MonitorView};
use crate::telemetry::TelemetryStore;
use crate::text_input::{InputChars, TextInput, TextInputConfig, TextInputEvent};
use crate::theme;
use crate::workflow::{AttachedImage, SessionItem, WorkflowSession, decode_render_image};

const TOAST_DURATION_SECS: f64 = 4.0;
/// A server this app started gets this long before its silence counts as an error.
const BOOT_GRACE: Duration = Duration::from_secs(6);
/// The widest the conversation, the notices and the composer get.
const COLUMN_WIDTH: f32 = 840.0;

/// The creation views in navigation order, each with the kind of model that serves it.
const VIEWS: [(ModelKind, &str); 4] = [
    (ModelKind::Text, "Chat"),
    (ModelKind::Image, "Image"),
    (ModelKind::Video, "Video"),
    (ModelKind::Mesh, "3D"),
];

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

/// What the main area shows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    /// A creation view. `selected_kind` says whether it is Chat, Image, Video or 3D.
    Studio,
    Monitor,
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
        mesh: Option<Arc<MeshModel>>,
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
    page: Page,
    // Live hardware and model telemetry, shared by the sidebar and the Monitor page.
    telemetry: Entity<TelemetryStore>,
    monitor: Entity<MonitorView>,
    // Focusable native text inputs shared across modes (synced into `drafts[selected_kind]`).
    prompt_input: Entity<TextInput>,
    negative_input: Entity<TextInput>,
    seed_input: Entity<TextInput>,
    /// The 3D guidance of each flow stage, in `MESH_STAGES` order.
    guidance_inputs: [Entity<TextInput>; 3],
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
    // Session history and multi-turn chat thread.
    session: WorkflowSession,
    chat_messages: Vec<ChatEntry>,
    streaming_chat_reply: Option<String>,
    streaming_chat_model: String,
    chat_cancel: Arc<AtomicBool>,
    chat_scroll: ScrollHandle,
    /// Chat messages, by index, whose reasoning the user folded or unfolded by hand.
    reasoning_flipped: HashSet<usize>,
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
    show_settings: bool,
    // Video & audio playback state for the currently selected clip.
    video_frame_idx: usize,
    video_playing: bool,
    last_frame_advance: Instant,
    audio_player: AudioPlayer,
    audio_playhead: Option<f32>,
    mesh_view: Entity<MeshView>,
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
                    chars: InputChars::Any,
                    monospace: false,
                    font_size_px: 14.0,
                    line_height_px: 22.0,
                    min_lines: 2,
                    max_lines: 10,
                    tab_index: 1,
                    framed: false,
                },
                cx,
            )
        });
        let negative_input = cx.new(|cx| {
            TextInput::new(
                TextInputConfig {
                    placeholder: "Things to avoid"
                        .into(),
                    multiline: true,
                    chars: InputChars::Any,
                    monospace: false,
                    font_size_px: 12.5,
                    line_height_px: 18.0,
                    min_lines: 1,
                    max_lines: 3,
                    tab_index: 2,
                    framed: true,
                },
                cx,
            )
        });
        let seed_input = cx.new(|cx| {
            TextInput::new(
                TextInputConfig {
                    placeholder: "random".into(),
                    multiline: false,
                    chars: InputChars::Digits,
                    monospace: true,
                    font_size_px: 12.0,
                    line_height_px: 18.0,
                    min_lines: 1,
                    max_lines: 1,
                    tab_index: 3,
                    framed: true,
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

        let guidance_inputs: [Entity<TextInput>; 3] = std::array::from_fn(|index| {
            cx.new(|cx| {
                TextInput::new(
                    TextInputConfig {
                        multiline: false,
                        chars: InputChars::Decimal,
                        monospace: true,
                        font_size_px: 12.0,
                        line_height_px: 18.0,
                        max_lines: 1,
                        tab_index: 4 + index as isize,
                        ..TextInputConfig::default()
                    },
                    cx,
                )
            })
        });
        let mut subscriptions = vec![sub_prompt, sub_neg, sub_seed];
        for (input, (stage, _)) in guidance_inputs.iter().zip(MESH_STAGES) {
            subscriptions.push(cx.subscribe_in(
                input,
                window,
                move |this, input, ev: &TextInputEvent, window, cx| match ev {
                    TextInputEvent::Change => {
                        let guidance = input.read(cx).text().parse().ok();
                        this.draft_mut().mesh_sampler.stage_mut(stage).guidance = guidance;
                        cx.notify();
                    }
                    TextInputEvent::Submit => this.submit_prompt(cx),
                    TextInputEvent::Blur => {
                        window.focus(&this.focus_handle);
                        cx.notify();
                    }
                },
            ));
        }

        prompt_input.update(cx, |ti, cx| ti.focus(window, cx));

        let mut drafts = HashMap::new();
        drafts.insert(ModelKind::Image, ModeDraft::for_kind(ModelKind::Image));
        drafts.insert(ModelKind::Video, ModeDraft::for_kind(ModelKind::Video));
        drafts.insert(ModelKind::Text, ModeDraft::for_kind(ModelKind::Text));
        drafts.insert(ModelKind::Mesh, ModeDraft::for_kind(ModelKind::Mesh));

        let telemetry = cx.new(|cx| TelemetryStore::new(client.clone(), cx));
        let monitor = cx.new(|cx| MonitorView::new(telemetry.clone(), cx));
        let sub_telemetry = cx.observe(&telemetry, |_, _, cx| cx.notify());
        let sub_monitor = cx.subscribe(&monitor, |this, _, event: &MonitorEvent, cx| {
            this.on_monitor_event(event, cx);
        });
        subscriptions.extend([sub_telemetry, sub_monitor]);

        let mut app = Self {
            client,
            focus_handle,
            _subscriptions: subscriptions,
            page: Page::Studio,
            telemetry,
            monitor,
            prompt_input,
            negative_input,
            seed_input,
            guidance_inputs,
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
            session: WorkflowSession::default(),
            chat_messages: Vec::new(),
            streaming_chat_reply: None,
            streaming_chat_model: String::new(),
            chat_cancel: Arc::new(AtomicBool::new(false)),
            chat_scroll: ScrollHandle::new(),
            reasoning_flipped: HashSet::new(),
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
            show_settings: false,
            video_frame_idx: 0,
            video_playing: false,
            last_frame_advance: Instant::now(),
            audio_player: AudioPlayer::default(),
            audio_playhead: None,
            mesh_view: cx.new(|_| MeshView::new()),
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
        if self.show_settings {
            self.negative_input.update(cx, |ti, cx| {
                ti.tick_blink(cx);
            });
            self.seed_input.update(cx, |ti, cx| {
                ti.tick_blink(cx);
            });
            for input in &self.guidance_inputs {
                input.update(cx, |ti, cx| {
                    ti.tick_blink(cx);
                });
            }
        }
    }

    fn any_input_focused(&self, window: &Window, cx: &App) -> bool {
        self.prompt_input.read(cx).is_focused(window)
            || self.negative_input.read(cx).is_focused(window)
            || self.seed_input.read(cx).is_focused(window)
            || self
                .guidance_inputs
                .iter()
                .any(|input| input.read(cx).is_focused(window))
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

    /// The model in VRAM, for display. Telemetry refreshes every second, also during a run;
    /// `status` waits for the run to end, so it only serves while telemetry is absent.
    fn resident_model_id<'a>(&'a self, cx: &'a App) -> &'a str {
        match self.telemetry.read(cx).snapshot() {
            Some(snapshot) => snapshot
                .resident_model()
                .map_or("", |model| model.id.as_str()),
            None => &self.status.model_id,
        }
    }

    fn resident_kind(&self, cx: &App) -> Option<ModelKind> {
        match self.telemetry.read(cx).snapshot() {
            Some(snapshot) => snapshot.resident_model().map(|model| model.kind),
            None => self.status.model_kind,
        }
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

    /// A chat reply is streaming, or a load started from the Chat view is in flight.
    fn text_run_active(&self) -> bool {
        self.running && self.run_kind == ModelKind::Text
    }

    fn can_start_chat(&self) -> bool {
        !self.text_run_active() && self.first_model_of_kind(ModelKind::Text).is_some()
    }

    /// Views replace the text prompt for mesh reconstruction. Keep the text as a draft.
    fn using_mesh_views(&self) -> bool {
        self.selected_kind == ModelKind::Mesh && !self.draft().attached.is_empty()
    }

    fn can_submit(&self, cx: &App) -> bool {
        self.connected
            && !self.running
            && !self.selected_model_id.is_empty()
            && (self.using_mesh_views() || !self.prompt_input.read(cx).text().trim().is_empty())
    }

    fn focus_prompt(&self, window: &mut Window, cx: &mut Context<Self>) {
        if self.using_mesh_views() {
            window.focus(&self.focus_handle);
            return;
        }
        self.prompt_input
            .update(cx, |input, cx| input.focus(window, cx));
    }

    /// Opens Chat, Image, Video or 3D with the model last used there. Nothing is loaded.
    fn open_creation_view(&mut self, kind: ModelKind, window: &mut Window, cx: &mut Context<Self>) {
        self.page = Page::Studio;
        self.show_model_menu = false;
        self.switch_mode_ui(kind, cx);
        self.focus_prompt(window, cx);
        cx.notify();
    }

    fn open_monitor(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.page = Page::Monitor;
        self.show_model_menu = false;
        window.focus(&self.focus_handle);
        cx.notify();
    }

    fn new_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.can_start_chat() {
            return;
        }
        self.chat_messages.clear();
        self.reasoning_flipped.clear();
        self.open_creation_view(ModelKind::Text, window, cx);
    }

    fn toggle_reasoning(&mut self, index: usize, cx: &mut Context<Self>) {
        if !self.reasoning_flipped.remove(&index) {
            self.reasoning_flipped.insert(index);
        }
        cx.notify();
    }

    /// The history item on the open view's stage. An item of another kind is not shown.
    fn stage_item(&self) -> Option<&SessionItem> {
        self.session
            .selected()
            .filter(|item| media_kind(&item.artifact) == Some(self.selected_kind))
    }

    fn shown_item_id(&self) -> Option<&str> {
        if self.page != Page::Studio {
            return None;
        }
        self.stage_item().map(|item| item.id.as_str())
    }

    /// Selects a history item, or none, and rewinds playback for it.
    fn show_session_item(&mut self, index: Option<usize>) {
        self.session.selected_index = index;
        self.video_frame_idx = 0;
        self.last_frame_advance = Instant::now();
        self.audio_player.stop();
        self.audio_playhead = None;
        self.video_playing = self
            .session
            .selected()
            .is_some_and(|item| item.video_frames.len() > 1);
    }

    /// Moves the selection to the newest result the open view can show, so the stage's
    /// actions and the playback keys always act on what is on screen.
    fn keep_selection_in_view(&mut self) {
        let kind = self.selected_kind;
        if kind == ModelKind::Text || self.stage_item().is_some() {
            return;
        }
        let newest = self
            .session
            .items
            .iter()
            .rposition(|item| media_kind(&item.artifact) == Some(kind));
        if newest != self.session.selected_index {
            self.show_session_item(newest);
        }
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
            self.keep_selection_in_view();
        }
        self.error_banner = None;
        cx.notify();
    }

    fn is_booting(&self) -> bool {
        self.autostarted_at
            .is_some_and(|started| started.elapsed() < BOOT_GRACE)
    }

    /// Carries out a Load or Unload the user clicked on the Monitor page.
    fn on_monitor_event(&mut self, event: &MonitorEvent, cx: &mut Context<Self>) {
        let MonitorEvent::LoadModel(model_id) = event else {
            self.unload_gpu_model(cx);
            return;
        };
        // The Studio follows the Monitor's choice, so its selection and the VRAM agree afterwards.
        self.select_model_ui(model_id.clone(), cx);
        if self.selected_model_id == *model_id {
            self.load_selected_now(cx);
        }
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
        self.keep_selection_in_view();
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
                self.status = status;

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
                for m in &mut self.models {
                    m.active = !status.model_id.is_empty() && m.id == status.model_id;
                }
                self.status = status;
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
                        preview_png: job.preview_png,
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

    /// Opens a history item in its own view.
    fn select_session_item(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(kind) = self
            .session
            .items
            .get(index)
            .and_then(|item| media_kind(&item.artifact))
        else {
            return;
        };
        self.show_session_item(Some(index));
        self.open_creation_view(kind, window, cx);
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
        let dialog =
            rfd::FileDialog::new().add_filter("Images", &["png", "jpg", "jpeg", "webp"]);
        if let Some(path) = dialog.pick_file() {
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
        let (ext, filter_name) = match item.artifact {
            WorkflowArtifact::Video { .. } => ("avi", "MJPEG AVI Video"),
            WorkflowArtifact::Mesh { .. } => ("glb", "glTF Binary"),
            _ => ("png", "PNG Image"),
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
            ModelKind::Image => format!("{}x{}  {}s  CFG {:.1}", d.width, d.height, d.steps, d.guidance),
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
                self.chat_scroll.scroll_to_bottom();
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
                self.progress = Some(JobProgressUpdate {
                    stage: initial_stage.to_owned(),
                    step: 0,
                    total_steps: 0,
                    vram_mib: self.status.vram_used_bytes / (1024 * 1024),
                    vram_total_mib: self.status.vram_total_bytes / (1024 * 1024),
                    elapsed_ms: 0,
                    message: initial_msg,
                    preview_png: None,
                });
                let params = MeshJobParams {
                    model_id,
                    prompt: prompt.clone(),
                    input_pngs: d.attached.iter().map(|a| a.png_bytes.clone()).collect(),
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
                            video_frames: Vec::new(),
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

    fn on_key_down(&mut self, ev: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        // Never intercept typing, space, or arrow keys while any TextInput is focused.
        if self.any_input_focused(window, cx) {
            return;
        }
        let scrubbing = self.page == Page::Studio
            && !self.running
            && self
                .stage_item()
                .is_some_and(|item| item.video_frames.len() > 1);
        match ev.keystroke.key.as_str() {
            "escape" => {
                if self.show_model_menu {
                    self.show_model_menu = false;
                } else {
                    self.error_banner = None;
                }
                cx.notify();
            }
            "space" if scrubbing =>
            {
                self.toggle_video_play(cx);
                cx.stop_propagation();
            }
            "left" if scrubbing =>
            {
                self.step_video_frame(-1, cx);
                cx.stop_propagation();
            }
            "right" if scrubbing =>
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
}

fn prompt_placeholder(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Text => "Message",
        ModelKind::Image => "Describe the image",
        ModelKind::Video => "Describe the scene and its motion",
        ModelKind::Mesh => "Describe the object or attach views",
    }
}

/// Decodes a finished mesh job's GLB for the 3D view.
fn mesh_done(job: CompletedMediaJob) -> anyhow::Result<(CompletedMediaJob, MeshModel)> {
    let glb = job.glb_bytes.as_deref().unwrap_or_default();
    let model = MeshModel::from_glb(glb)
        .map_err(|e| anyhow::anyhow!("Cannot read the generated mesh: {e}"))?;
    Ok((job, model))
}

/// The creation view a generated artifact belongs to. Replies and audio have no stage.
fn media_kind(artifact: &WorkflowArtifact) -> Option<ModelKind> {
    match artifact {
        WorkflowArtifact::Image { .. } => Some(ModelKind::Image),
        WorkflowArtifact::Video { .. } => Some(ModelKind::Video),
        WorkflowArtifact::Mesh { .. } => Some(ModelKind::Mesh),
        WorkflowArtifact::Text { .. } | WorkflowArtifact::Audio { .. } => None,
    }
}

/// Centers `content` in the column the conversation, the notices and the composer share.
/// The column has a pixel width that shrinks to fit, not a `max_w` clamp: gpui measures wrapped
/// text before it applies a clamp, which leaves the column shorter than its text.
fn centered(content: Div) -> Div {
    div()
        .flex()
        .flex_none()
        .justify_center()
        .child(content.w(px(COLUMN_WIDTH)).min_w_0())
}

fn main_area() -> Div {
    div()
        .flex_1()
        .min_w_0()
        .min_h_0()
        .flex()
        .flex_col()
        .overflow_hidden()
}

impl Focusable for IonStudioApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl IonStudioApp {
    /// Chat, Image, Video or 3D: the content, then the notices and the composer in one column.
    fn render_creation_view(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let content = if self.selected_kind == ModelKind::Text {
            self.render_chat(cx).into_any_element()
        } else {
            self.render_media_stage(cx).into_any_element()
        };
        let blocker = self
            .draft()
            .attachment_validation_error(self.selected_model());
        let notices = self.render_notices(blocker.as_deref(), cx).map(centered);
        let composer = centered(self.render_composer(blocker.is_none(), window, cx));
        main_area().child(content).child(
            div()
                .flex_none()
                .px_6()
                .pt_2()
                .pb_4()
                .flex()
                .flex_col()
                .gap_2()
                .children(notices)
                .child(composer),
        )
    }

    fn render_monitor(&self, cx: &mut Context<Self>) -> Div {
        // An unreachable server is the Monitor's own notice; saying it twice helps nobody.
        let notices = self
            .connected
            .then(|| self.render_notices(None, cx))
            .flatten()
            .map(|notices| notices.px_4().pt_4());
        main_area()
            .children(notices)
            .child(div().flex_1().min_h_0().child(self.monitor.clone()))
    }
}

impl Render for IonStudioApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let main = match self.page {
            Page::Studio => self.render_creation_view(window, cx),
            Page::Monitor => self.render_monitor(cx),
        };
        div()
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|_, _: &FocusNext, window, _| window.focus_next()))
            .on_action(cx.listener(|_, _: &FocusPrev, window, _| window.focus_prev()))
            .on_key_down(cx.listener(Self::on_key_down))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_root_mouse_down))
            .size_full()
            .flex()
            .bg(theme::canvas())
            .text_color(theme::text_primary())
            .child(self.render_sidebar(cx))
            .child(main)
    }
}
