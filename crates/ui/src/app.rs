mod background;
mod catalog;
mod chat;
mod composer;
mod files;
mod history;
mod media_stage;
mod model_picker;
mod notices;
mod playback;
mod run;
mod server;
mod settings;
mod sidebar;

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    App, AppContext as _, Context, Div, Entity, FocusHandle, Focusable, InteractiveElement,
    IntoElement, KeyBinding, KeyDownEvent, MouseButton, MouseDownEvent, ParentElement, Render,
    RenderImage, Styled, Subscription, Window, actions, div, px,
};
use ion_engine::WorkflowArtifact;
use ion_model::ModelKind;

use crate::client::{
    CompletedMediaJob, JobProgressUpdate, ServedModel, ServedStatus, StudioClient,
};
use crate::draft::{MESH_STAGES, ModeDraft};
use crate::media::{AudioPlayer, VideoFrames};
use crate::mesh_view::{MeshModel, MeshView};
use crate::monitor::{MonitorEvent, MonitorView};
use crate::telemetry::TelemetryStore;
use crate::text_input::{InputChars, TextInput, TextInputConfig, TextInputEvent};
use crate::theme;
use crate::workflow::{AttachedImage, WorkflowSession};
use chat::ChatThread;
use playback::{FrameRequest, VideoCache};

const TOAST_DURATION_SECS: f64 = 4.0;
const BOOT_GRACE: Duration = Duration::from_secs(6);
const COLUMN_WIDTH: f32 = 840.0;

const VIEWS: [(ModelKind, &str); 4] = [
    (ModelKind::Text, "Chat"),
    (ModelKind::Image, "Image"),
    (ModelKind::Video, "Video"),
    (ModelKind::Mesh, "3D"),
];

actions!(ion_studio, [FocusNext, FocusPrev]);

pub fn register_keybindings(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("tab", FocusNext, None),
        KeyBinding::new("shift-tab", FocusPrev, None),
    ]);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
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
    ChatReasoningExpected,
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
        video_frames: VideoFrames,
        mesh: Option<Arc<MeshModel>>,
        waveform_bars: Vec<f32>,
        audio_duration_secs: f32,
    },
    JobError(String),
    NoticeError(String),
    VideoFramesReady {
        request: FrameRequest,
        frames: Vec<Option<Arc<RenderImage>>>,
    },
    AttachmentPicked {
        kind: ModelKind,
        result: Result<Option<AttachedImage>, String>,
    },
    SaveFinished(Result<Option<String>, String>),
}

pub struct IonStudioApp {
    client: StudioClient,
    focus_handle: FocusHandle,
    _subscriptions: Vec<Subscription>,
    page: Page,
    telemetry: Entity<TelemetryStore>,
    monitor: Entity<MonitorView>,
    prompt_input: Entity<TextInput>,
    negative_input: Entity<TextInput>,
    seed_input: Entity<TextInput>,
    guidance_inputs: [Entity<TextInput>; 3],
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
    session: WorkflowSession,
    chat: ChatThread,
    chat_cancel: Arc<AtomicBool>,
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
    file_dialog_open: bool,
    window_active: bool,
    video_cache: VideoCache,
    video_frame_idx: usize,
    video_playing: bool,
    last_frame_advance: Instant,
    audio_player: AudioPlayer,
    audio_playhead: Option<f32>,
    mesh_view: Entity<MeshView>,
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
                    placeholder: "Things to avoid".into(),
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
                        placeholder: "".into(),
                        multiline: false,
                        chars: InputChars::Decimal,
                        monospace: true,
                        font_size_px: 12.0,
                        line_height_px: 18.0,
                        min_lines: 1,
                        max_lines: 1,
                        tab_index: 4 + index as isize,
                        framed: true,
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

        let sub_activation = cx.observe_window_activation(window, |this, window, cx| {
            this.window_active = window.is_window_active();
            this.last_frame_advance = Instant::now();
            if !this.window_active {
                this.audio_player.stop();
                this.audio_playhead = None;
            }
            cx.notify();
        });

        let mut app = Self {
            client,
            focus_handle,
            _subscriptions: {
                subscriptions.extend([sub_telemetry, sub_monitor, sub_activation]);
                subscriptions
            },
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
            chat: ChatThread::default(),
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
            show_settings: false,
            file_dialog_open: false,
            window_active: window.is_window_active(),
            video_cache: VideoCache::default(),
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

    fn tick_input_blinks(&self, cx: &mut Context<Self>) {
        self.prompt_input.update(cx, |ti, cx| {
            ti.tick_blink(cx);
        });
        if self.show_settings && self.selected_kind != ModelKind::Text {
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

    fn text_run_active(&self) -> bool {
        self.running && self.run_kind == ModelKind::Text
    }

    fn can_start_chat(&self) -> bool {
        !self.text_run_active() && self.first_model_of_kind(ModelKind::Text).is_some()
    }

    fn using_mesh_views(&self) -> bool {
        self.selected_kind == ModelKind::Mesh && !self.draft().attached.is_empty()
    }

    fn can_submit(&self, cx: &App) -> bool {
        self.connected
            && !self.running
            && self.selected_model().is_some()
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
        self.chat.clear();
        self.open_creation_view(ModelKind::Text, window, cx);
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.saved_note = Some(msg.into());
        self.saved_note_at = Some(Instant::now());
    }

    fn sync_inputs_from_draft(&self, cx: &mut Context<Self>) {
        let draft = self.draft();
        let placeholder = prompt_placeholder(self.selected_kind);
        self.prompt_input.update(cx, |ti, cx| {
            ti.set_placeholder(placeholder, cx);
            if ti.text() != draft.prompt {
                ti.set_text(draft.prompt.clone(), cx);
            }
        });
        self.negative_input.update(cx, |ti, cx| {
            if ti.text() != draft.negative_prompt {
                ti.set_text(draft.negative_prompt.clone(), cx);
            }
        });
        self.seed_input.update(cx, |ti, cx| {
            if ti.text() != draft.seed_text {
                ti.set_text(draft.seed_text.clone(), cx);
            }
        });
    }

    fn on_key_down(&mut self, ev: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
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
            "space" if scrubbing => {
                self.toggle_video_play(cx);
                cx.stop_propagation();
            }
            "left" if scrubbing => {
                self.step_video_frame(-1, cx);
                cx.stop_propagation();
            }
            "right" if scrubbing => {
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

fn mesh_done(job: CompletedMediaJob) -> anyhow::Result<(CompletedMediaJob, MeshModel)> {
    let glb = job.glb_bytes.as_deref().unwrap_or_default();
    let model = MeshModel::from_glb(glb)
        .map_err(|e| anyhow::anyhow!("Cannot read the generated mesh: {e}"))?;
    Ok((job, model))
}

fn media_kind(artifact: &WorkflowArtifact) -> Option<ModelKind> {
    match artifact {
        WorkflowArtifact::Image { .. } => Some(ModelKind::Image),
        WorkflowArtifact::Video { .. } => Some(ModelKind::Video),
        WorkflowArtifact::Mesh { .. } => Some(ModelKind::Mesh),
        WorkflowArtifact::Text { .. } | WorkflowArtifact::Audio { .. } => None,
    }
}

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
    fn render_creation_view(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let content = if self.selected_kind == ModelKind::Text {
            self.render_chat(window, cx).into_any_element()
        } else {
            self.render_media_stage(window, cx).into_any_element()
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
