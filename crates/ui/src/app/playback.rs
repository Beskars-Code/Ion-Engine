use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{App, Context, RenderImage};
use ion_engine::WorkflowArtifact;
use ion_model::ModelKind;

use super::{BgUpdate, IonStudioApp, Page};
use crate::workflow::SessionItem;

const FRAMES_PER_WINDOW: usize = 4;
const WINDOW_COUNT: usize = 2;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct FrameRequest {
    pub(super) item_id: String,
    start: usize,
}

struct FrameWindow {
    request: FrameRequest,
    frames: Vec<Option<Arc<RenderImage>>>,
}

#[derive(Default)]
pub(super) struct VideoCache {
    windows: VecDeque<FrameWindow>,
    loading: Option<FrameRequest>,
}

impl VideoCache {
    fn window_start(index: usize) -> usize {
        index / FRAMES_PER_WINDOW * FRAMES_PER_WINDOW
    }

    fn has(&self, item_id: &str, index: usize) -> bool {
        self.windows.iter().any(|window| {
            window.request.item_id == item_id && window.request.start == Self::window_start(index)
        })
    }

    pub(super) fn frame(&self, item_id: &str, index: usize) -> Option<&Arc<RenderImage>> {
        let start = Self::window_start(index);
        self.windows
            .iter()
            .find(|window| window.request.item_id == item_id && window.request.start == start)?
            .frames
            .get(index - start)?
            .as_ref()
    }

    fn keep_item(&mut self, item_id: Option<&str>, cx: &mut App) {
        self.windows.retain(|window| {
            if item_id == Some(window.request.item_id.as_str()) {
                return true;
            }
            for image in window.frames.iter().flatten() {
                cx.drop_image(Arc::clone(image), None);
            }
            false
        });
    }

    fn request(&mut self, item: &SessionItem, index: usize, inbox: &Arc<Mutex<Vec<BgUpdate>>>) {
        if self.loading.is_some() || self.has(&item.id, index) {
            return;
        }
        let request = FrameRequest {
            item_id: item.id.clone(),
            start: Self::window_start(index),
        };
        self.loading = Some(request.clone());
        let source = item.video_frames.clone();
        let inbox = Arc::clone(inbox);
        std::thread::spawn(move || {
            let end = (request.start + FRAMES_PER_WINDOW).min(source.len());
            let frames = (request.start..end)
                .map(|index| source.decode(index))
                .collect();
            inbox
                .lock()
                .unwrap()
                .push(BgUpdate::VideoFramesReady { request, frames });
        });
    }

    pub(super) fn finish(
        &mut self,
        request: FrameRequest,
        frames: Vec<Option<Arc<RenderImage>>>,
        current_frame: Option<usize>,
        cx: &mut App,
    ) {
        if self.loading.as_ref() != Some(&request) {
            return;
        }
        self.loading = None;
        let Some(current_frame) = current_frame else {
            return;
        };
        if self.windows.len() == WINDOW_COUNT {
            let current_start = Self::window_start(current_frame);
            let keep_front = self.windows.front().is_some_and(|window| {
                window.request.item_id == request.item_id && window.request.start == current_start
            });
            if let Some(expired) = self.windows.remove(usize::from(keep_front)) {
                for image in expired.frames.into_iter().flatten() {
                    cx.drop_image(image, None);
                }
            }
        }
        self.windows.push_back(FrameWindow { request, frames });
    }
}

impl IonStudioApp {
    pub(super) fn tick_media_playback(&mut self, cx: &mut App) -> bool {
        let selected = self.session.selected().filter(|item| {
            self.page == Page::Studio
                && self.selected_kind == ModelKind::Video
                && matches!(item.artifact, WorkflowArtifact::Video { .. })
        });
        let selected_id = selected.map(|item| item.id.as_str());
        self.video_cache.keep_item(selected_id, cx);
        if !self.window_active
            || self.page != Page::Studio
            || self.selected_kind != ModelKind::Video
        {
            let changed = self.audio_playhead.take().is_some();
            self.audio_player.stop();
            return changed;
        }
        let next_playhead = selected_id.and_then(|id| self.audio_player.poll_progress(id));
        let changed = self.audio_playhead != next_playhead;
        self.audio_playhead = next_playhead;
        if self.running {
            return changed;
        }
        let Some(item) = selected else {
            return changed;
        };
        let count = item.video_frames.len();
        if count == 0 {
            return changed;
        }
        if !self.video_cache.has(&item.id, self.video_frame_idx) {
            self.video_cache
                .request(item, self.video_frame_idx, &self.inbox);
            return changed;
        }
        if !self.video_playing || count <= 1 {
            return changed;
        }
        let WorkflowArtifact::Video { fps, .. } = item.artifact else {
            return changed;
        };
        let lookahead = (self.video_frame_idx + 2) % count;
        self.video_cache.request(item, lookahead, &self.inbox);

        let next = (self.video_frame_idx + 1) % count;
        let frame_period = Duration::from_secs_f64(1.0 / f64::from(fps.max(1)));
        if self.last_frame_advance.elapsed() < frame_period || !self.video_cache.has(&item.id, next)
        {
            return changed;
        }
        self.last_frame_advance =
            (self.last_frame_advance + frame_period).max(Instant::now() - frame_period);
        self.video_frame_idx = next;
        true
    }
    pub(super) fn toggle_video_play(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected() else {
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

    pub(super) fn step_video_frame(&mut self, delta: isize, cx: &mut Context<Self>) {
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

    pub(super) fn scrub_video_frame(&mut self, frame_idx: usize, cx: &mut Context<Self>) {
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

    pub(super) fn toggle_audio_playback(&mut self, cx: &mut Context<Self>) {
        let Some(item) = self.session.selected() else {
            return;
        };
        if self.audio_player.is_playing_item(&item.id) {
            self.audio_player.stop();
            self.audio_playhead = None;
        } else if let Some(wav) = item.wav_bytes.clone() {
            if !self
                .audio_player
                .play(item.id.clone(), wav, item.audio_duration_secs)
            {
                self.error_banner = Some("Audio playback is unavailable on this host".to_owned());
            }
        }
        cx.notify();
    }
}
