use std::time::Instant;

use gpui::{Context, Window};
use ion_model::ModelKind;

use super::{IonStudioApp, Page, media_kind};
use crate::workflow::SessionItem;

impl IonStudioApp {
    pub(super) fn stage_item(&self) -> Option<&SessionItem> {
        self.session
            .selected()
            .filter(|item| media_kind(&item.artifact) == Some(self.selected_kind))
    }

    pub(super) fn shown_item_id(&self) -> Option<&str> {
        if self.page != Page::Studio {
            return None;
        }
        self.stage_item().map(|item| item.id.as_str())
    }

    pub(super) fn show_session_item(&mut self, index: Option<usize>) {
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

    pub(super) fn keep_selection_in_view(&mut self) {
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

    pub(super) fn select_session_item(
        &mut self,
        index: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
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
}
