//! The left column: where to go, what this session made, and the machine's state.

use std::sync::Arc;

use gpui::{
    App, Context, Div, FontWeight, InteractiveElement, ParentElement, SharedString, Stateful,
    StatefulInteractiveElement, Styled, div, img, px,
};
use ion_engine::WorkflowArtifact;
use ion_model::ModelKind;

use super::{IonStudioApp, Page, VIEWS};
use crate::monitor::brief;
use crate::theme;
use crate::ui::{self, ButtonKind, Tone};
use crate::workflow::SessionItem;

const WIDTH: f32 = 264.0;
const NAV_ROW_HEIGHT: f32 = 32.0;
const THUMB: f32 = 36.0;
const UNAVAILABLE_OPACITY: f32 = 0.45;

enum NavState {
    Selected,
    Available,
    /// No model on the server can serve this view.
    Unavailable,
}

impl IonStudioApp {
    pub(super) fn render_sidebar(&self, cx: &mut Context<Self>) -> Div {
        div()
            .w(px(WIDTH))
            .flex_none()
            .flex()
            .flex_col()
            .bg(theme::chrome())
            .border_r_1()
            .border_color(theme::hairline())
            .child(
                div()
                    .p_3()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .child(brand())
                    .child(self.new_chat_button(cx))
                    .child(self.navigation(cx)),
            )
            .child(self.history_section(cx))
            .child(self.hardware_section(cx))
    }

    fn new_chat_button(&self, cx: &mut Context<Self>) -> Div {
        if !self.can_start_chat() {
            return ui::inert_button("New chat", ButtonKind::Secondary);
        }
        div().flex().flex_col().child(
            ui::button("new-chat", "New chat", ButtonKind::Secondary)
                .on_click(cx.listener(|this, _, window, cx| this.new_chat(window, cx))),
        )
    }

    /// Chat, Image, Video and 3D open a creation view. Opening one never loads a model.
    fn navigation(&self, cx: &mut Context<Self>) -> Div {
        let mut nav = div().flex().flex_col().gap(px(2.0));
        for (kind, label) in VIEWS {
            nav = nav.child(self.view_row(kind, label, cx));
        }
        let monitor = if self.page == Page::Monitor {
            NavState::Selected
        } else {
            NavState::Available
        };
        nav.child(
            nav_row("Monitor", monitor)
                .mt_2()
                .on_click(cx.listener(|this, _, window, cx| this.open_monitor(window, cx))),
        )
    }

    fn view_row(
        &self,
        kind: ModelKind,
        label: &'static str,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let resident = self.connected && self.resident_kind(cx) == Some(kind);
        let dot = resident.then(|| ui::status_dot(Tone::Ok));
        if self.selected_kind != kind && self.first_model_of_kind(kind).is_none() {
            return nav_row(label, NavState::Unavailable).children(dot);
        }
        let state = if self.page == Page::Studio && self.selected_kind == kind {
            NavState::Selected
        } else {
            NavState::Available
        };
        // The open view's row stays live: a click on it returns the focus to the prompt.
        nav_row(label, state)
            .children(dot)
            .on_click(cx.listener(move |this, _, window, cx| {
                this.open_creation_view(kind, window, cx);
            }))
    }

    /// The images, clips and meshes this session made, newest first. Replies live in the chat thread.
    fn history_section(&self, cx: &mut Context<Self>) -> Div {
        let shown = self.shown_item_id();
        let mut list = div()
            .id("session-history")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(2.0));
        let mut count = 0;
        for (index, item) in self.session.items.iter().enumerate().rev() {
            let Some(facts) = media_facts(item) else {
                continue;
            };
            count += 1;
            let selected = shown == Some(item.id.as_str());
            list = list.child(
                history_entry(index, item, facts, selected).on_click(cx.listener(
                    move |this, _, window, cx| {
                        this.select_session_item(index, window, cx);
                    },
                )),
            );
        }
        div()
            .flex_1()
            .min_h_0()
            .px_3()
            .pb_3()
            .flex()
            .flex_col()
            .gap_2()
            .child(heading("History", Some(ui::field_label(count.to_string()))))
            .child(list)
    }

    fn hardware_section(&self, cx: &App) -> Div {
        let telemetry = self.telemetry.read(cx);
        div()
            .flex_none()
            .p_3()
            .flex()
            .flex_col()
            .gap_3()
            .border_t_1()
            .border_color(theme::hairline())
            .child(heading(
                "Hardware",
                brief::gpu_name(telemetry).map(ui::field_label),
            ))
            .child(brief::gauges(telemetry))
            .child(div().flex().child(self.server_pill()))
    }

    /// Which server this window talks to, and whether it answers.
    fn server_pill(&self) -> Div {
        let address = self.client.base_url().trim_start_matches("http://");
        if self.connected {
            return ui::pill(address.to_owned(), Tone::Ok);
        }
        if self.is_booting() {
            return ui::pill(format!("{address} starting"), Tone::Info);
        }
        ui::pill(format!("{address} unreachable"), Tone::Err)
    }
}

fn brand() -> Div {
    div()
        .h(px(28.0))
        .flex()
        .flex_none()
        .items_center()
        .gap_2()
        .child(div().size(px(12.0)).rounded_sm().bg(theme::accent()))
        .child(
            div()
                .text_size(px(14.0))
                .font_weight(FontWeight::SEMIBOLD)
                .child("Ion"),
        )
}

fn nav_row(label: &'static str, state: NavState) -> Stateful<Div> {
    let row = div()
        .id(label)
        .h(px(NAV_ROW_HEIGHT))
        .flex_none()
        .px_2()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .rounded_md()
        .text_size(px(13.0))
        .child(label);
    match state {
        NavState::Selected => row
            .bg(theme::surface_elevated())
            .text_color(theme::text_primary()),
        NavState::Available => row
            .text_color(theme::text_secondary())
            .cursor_pointer()
            .hover(|style| {
                style
                    .bg(theme::input_bg())
                    .text_color(theme::text_primary())
            }),
        NavState::Unavailable => row
            .text_color(theme::text_secondary())
            .opacity(UNAVAILABLE_OPACITY),
    }
}

fn heading(title: &'static str, aside: Option<Div>) -> Div {
    div()
        .h(px(20.0))
        .flex_none()
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .child(ui::panel_title(title))
        .children(aside)
}

/// An image's, clip's or mesh's size and the results it was made from. Other artifacts are not
/// history entries.
fn media_facts(item: &SessionItem) -> Option<String> {
    let size = match &item.artifact {
        WorkflowArtifact::Image { width, height, .. } => format!("{width}x{height}"),
        WorkflowArtifact::Video {
            width,
            height,
            frames,
            ..
        } => format!("{width}x{height}  {frames}f"),
        WorkflowArtifact::Mesh { faces, .. } => format!("{faces} faces"),
        WorkflowArtifact::Text { .. } | WorkflowArtifact::Audio { .. } => return None,
    };
    if item.parent_ids.is_empty() {
        return Some(size);
    }
    Some(format!("{size}  from {}", item.parent_ids.join(", ")))
}

fn history_entry(index: usize, item: &SessionItem, facts: String, selected: bool) -> Stateful<Div> {
    let entry = div()
        .id(SharedString::from(format!("history-{index}")))
        .p(px(6.0))
        .flex()
        .flex_none()
        .items_center()
        .gap_2()
        .rounded_md()
        .cursor_pointer()
        .child(thumbnail(item))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(ui::ellipsized(item.title()).text_size(px(12.0)))
                .child(
                    ui::ellipsized(facts)
                        .font_family(theme::mono_font())
                        .text_size(px(11.0))
                        .text_color(theme::text_muted()),
                ),
        );
    if selected {
        return entry.bg(theme::surface_elevated());
    }
    entry.hover(|style| style.bg(theme::input_bg()))
}

fn thumbnail(item: &SessionItem) -> Div {
    let frame = div()
        .size(px(THUMB))
        .flex_none()
        .rounded_sm()
        .overflow_hidden()
        .bg(theme::canvas())
        .border_1()
        .border_color(theme::border());
    let Some(preview) = &item.preview_image else {
        return frame;
    };
    frame.child(img(Arc::clone(preview)).size(px(THUMB)))
}
