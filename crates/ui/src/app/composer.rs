//! The composer card: attached images, the prompt, and a footer with the model, the settings
//! and the run button. It is the same card in every creation view.

use std::sync::Arc;

use gpui::{
    AnyElement, Context, Div, InteractiveElement, IntoElement, MouseButton, ParentElement,
    SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, img, px,
};
use ion_model::{ModelCapability, ModelKind};

use super::IonStudioApp;
use crate::theme;
use crate::ui::{self, ButtonKind};
use crate::workflow::AttachedImage;

const CARD_RADIUS: f32 = 14.0;
const CHIP_HEIGHT: f32 = 28.0;
const RUN_HEIGHT: f32 = 30.0;
const ATTACHMENT_LABEL_CHARS: usize = 32;

impl IonStudioApp {
    /// `attachments_valid` is false while the attachments break the selected model's rules.
    pub(super) fn render_composer(
        &self,
        attachments_valid: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let edge = if self.prompt_input.read(cx).is_focused(window) {
            theme::border_strong()
        } else {
            theme::border()
        };
        let can_run = attachments_valid && self.can_submit(cx);
        div()
            .flex()
            .flex_col()
            .rounded(px(CARD_RADIUS))
            .bg(theme::surface())
            .border_1()
            .border_color(edge)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| {
                    this.show_model_menu = false;
                    this.focus_prompt(window, cx);
                    cx.stop_propagation();
                }),
            )
            .children(self.show_settings.then(|| self.render_settings(cx)))
            .children(self.render_attachments(cx))
            .children(
                (!self.using_mesh_views()).then(|| div().px_4().pt_3().child(self.prompt_input.clone())),
            )
            .child(self.render_composer_footer(can_run, window, cx))
    }

    fn render_attachments(&self, cx: &mut Context<Self>) -> Option<Div> {
        let attached = &self.draft().attached;
        if attached.is_empty() {
            return None;
        }
        let mut row = div()
            .px_3()
            .pt_3()
            .flex()
            .items_center()
            .gap_2()
            .flex_wrap();
        for (index, attachment) in attached.iter().enumerate() {
            let remove = ui::button(
                SharedString::from(format!("att-rm-{index}")),
                "Remove",
                ButtonKind::Ghost,
            )
            .on_click(cx.listener(move |this, _, window, cx| {
                let list = &mut this.draft_mut().attached;
                if index < list.len() {
                    list.remove(index);
                    if list.is_empty() && this.selected_kind == ModelKind::Mesh {
                        this.focus_prompt(window, cx);
                    }
                    cx.notify();
                }
            }));
            row = row.child(attachment_chip(self.attachment_role(index), attachment).child(remove));
        }
        Some(row)
    }

    /// What a video model does with the attachment at `index`. Other models have no roles.
    fn attachment_role(&self, index: usize) -> Option<&'static str> {
        if self.selected_kind != ModelKind::Video {
            return None;
        }
        let supports_last = self.selected_has_capability(ModelCapability::FirstLastFrame);
        Some(match index {
            0 => "First frame",
            1 if supports_last => "Last frame",
            _ => "Reference",
        })
    }

    fn render_composer_footer(
        &self,
        can_run: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut options = div().flex_1().min_w_0().flex().items_center().gap_1();
        if self.selected_supports_inputs() {
            options = options.child(
                ui::button("attach-img-btn", "Attach", ButtonKind::Ghost)
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.attach_image_dialog(cx);
                        if this.using_mesh_views() {
                            window.focus(&this.focus_handle);
                        }
                    })),
            );
        }
        div()
            .p_2()
            .flex()
            .items_center()
            .gap_2()
            .child(
                options
                    .child(self.render_model_picker(window, cx))
                    .child(self.render_settings_chip(cx)),
            )
            .child(self.render_run_button(can_run, cx))
    }

    fn render_run_button(&self, can_run: bool, cx: &mut Context<Self>) -> AnyElement {
        let can_stop = self.running
            && !self.switching
            && (self.active_job_id.is_some() || self.run_kind == ModelKind::Text);
        let label = self.run_label(can_stop);
        if !can_stop && !can_run {
            return run_sized(ui::inert_button(label, ButtonKind::Primary)).into_any_element();
        }
        let kind = if can_stop {
            ButtonKind::Secondary
        } else {
            ButtonKind::Primary
        };
        run_sized(ui::button("run-btn", label, kind))
            .on_click(cx.listener(move |this, _, _, cx| {
                if can_stop {
                    this.cancel_active_job(cx);
                } else {
                    this.submit_prompt(cx);
                }
            }))
            .into_any_element()
    }

    fn run_label(&self, can_stop: bool) -> &'static str {
        if can_stop {
            return "Stop";
        }
        if self.switching {
            return "Loading...";
        }
        if self.running {
            return "Working...";
        }
        idle_run_label(self.selected_kind, !self.draft().attached.is_empty())
    }
}

/// A quiet control in the composer's footer. Open is raised and neutral.
pub(super) fn footer_chip(id: &'static str, open: bool) -> Stateful<Div> {
    let chip = div()
        .id(id)
        .h(px(CHIP_HEIGHT))
        .px_2()
        .flex()
        .items_center()
        .gap_2()
        .rounded_md()
        .text_size(px(12.0))
        .cursor_pointer();
    if open {
        return chip
            .bg(theme::surface_elevated())
            .text_color(theme::text_primary());
    }
    chip.text_color(theme::text_secondary()).hover(|style| {
        style
            .bg(theme::surface_elevated())
            .text_color(theme::text_primary())
    })
}

fn idle_run_label(kind: ModelKind, has_inputs: bool) -> &'static str {
    match (kind, has_inputs) {
        (ModelKind::Text, _) => "Send",
        (ModelKind::Image, true) => "Edit image",
        (ModelKind::Video, true) => "Animate",
        (ModelKind::Mesh, true) => "Reconstruct",
        (ModelKind::Image | ModelKind::Video | ModelKind::Mesh, _) => "Generate",
    }
}

/// The run button is the composer's largest control, so the main action stands out.
fn run_sized<E: Styled>(button: E) -> E {
    button.h(px(RUN_HEIGHT)).px_4().text_size(px(13.0))
}

fn attachment_chip(role: Option<&'static str>, attachment: &AttachedImage) -> Div {
    div()
        .h(px(CHIP_HEIGHT))
        .pl_2()
        .flex()
        .flex_none()
        .items_center()
        .gap_2()
        .rounded_md()
        .bg(theme::input_bg())
        .border_1()
        .border_color(theme::border())
        .children(
            attachment
                .preview
                .as_ref()
                .map(|thumb| img(Arc::clone(thumb)).size(px(18.0)).rounded_sm()),
        )
        .children(role.map(ui::field_label))
        .child(
            div()
                .text_size(px(12.0))
                .whitespace_nowrap()
                .child(truncate_chars(&attachment.label, ATTACHMENT_LABEL_CHARS)),
        )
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
