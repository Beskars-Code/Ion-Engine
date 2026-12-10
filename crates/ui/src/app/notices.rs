//! The error banner and the passing note, shown on every page.

use gpui::{
    Context, Div, ParentElement, SharedString, StatefulInteractiveElement, Styled, div, px,
};

use super::IonStudioApp;
use crate::theme;
use crate::ui::{self, ButtonKind, Tone};

impl IonStudioApp {
    /// `blocker` is a problem the current screen cannot dismiss, such as a bad attachment.
    /// It shows only when there is no error of the app's own.
    pub(super) fn render_notices(
        &self,
        blocker: Option<&str>,
        cx: &mut Context<Self>,
    ) -> Option<Div> {
        let error = match (&self.error_banner, blocker) {
            (Some(message), _) => Some(notice(Tone::Err, message.clone()).child(
                ui::button("dismiss-error", "Dismiss", ButtonKind::Ghost).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.error_banner = None;
                        cx.notify();
                    },
                )),
            )),
            (None, Some(blocker)) => Some(notice(Tone::Err, blocker.to_owned())),
            (None, None) => None,
        };
        let note = self.saved_note.as_ref().map(|note| {
            notice(Tone::Ok, note.clone()).child(
                ui::button("dismiss-note", "Dismiss", ButtonKind::Ghost).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.saved_note = None;
                        this.saved_note_at = None;
                        cx.notify();
                    },
                )),
            )
        });
        if error.is_none() && note.is_none() {
            return None;
        }
        Some(
            div()
                .flex()
                .flex_col()
                .gap_2()
                .children(error)
                .children(note),
        )
    }
}

fn notice(tone: Tone, message: impl Into<SharedString>) -> Div {
    let (wash, edge) = match tone {
        Tone::Err => (theme::err_dim(), theme::err()),
        _ => (theme::ok_dim(), theme::ok()),
    };
    div()
        .min_h(px(36.0))
        .pl_3()
        .pr_1()
        .flex()
        .items_center()
        .gap_2()
        .rounded_md()
        .bg(wash)
        .border_1()
        .border_color(edge)
        .text_size(px(12.0))
        .child(ui::status_dot(tone))
        .child(div().flex_1().min_w_0().py_2().child(message.into()))
}
