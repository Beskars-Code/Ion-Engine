//! The app's buttons: one red primary action per screen, quiet buttons for everything else.

use gpui::{
    Div, ElementId, FontWeight, InteractiveElement, ParentElement, SharedString, Stateful, Styled,
    div, px,
};

use crate::theme;

const HEIGHT: f32 = 28.0;
const INERT_OPACITY: f32 = 0.45;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ButtonKind {
    /// The screen's main action, in brand red.
    Primary,
    /// Any other action.
    Secondary,
    /// A low-emphasis action inside dense rows.
    Ghost,
}

fn frame() -> Div {
    div()
        .h(px(HEIGHT))
        .px_3()
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .gap_2()
        .rounded_md()
        .text_size(px(12.0))
        .whitespace_nowrap()
}

fn dressed(kind: ButtonKind) -> Div {
    match kind {
        ButtonKind::Primary => frame()
            .bg(theme::accent())
            .text_color(theme::accent_ink())
            .font_weight(FontWeight::MEDIUM),
        ButtonKind::Secondary => frame()
            .bg(theme::input_bg())
            .border_1()
            .border_color(theme::border())
            .text_color(theme::text_primary()),
        ButtonKind::Ghost => frame().text_color(theme::text_secondary()),
    }
}

/// A clickable button. Attach `on_click` at the call site.
pub fn button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    kind: ButtonKind,
) -> Stateful<Div> {
    let button = dressed(kind).id(id).cursor_pointer().child(label.into());
    match kind {
        ButtonKind::Primary => button.hover(|style| style.bg(theme::accent_text())),
        ButtonKind::Secondary => button.hover(|style| {
            style
                .bg(theme::surface_elevated())
                .border_color(theme::border_strong())
        }),
        ButtonKind::Ghost => button.hover(|style| {
            style
                .bg(theme::surface_elevated())
                .text_color(theme::text_primary())
        }),
    }
}

/// The same button when its action is not available right now.
pub fn inert_button(label: impl Into<SharedString>, kind: ButtonKind) -> Div {
    dressed(kind).opacity(INERT_OPACITY).child(label.into())
}
