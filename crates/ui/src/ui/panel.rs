//! Card surface and the two text roles used inside it.

use gpui::{Div, FontWeight, IntoElement, ParentElement, SharedString, Styled, div, px};

use crate::theme;

/// A bordered card on the page background.
pub fn panel() -> Div {
    div()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .rounded_lg()
}

pub fn panel_title(title: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(13.0))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme::text_primary())
        .child(title.into())
}

/// The name of a reading.
pub fn field_label(label: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(11.0))
        .text_color(theme::text_secondary())
        .whitespace_nowrap()
        .child(label.into())
}

/// A reading, in the monospace face so digits line up down a column.
pub fn value_text(value: impl IntoElement) -> Div {
    div()
        .font_family(theme::mono_font())
        .text_size(px(12.0))
        .text_color(theme::text_primary())
        .child(value)
}
