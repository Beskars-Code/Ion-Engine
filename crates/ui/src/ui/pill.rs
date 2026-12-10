//! Status pills: a dot and a word, so state never rides on color alone.

use gpui::{Div, ParentElement, Rgba, SharedString, Styled, div, px};

use crate::theme;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Neutral,
    /// Work in progress.
    Info,
    Ok,
    Warn,
    Err,
}

impl Tone {
    fn mark(self) -> Rgba {
        match self {
            Self::Neutral => theme::text_muted(),
            Self::Info => theme::info(),
            Self::Ok => theme::ok(),
            Self::Warn => theme::warn(),
            Self::Err => theme::err(),
        }
    }

    fn wash(self) -> Rgba {
        match self {
            Self::Neutral => theme::input_bg(),
            Self::Info => theme::info_dim(),
            Self::Ok => theme::ok_dim(),
            Self::Warn => theme::warn_dim(),
            Self::Err => theme::err_dim(),
        }
    }
}

pub fn status_dot(tone: Tone) -> Div {
    div()
        .size(px(7.0))
        .flex_none()
        .rounded_full()
        .bg(tone.mark())
}

pub fn pill(label: impl Into<SharedString>, tone: Tone) -> Div {
    div()
        .h(px(20.0))
        .px_2()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(6.0))
        .rounded_full()
        .bg(tone.wash())
        .text_size(px(11.0))
        .text_color(theme::text_primary())
        .whitespace_nowrap()
        .child(status_dot(tone))
        .child(label.into())
}
