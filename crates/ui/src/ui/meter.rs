//! A ratio against its limit. The fill is neutral until the ratio needs attention.

use gpui::{Div, IntoElement, ParentElement, Rgba, SharedString, Styled, div, px, relative};

use super::panel::{field_label, value_text};
use crate::theme;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Normal,
    Warning,
    Critical,
}

impl Severity {
    /// Grades `fraction` against the levels where it starts to matter.
    pub fn of(fraction: f32, warning_at: f32, critical_at: f32) -> Self {
        if fraction >= critical_at {
            return Self::Critical;
        }
        if fraction >= warning_at {
            return Self::Warning;
        }
        Self::Normal
    }

    fn fill(self) -> Rgba {
        match self {
            Self::Normal => theme::neutral(),
            Self::Warning => theme::warn(),
            Self::Critical => theme::err(),
        }
    }

    fn track(self) -> Rgba {
        match self {
            Self::Normal => theme::track(),
            Self::Warning => theme::warn_dim(),
            Self::Critical => theme::err_dim(),
        }
    }
}

pub fn meter(fraction: f32, severity: Severity) -> Div {
    div()
        .w_full()
        .h(px(4.0))
        .rounded_full()
        .bg(severity.track())
        .overflow_hidden()
        .child(
            div()
                .h_full()
                .w(relative(fraction.clamp(0.0, 1.0)))
                .rounded_full()
                .bg(severity.fill()),
        )
}

/// A meter with the reading's name and value above it.
pub fn gauge(
    label: impl Into<SharedString>,
    value: impl IntoElement,
    fraction: f32,
    severity: Severity,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(6.0))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .child(field_label(label))
                .child(value_text(value)),
        )
        .child(meter(fraction, severity))
}
