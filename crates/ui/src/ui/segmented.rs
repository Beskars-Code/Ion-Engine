//! A row of mutually exclusive choices: page tabs, mode tabs, chart ranges.

use gpui::{
    Div, ElementId, InteractiveElement, ParentElement, SharedString, Stateful, Styled, div, px,
};

use crate::theme;

/// The well the segments sit in.
pub fn segmented() -> Div {
    div()
        .h(px(30.0))
        .p(px(2.0))
        .flex()
        .flex_none()
        .items_center()
        .gap(px(2.0))
        .rounded_md()
        .bg(theme::canvas())
        .border_1()
        .border_color(theme::border())
}

/// One choice. The selected one is raised; the rest stay quiet until hovered.
pub fn segment(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
) -> Stateful<Div> {
    let segment = div()
        .id(id)
        .h_full()
        .px_3()
        .flex()
        .items_center()
        .gap(px(6.0))
        .rounded_sm()
        .text_size(px(12.0))
        .whitespace_nowrap()
        .cursor_pointer()
        .child(label.into());
    if selected {
        return segment
            .bg(theme::surface_elevated())
            .text_color(theme::text_primary());
    }
    segment
        .text_color(theme::text_secondary())
        .hover(|style| style.text_color(theme::text_primary()))
}
