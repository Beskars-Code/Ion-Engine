//! The small caret that marks a control as opening something: down when closed, up when open.

use gpui::{Bounds, Hsla, IntoElement, PathBuilder, Pixels, Styled, Window, canvas, point, px};

use crate::theme;

const WIDTH: f32 = 8.0;
const HEIGHT: f32 = 4.0;

pub fn caret() -> impl IntoElement {
    drawn(false)
}

/// The caret of a control whose content is open.
pub fn caret_up() -> impl IntoElement {
    drawn(true)
}

fn drawn(up: bool) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| paint(bounds, up, window),
    )
    .w(px(WIDTH))
    .h(px(HEIGHT))
    .flex_none()
}

fn paint(bounds: Bounds<Pixels>, up: bool, window: &mut Window) {
    let (ends, tip) = if up {
        (bounds.bottom(), bounds.top())
    } else {
        (bounds.top(), bounds.bottom())
    };
    let mut stroke = PathBuilder::stroke(px(1.5));
    stroke.move_to(point(bounds.left(), ends));
    stroke.line_to(point(bounds.center().x, tip));
    stroke.line_to(point(bounds.right(), ends));
    let Ok(path) = stroke.build() else {
        return;
    };
    let ink: Hsla = theme::text_secondary().into();
    window.paint_path(path, ink);
}
