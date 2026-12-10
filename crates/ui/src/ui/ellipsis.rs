//! One line of text that ends in an ellipsis when it does not fit.
//!
//! GPUI's own `truncate()` keeps a text's first measurement, and layout often takes that
//! before the width is known, so the text is clipped instead of shortened. This element
//! shortens at paint time, when the width is certain.

use gpui::{
    App, Bounds, Div, ParentElement, Pixels, SharedString, Styled, TextAlign, Window, canvas, div,
    point, px,
};

const ELLIPSIS: &str = "\u{2026}";
/// An invisible character that gives the line its height in the inherited font.
const STRUT: &str = "\u{a0}";

/// Fills its parent's width. Font, size, color and alignment come from the text style around it.
pub fn ellipsized(text: impl Into<SharedString>) -> Div {
    let mut text: SharedString = text.into();
    if text.contains('\n') {
        text = text.replace(['\r', '\n'], " ").into();
    }
    div().relative().w_full().child(STRUT).child(
        canvas(
            |_, _, _| (),
            move |bounds, (), window, cx| paint(&text, bounds, window, cx),
        )
        .absolute()
        .top_0()
        .left_0()
        .size_full(),
    )
}

fn paint(text: &SharedString, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
    let style = window.text_style();
    let font_size = style.font_size.to_pixels(window.rem_size());
    let mut runs = vec![style.to_run(text.len())];
    let shown = cx
        .text_system()
        .line_wrapper(style.font(), font_size)
        .truncate_line(text.clone(), bounds.size.width, ELLIPSIS, &mut runs);
    let line = window
        .text_system()
        .shape_line(shown, font_size, &runs, None);
    let slack = (bounds.size.width - line.width).max(px(0.0));
    let indent = match style.text_align {
        TextAlign::Left => px(0.0),
        TextAlign::Center => slack / 2.0,
        TextAlign::Right => slack,
    };
    let origin = point(bounds.left() + indent, bounds.top());
    let line_height = style.line_height_in_pixels(window.rem_size());
    // A glyph that fails to rasterize leaves a gap; there is nothing better to draw.
    let _ = line.paint(origin, line_height, window, cx);
}
