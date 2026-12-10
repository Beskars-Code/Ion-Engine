//! Renders markdown, such as a model's reply, as native elements.

mod block;
mod parse;
mod render;

use gpui::{Div, Styled, px};

use crate::theme;

const TEXT_SIZE: f32 = 14.0;
const LINE_HEIGHT: f32 = 22.0;

/// A column of the blocks in `source`. It takes its parent's width.
pub fn markdown(source: &str) -> Div {
    render::column(&parse::parse(source), theme::text_primary())
        .text_size(px(TEXT_SIZE))
        .line_height(px(LINE_HEIGHT))
}
