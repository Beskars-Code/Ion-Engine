mod block;
mod parse;
mod render;

use gpui::{Div, Styled, px};

use crate::theme;

const TEXT_SIZE: f32 = 14.0;
const LINE_HEIGHT: f32 = 22.0;

pub struct Markdown(Vec<block::Block>);

impl Markdown {
    pub fn new(source: &str) -> Self {
        Self(parse::parse(source))
    }

    pub fn render(&self) -> Div {
        render::column(&self.0, theme::text_primary())
            .text_size(px(TEXT_SIZE))
            .line_height(px(LINE_HEIGHT))
    }
}
