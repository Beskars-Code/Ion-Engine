//! Draws blocks. Each paragraph is one text element, so its styled stretches wrap as one flow.

use gpui::{
    Div, FontStyle, FontWeight, Hsla, ParentElement, Rgba, SharedString, StrikethroughStyle,
    Styled, StyledText, TextRun, TextStyle, UnderlineStyle, div, px,
};

use super::block::{Block, Group, Inline, Marks};
use crate::theme;

const CODE_TEXT_SIZE: f32 = 12.5;
const CODE_LINE_HEIGHT: f32 = 19.0;
const TABLE_TEXT_SIZE: f32 = 13.0;
const BULLET: &str = "\u{2022}";
const BULLET_WIDTH: f32 = 14.0;
const DIGIT_WIDTH: f32 = 9.0;

/// Blocks stacked top to bottom, written in `ink`.
pub(super) fn column(blocks: &[Block], ink: Rgba) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_3()
        .children(blocks.iter().map(|block| render(block, ink)))
}

fn render(block: &Block, ink: Rgba) -> Div {
    match block {
        Block::Paragraph(text) => div().child(styled(text, ink, FontWeight::NORMAL)),
        Block::Heading { level, text } => heading(*level, text),
        Block::Code { language, text } => code_block(language.as_deref(), text),
        Block::Rule => div().h(px(1.0)).bg(theme::hairline()),
        Block::Group(group) => render_group(group, ink),
    }
}

fn render_group(group: &Group, ink: Rgba) -> Div {
    match group {
        Group::List {
            first_number,
            items,
        } => list(*first_number, items, ink),
        Group::Quote(blocks) => div()
            .pl_3()
            .border_l_2()
            .border_color(theme::border())
            .child(column(blocks, theme::text_secondary())),
        Group::Table { head, rows } => table(head, rows, ink),
    }
}

fn heading(level: u8, text: &Inline) -> Div {
    let (size, line_height) = match level {
        1 => (20.0, 28.0),
        2 => (17.0, 24.0),
        _ => (15.0, 22.0),
    };
    div()
        .pt_1()
        .text_size(px(size))
        .line_height(px(line_height))
        .child(styled(text, theme::text_primary(), FontWeight::SEMIBOLD))
}

/// The header row holds the language. A per-block action, such as copy, belongs there too.
fn code_block(language: Option<&str>, text: &str) -> Div {
    let header = language.map(|language| {
        div()
            .px_3()
            .pt_2()
            .text_size(px(11.0))
            .text_color(theme::text_muted())
            .child(SharedString::from(language.to_owned()))
    });
    div()
        .flex()
        .flex_col()
        .rounded_md()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::hairline())
        .children(header)
        .child(
            div()
                .px_3()
                .py_2()
                .font_family(theme::mono_font())
                .text_size(px(CODE_TEXT_SIZE))
                .line_height(px(CODE_LINE_HEIGHT))
                .child(SharedString::from(text.replace('\t', "    "))),
        )
}

fn list(first_number: Option<u64>, items: &[Vec<Block>], ink: Rgba) -> Div {
    let last_number = first_number.unwrap_or(0) + items.len() as u64;
    let marker_width = match first_number {
        Some(_) => DIGIT_WIDTH * (last_number.to_string().len() + 1) as f32,
        None => BULLET_WIDTH,
    };
    let rows = items.iter().zip(0u64..).map(|(item, index)| {
        let marker = match first_number {
            Some(first) => format!("{}.", first + index),
            None => BULLET.to_owned(),
        };
        div()
            .flex()
            .items_start()
            .gap_2()
            .child(
                div()
                    .w(px(marker_width))
                    .flex_none()
                    .text_right()
                    .text_color(theme::text_secondary())
                    .child(marker),
            )
            .child(column(item, ink).flex_1().min_w_0().gap_1())
    });
    div().flex().flex_col().gap_1().children(rows)
}

fn table(head: &[Inline], rows: &[Vec<Inline>], ink: Rgba) -> Div {
    let body = rows.iter().map(|row| {
        table_row(row, ink, FontWeight::NORMAL)
            .border_t_1()
            .border_color(theme::hairline())
    });
    div()
        .flex()
        .flex_col()
        .rounded_md()
        .border_1()
        .border_color(theme::hairline())
        .text_size(px(TABLE_TEXT_SIZE))
        .child(table_row(head, ink, FontWeight::SEMIBOLD).bg(theme::surface()))
        .children(body)
}

fn table_row(cells: &[Inline], ink: Rgba, weight: FontWeight) -> Div {
    div().flex().children(cells.iter().map(|cell| {
        div()
            .flex_1()
            .min_w_0()
            .px_3()
            .py_2()
            .child(styled(cell, ink, weight))
    }))
}

fn styled(text: &Inline, ink: Rgba, weight: FontWeight) -> StyledText {
    let runs = text
        .spans
        .iter()
        .map(|&(len, marks)| run(len, marks, ink, weight))
        .collect();
    StyledText::new(text.text.clone()).with_runs(runs)
}

fn run(len: usize, marks: Marks, ink: Rgba, weight: FontWeight) -> TextRun {
    let mut font = TextStyle::default().font();
    font.weight = weight;
    if marks.bold {
        font.weight = FontWeight::BOLD;
    }
    if marks.italic {
        font.style = FontStyle::Italic;
    }
    if marks.code {
        font.family = theme::mono_font().into();
    }
    let color: Hsla = if marks.link {
        theme::text_primary().into()
    } else {
        ink.into()
    };
    TextRun {
        len,
        font,
        color,
        background_color: marks.code.then(|| theme::input_bg().into()),
        underline: marks.link.then(|| UnderlineStyle {
            thickness: px(1.0),
            color: Some(color),
            wavy: false,
        }),
        strikethrough: marks.strike.then(|| StrikethroughStyle {
            thickness: px(1.0),
            color: Some(color),
        }),
    }
}
