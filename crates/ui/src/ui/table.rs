//! Fixed-column tables: a header and rows that share one column layout.

use gpui::{
    AnyElement, Div, InteractiveElement, ParentElement, Stateful, StatefulInteractiveElement,
    Styled, div, px,
};

use crate::theme;

const ROW_HEIGHT: f32 = 36.0;
const HEADER_HEIGHT: f32 = 30.0;
const ROW_PADDING: f32 = 12.0;
const COLUMN_GAP: f32 = 12.0;
/// The leftover-width column never gets narrower than this: the table scrolls instead.
const FILL_MIN_WIDTH: f32 = 172.0;

#[derive(Clone, Copy)]
pub struct Column {
    pub title: &'static str,
    /// Fixed width in pixels, or `None` to share the leftover width.
    pub width: Option<f32>,
    pub numeric: bool,
}

impl Column {
    pub const fn fill(title: &'static str) -> Self {
        Self {
            title,
            width: None,
            numeric: false,
        }
    }

    pub const fn text(title: &'static str, width: f32) -> Self {
        Self {
            title,
            width: Some(width),
            numeric: false,
        }
    }

    /// A right-aligned column of numbers.
    pub const fn number(title: &'static str, width: f32) -> Self {
        Self {
            title,
            width: Some(width),
            numeric: true,
        }
    }

    fn cell(self) -> Div {
        let cell = div().flex().items_center().min_w_0().overflow_hidden();
        let cell = match self.width {
            Some(width) => cell.w(px(width)).flex_none(),
            None => cell.flex_1(),
        };
        if self.numeric {
            return cell.justify_end();
        }
        cell
    }
}

/// A header and its rows. Once the columns no longer fit, they scroll sideways together
/// (a sideways wheel, or Shift and the wheel) while the plain wheel keeps scrolling the page.
pub fn table(
    id: &'static str,
    columns: &[Column],
    rows: impl IntoIterator<Item = Vec<AnyElement>>,
) -> Stateful<Div> {
    let mut content = div()
        .min_w(px(min_width(columns)))
        .flex()
        .flex_col()
        .child(table_header(columns));
    for cells in rows {
        content = content.child(table_row(columns, cells));
    }
    let mut frame = div().id(id).overflow_x_scroll();
    frame.style().restrict_scroll_to_axis = Some(true);
    frame.child(content)
}

fn min_width(columns: &[Column]) -> f32 {
    let widths: f32 = columns
        .iter()
        .map(|column| column.width.unwrap_or(FILL_MIN_WIDTH))
        .sum();
    let gaps = COLUMN_GAP * columns.len().saturating_sub(1) as f32;
    widths + gaps + 2.0 * ROW_PADDING
}

fn row_frame(min_height: f32) -> Div {
    div()
        .min_h(px(min_height))
        .px(px(ROW_PADDING))
        .flex()
        .items_center()
        .gap(px(COLUMN_GAP))
}

fn table_header(columns: &[Column]) -> Div {
    let mut header = row_frame(HEADER_HEIGHT)
        .text_size(px(11.0))
        .text_color(theme::text_secondary());
    for column in columns {
        header = header.child(column.cell().child(column.title));
    }
    header
}

/// One row. `cells` pair up with `columns` in order.
fn table_row(columns: &[Column], cells: Vec<AnyElement>) -> Div {
    let mut row = row_frame(ROW_HEIGHT)
        .border_t_1()
        .border_color(theme::hairline())
        .text_size(px(12.0));
    for (column, cell) in columns.iter().zip(cells) {
        row = row.child(column.cell().child(cell));
    }
    row
}
