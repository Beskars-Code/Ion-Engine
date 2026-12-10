//! Word-sized trend line for stat tiles: neutral ink, with the live value marked in the accent.

use gpui::{
    BorderStyle, Bounds, Hsla, IntoElement, PathBuilder, Pixels, Point, Styled, Window, canvas,
    point, px, quad, size,
};

use crate::telemetry::Point as Sample;
use crate::theme;

const LINE_WIDTH: f32 = 1.5;
const DOT_DIAMETER: f32 = 5.0;
/// Room left around the plot so the end dot is never clipped.
const INSET: f32 = 3.0;

/// Draws `points` over `span_secs` on a zero-based scale that ends at `ceiling`.
pub fn sparkline(points: Vec<Sample>, span_secs: f32, ceiling: f32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| paint(&points, span_secs, ceiling, bounds, window),
    )
    .size_full()
}

fn paint(
    points: &[Sample],
    span_secs: f32,
    ceiling: f32,
    bounds: Bounds<Pixels>,
    window: &mut Window,
) {
    let width = bounds.size.width - px(2.0 * INSET);
    let height = bounds.size.height - px(2.0 * INSET);
    let place = |sample: &Sample| -> Point<Pixels> {
        let elapsed = (sample.age_secs / span_secs).clamp(0.0, 1.0);
        let level = (sample.value / ceiling.max(f32::MIN_POSITIVE)).clamp(0.0, 1.0);
        point(
            bounds.origin.x + px(INSET) + width * (1.0 - elapsed),
            bounds.origin.y + px(INSET) + height * (1.0 - level),
        )
    };
    let Some((first, rest)) = points.split_first() else {
        return;
    };
    let mut builder = PathBuilder::stroke(px(LINE_WIDTH));
    builder.move_to(place(first));
    for sample in rest {
        builder.line_to(place(sample));
    }
    if !rest.is_empty()
        && let Ok(path) = builder.build()
    {
        let ink: Hsla = theme::bar_idle().into();
        window.paint_path(path, ink);
    }
    let newest = rest.last().unwrap_or(first);
    let dot = Bounds::centered_at(place(newest), size(px(DOT_DIAMETER), px(DOT_DIAMETER)));
    window.paint_quad(quad(
        dot,
        DOT_DIAMETER / 2.0,
        theme::accent(),
        0.0,
        theme::accent(),
        BorderStyle::default(),
    ));
}
