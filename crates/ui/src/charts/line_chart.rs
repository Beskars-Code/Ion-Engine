//! Time-series line chart: zero-based scale, hairline grid, 2px lines, live end dots,
//! and a crosshair readout that lists every series at the hovered moment.

use gpui::{
    App, BorderStyle, Bounds, DispatchPhase, Font, Hsla, IntoElement, MouseMoveEvent,
    ParentElement, Path, PathBuilder, Pixels, Point, Rgba, ShapedLine, SharedString, Styled,
    TextRun, Window, canvas, div, fill, font, point, px, quad, size,
};

use super::scale::{Ceiling, INTERVALS, Unit, tick_label};
use crate::telemetry::Point as Sample;
use crate::theme;

const AXIS_WIDTH: f32 = 36.0;
const TICK_TEXT: f32 = 10.0;
const TICK_LINE: f32 = 12.0;
const LINE_WIDTH: f32 = 2.0;
const DOT_DIAMETER: f32 = 8.0;
const DOT_RING: f32 = 2.0;
const AREA_OPACITY: f32 = 0.10;
/// Samples further apart than this are not joined: the server was unreachable in between.
const GAP_SECS: f32 = 3.5;
/// A series counts as live while its newest sample is this recent.
const LIVE_SECS: f32 = 3.5;
const READOUT_TEXT: f32 = 11.0;
const READOUT_ROW: f32 = 16.0;
const READOUT_PAD: f32 = 8.0;
const READOUT_KEY: f32 = 10.0;
const READOUT_OFFSET: f32 = 12.0;

pub struct Series {
    pub label: &'static str,
    pub color: Rgba,
    pub points: Vec<Sample>,
}

pub struct LineChart {
    pub series: Vec<Series>,
    /// Width of the time window, ending now.
    pub span_secs: f32,
    pub ceiling: Ceiling,
    pub unit: Unit,
    /// A fixed level drawn as a neutral line, such as installed capacity.
    pub reference: Option<(&'static str, f32)>,
    pub height: f32,
}

/// Renders the chart with its axes, and a legend when more than one mark needs naming.
pub fn line_chart(chart: LineChart) -> impl IntoElement {
    let reference_level = chart.reference.map_or(0.0, |(_, level)| level);
    let ceiling = chart.ceiling.resolve(chart.data_max().max(reference_level));
    let legend = chart.legend();
    let height = chart.height;
    let span_secs = chart.span_secs;
    let plot = Plot {
        series: chart.series,
        span_secs,
        ceiling,
        unit: chart.unit,
        reference: chart.reference.map(|(_, level)| level),
    };

    div()
        .flex()
        .flex_col()
        .gap_1()
        .children(legend)
        .child(
            div().flex().child(y_axis(ceiling, height)).child(
                div().flex_1().min_w_0().py(px(TICK_LINE / 2.0)).child(
                    div().relative().w_full().h(px(height)).child(
                        canvas(
                            |_, _, _| (),
                            move |bounds, (), window, cx| plot.paint(bounds, window, cx),
                        )
                        .absolute()
                        .size_full(),
                    ),
                ),
            ),
        )
        .child(x_axis(span_secs))
}

impl LineChart {
    fn data_max(&self) -> f32 {
        self.series
            .iter()
            .flat_map(|series| series.points.iter())
            .map(|sample| sample.value)
            .fold(0.0, f32::max)
    }

    fn legend(&self) -> Option<impl IntoElement + use<>> {
        let marks = self.series.len() + usize::from(self.reference.is_some());
        if marks < 2 {
            return None;
        }
        let mut row = div().flex().flex_wrap().items_center().gap_4().pb_1();
        for series in &self.series {
            let latest = series.points.last().map(|sample| sample.value);
            row = row.child(legend_entry(series.label, series.color, latest, self.unit));
        }
        if let Some((label, level)) = self.reference {
            row = row.child(legend_entry(
                label,
                theme::bar_idle(),
                Some(level),
                self.unit,
            ));
        }
        Some(row)
    }
}

fn legend_entry(
    label: &'static str,
    color: Rgba,
    value: Option<f32>,
    unit: Unit,
) -> impl IntoElement {
    let value = value.map_or_else(|| "n/a".to_owned(), |value| unit.reading(value));
    div()
        .flex()
        .items_center()
        .gap(px(6.0))
        .text_size(px(11.0))
        .child(div().w(px(12.0)).h(px(LINE_WIDTH)).rounded_full().bg(color))
        .child(div().text_color(theme::text_secondary()).child(label))
        .child(
            div()
                .font_family(theme::mono_font())
                .text_color(theme::text_primary())
                .child(value),
        )
}

fn y_axis(ceiling: f32, height: f32) -> impl IntoElement {
    let mut axis = div()
        .w(px(AXIS_WIDTH))
        .h(px(height + TICK_LINE))
        .pr_2()
        .flex()
        .flex_col()
        .justify_between()
        .items_end()
        .font_family(theme::mono_font())
        .text_size(px(TICK_TEXT))
        .line_height(px(TICK_LINE))
        .text_color(theme::text_muted());
    for tick in (0..=INTERVALS).rev() {
        let value = ceiling * tick as f32 / INTERVALS as f32;
        axis = axis.child(tick_label(value, ceiling));
    }
    axis
}

fn x_axis(span_secs: f32) -> impl IntoElement {
    div()
        .ml(px(AXIS_WIDTH))
        .flex()
        .justify_between()
        .font_family(theme::mono_font())
        .text_size(px(TICK_TEXT))
        .line_height(px(TICK_LINE))
        .text_color(theme::text_muted())
        .child(age_label(span_secs))
        .child(age_label(span_secs / 2.0))
        .child("now")
}

fn age_label(secs: f32) -> String {
    if secs < 1.0 {
        return "now".to_owned();
    }
    if secs < 90.0 {
        return format!("{secs:.0}s ago");
    }
    let minutes = secs / 60.0;
    if minutes.fract() == 0.0 {
        return format!("{minutes:.0} min ago");
    }
    format!("{minutes:.1} min ago")
}

/// Everything the canvas needs to paint, owned so it can move into the paint closure.
struct Plot {
    series: Vec<Series>,
    span_secs: f32,
    ceiling: f32,
    unit: Unit,
    reference: Option<f32>,
}

impl Plot {
    fn paint(self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
        self.paint_grid(bounds, window);
        for series in &self.series {
            self.paint_series(series, bounds, window);
        }
        let pointer = window.mouse_position();
        let hovered = bounds.contains(&pointer);
        if hovered {
            self.paint_readout(pointer, bounds, window, cx);
        }
        // Repaint while the pointer is over the plot, and once more as it leaves.
        window.on_mouse_event(move |event: &MouseMoveEvent, phase, window, _| {
            let over_plot = hovered || bounds.contains(&event.position);
            if phase == DispatchPhase::Bubble && over_plot {
                window.refresh();
            }
        });
    }

    fn x_at(&self, age_secs: f32, bounds: Bounds<Pixels>) -> Pixels {
        let elapsed = (age_secs / self.span_secs).clamp(0.0, 1.0);
        bounds.origin.x + bounds.size.width * (1.0 - elapsed)
    }

    fn y_at(&self, value: f32, bounds: Bounds<Pixels>) -> Pixels {
        let level = (value / self.ceiling).clamp(0.0, 1.0);
        bounds.origin.y + bounds.size.height * (1.0 - level)
    }

    fn place(&self, sample: &Sample, bounds: Bounds<Pixels>) -> Point<Pixels> {
        point(
            self.x_at(sample.age_secs, bounds),
            self.y_at(sample.value, bounds),
        )
    }

    fn paint_grid(&self, bounds: Bounds<Pixels>, window: &mut Window) {
        for tick in 0..=INTERVALS {
            let level = self.ceiling * tick as f32 / INTERVALS as f32;
            paint_level(self.y_at(level, bounds), bounds, theme::track(), window);
        }
        if let Some(level) = self.reference {
            paint_level(self.y_at(level, bounds), bounds, theme::bar_idle(), window);
        }
    }

    fn paint_series(&self, series: &Series, bounds: Bounds<Pixels>, window: &mut Window) {
        let color: Hsla = series.color.into();
        let baseline = bounds.origin.y + bounds.size.height;
        // A lone series gets an area wash; overlapping washes would hide each other.
        let washed = self.series.len() == 1;
        for run in series
            .points
            .chunk_by(|older, newer| older.age_secs - newer.age_secs <= GAP_SECS)
        {
            let placed: Vec<_> = run
                .iter()
                .map(|sample| self.place(sample, bounds))
                .collect();
            if washed && let Some(area) = area_path(&placed, baseline) {
                window.paint_path(area, color.opacity(AREA_OPACITY));
            }
            if let Some(line) = line_path(&placed) {
                window.paint_path(line, color);
            }
        }
        let live = series
            .points
            .last()
            .filter(|sample| sample.age_secs <= LIVE_SECS);
        if let Some(sample) = live {
            paint_dot(self.place(sample, bounds), color, window);
        }
    }

    /// The sample age nearest to the pointer, across all series.
    fn snap(&self, pointer_age: f32) -> Option<f32> {
        self.series
            .iter()
            .flat_map(|series| series.points.iter())
            .map(|sample| sample.age_secs)
            .min_by(|a, b| (a - pointer_age).abs().total_cmp(&(b - pointer_age).abs()))
    }

    fn paint_readout(
        &self,
        pointer: Point<Pixels>,
        bounds: Bounds<Pixels>,
        window: &mut Window,
        cx: &mut App,
    ) {
        let across = (pointer.x - bounds.origin.x) / bounds.size.width;
        let Some(age_secs) = self.snap(self.span_secs * (1.0 - across)) else {
            return;
        };
        let x = self.x_at(age_secs, bounds);
        let crosshair = Bounds::new(point(x, bounds.origin.y), size(px(1.0), bounds.size.height));
        window.paint_quad(fill(crosshair, theme::border_strong()));

        let mut rows = Vec::new();
        for series in &self.series {
            let Some(sample) = sample_at(&series.points, age_secs) else {
                continue;
            };
            let color: Hsla = series.color.into();
            paint_dot(self.place(sample, bounds), color, window);
            rows.push((
                color,
                readout_row(sample.value, self.unit, series.label, window),
            ));
        }
        let heading = shape(age_label(age_secs), theme::text_secondary(), window);
        paint_readout_box(x, bounds, heading, rows, window, cx);
    }
}

fn paint_level(y: Pixels, bounds: Bounds<Pixels>, color: Rgba, window: &mut Window) {
    let line = Bounds::new(point(bounds.origin.x, y), size(bounds.size.width, px(1.0)));
    window.paint_quad(fill(line, color));
}

fn line_path(placed: &[Point<Pixels>]) -> Option<Path<Pixels>> {
    let (first, rest) = placed.split_first()?;
    if rest.is_empty() {
        return None;
    }
    let mut builder = PathBuilder::stroke(px(LINE_WIDTH));
    builder.move_to(*first);
    for next in rest {
        builder.line_to(*next);
    }
    builder.build().ok()
}

fn area_path(placed: &[Point<Pixels>], baseline: Pixels) -> Option<Path<Pixels>> {
    let (first, last) = (placed.first()?, placed.last()?);
    if placed.len() < 2 {
        return None;
    }
    let mut builder = PathBuilder::fill();
    builder.move_to(point(first.x, baseline));
    for next in placed {
        builder.line_to(*next);
    }
    builder.line_to(point(last.x, baseline));
    builder.close();
    builder.build().ok()
}

/// A series-colored dot with a surface-colored ring, so it stays legible over lines.
fn paint_dot(center: Point<Pixels>, color: Hsla, window: &mut Window) {
    let outer = DOT_DIAMETER + 2.0 * DOT_RING;
    let bounds = Bounds::centered_at(center, size(px(outer), px(outer)));
    window.paint_quad(quad(
        bounds,
        outer / 2.0,
        color,
        DOT_RING,
        theme::surface(),
        BorderStyle::default(),
    ));
}

fn sample_at(points: &[Sample], age_secs: f32) -> Option<&Sample> {
    points
        .iter()
        .min_by(|a, b| {
            (a.age_secs - age_secs)
                .abs()
                .total_cmp(&(b.age_secs - age_secs).abs())
        })
        .filter(|sample| (sample.age_secs - age_secs).abs() <= GAP_SECS / 2.0)
}

fn text_run(len: usize, font: Font, color: Rgba) -> TextRun {
    TextRun {
        len,
        font,
        color: color.into(),
        background_color: None,
        underline: None,
        strikethrough: None,
    }
}

fn shape(text: String, color: Rgba, window: &mut Window) -> ShapedLine {
    let text: SharedString = text.into();
    let run = text_run(text.len(), window.text_style().font(), color);
    window
        .text_system()
        .shape_line(text, px(READOUT_TEXT), &[run], None)
}

/// `42.1 %  Utilization`: the value leads in primary ink, the name follows.
fn readout_row(value: f32, unit: Unit, label: &str, window: &mut Window) -> ShapedLine {
    let value = unit.reading(value);
    let text: SharedString = format!("{value}  {label}").into();
    let runs = [
        text_run(value.len(), font(theme::mono_font()), theme::text_primary()),
        text_run(
            text.len() - value.len(),
            window.text_style().font(),
            theme::text_secondary(),
        ),
    ];
    window
        .text_system()
        .shape_line(text, px(READOUT_TEXT), &runs, None)
}

fn paint_readout_box(
    x: Pixels,
    plot: Bounds<Pixels>,
    heading: ShapedLine,
    rows: Vec<(Hsla, ShapedLine)>,
    window: &mut Window,
    cx: &mut App,
) {
    let key_space = px(READOUT_KEY + 6.0);
    let text_width = rows
        .iter()
        .map(|(_, line)| line.width + key_space)
        .fold(heading.width, Pixels::max);
    let box_size = size(
        text_width + px(2.0 * READOUT_PAD),
        px(READOUT_ROW * (rows.len() + 1) as f32 + 2.0 * READOUT_PAD),
    );
    let fits_right = x + px(READOUT_OFFSET) + box_size.width <= plot.origin.x + plot.size.width;
    let left = if fits_right {
        x + px(READOUT_OFFSET)
    } else {
        x - px(READOUT_OFFSET) - box_size.width
    };
    let origin = point(left, plot.origin.y + px(4.0));
    window.paint_quad(quad(
        Bounds::new(origin, box_size),
        6.0,
        theme::surface_elevated(),
        1.0,
        theme::border(),
        BorderStyle::default(),
    ));

    let line_height = px(READOUT_ROW);
    let mut cursor = point(origin.x + px(READOUT_PAD), origin.y + px(READOUT_PAD));
    let _ = heading.paint(cursor, line_height, window, cx);
    for (color, line) in rows {
        cursor.y += line_height;
        let key = Bounds::new(
            point(cursor.x, cursor.y + line_height / 2.0 - px(1.0)),
            size(px(READOUT_KEY), px(LINE_WIDTH)),
        );
        window.paint_quad(fill(key, color));
        let _ = line.paint(
            point(cursor.x + key_space, cursor.y),
            line_height,
            window,
            cx,
        );
    }
}
