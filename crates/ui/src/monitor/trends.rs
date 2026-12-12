//! The time-series charts: every chart shares the page's range, so their time axes agree.

use std::time::Duration;

use gpui::{Div, ParentElement, Rgba, Styled, div, px};
use ion_model::ModelKind;

use crate::charts::{self, Ceiling, LineChart, Series, Unit};
use crate::telemetry::{Metric, TelemetryStore, gib};
use crate::theme;
use crate::ui;

const CHART_HEIGHT: f32 = 132.0;
const CARD_MIN_WIDTH: f32 = 380.0;
const FULL_SCALE: f32 = 100.0;
const PERCENT: Unit = unit("%", 0);
const GIB: Unit = unit("GiB", 1);
const CELSIUS: Unit = unit("\u{b0}C", 0);
const TOKENS_PER_SEC: Unit = unit("tok/s", 1);
const STEPS_PER_SEC: Unit = unit("it/s", 2);

type Entry = (&'static str, Metric);

pub fn trends(store: &TelemetryStore, span: Duration) -> Div {
    let snapshot = store.snapshot();
    let vram_total = snapshot
        .and_then(|snapshot| snapshot.gpu.as_ref())
        .map(|gpu| ("Capacity", gib(gpu.vram_total_bytes)));
    let ram_total = snapshot.map(|snapshot| ("Capacity", gib(snapshot.host.ram_total_bytes)));
    let resident = snapshot
        .and_then(|snapshot| snapshot.resident_model())
        .map(|model| model.kind);
    let (rate_title, rate, rate_unit, rate_floor) = throughput(resident);
    let lone = |entry: Entry| vec![series(store, entry, theme::accent(), span)];
    let pair = |first: Entry, second: Entry| {
        vec![
            series(store, first, theme::accent(), span),
            series(store, second, theme::info(), span),
        ]
    };
    let card = |title, series, ceiling, unit, reference| {
        chart_card(
            title,
            LineChart {
                series,
                span_secs: span.as_secs_f32(),
                ceiling,
                unit,
                reference,
                height: CHART_HEIGHT,
            },
        )
    };

    div()
        .flex()
        .flex_wrap()
        .gap_3()
        .child(card(
            "GPU load",
            pair(
                ("Utilization", Metric::GpuUtilization),
                ("Memory bus", Metric::GpuMemoryActivity),
            ),
            Ceiling::Fixed(FULL_SCALE),
            PERCENT,
            None,
        ))
        .child(card(
            "VRAM",
            pair(
                ("In use", Metric::VramUsed),
                ("Resident model", Metric::VramModel),
            ),
            Ceiling::Auto { floor: 1.0 },
            GIB,
            vram_total,
        ))
        .child(card(
            rate_title,
            lone(rate),
            Ceiling::Auto { floor: rate_floor },
            rate_unit,
            None,
        ))
        .child(card(
            "System memory",
            pair(
                ("In use", Metric::RamUsed),
                ("ion serve", Metric::ProcessRam),
            ),
            Ceiling::Auto { floor: 1.0 },
            GIB,
            ram_total,
        ))
        .child(card(
            "CPU",
            pair(
                ("All cores", Metric::Cpu),
                ("ion serve", Metric::ProcessCpu),
            ),
            Ceiling::Fixed(FULL_SCALE),
            PERCENT,
            None,
        ))
        .child(card(
            "GPU temperature",
            lone(("Temperature", Metric::Temperature)),
            Ceiling::Fixed(FULL_SCALE),
            CELSIUS,
            None,
        ))
}

/// Text models decode tokens and media models denoise steps: chart the one that applies.
fn throughput(resident: Option<ModelKind>) -> (&'static str, Entry, Unit, f32) {
    if matches!(
        resident,
        Some(ModelKind::Image | ModelKind::Video | ModelKind::Mesh)
    ) {
        return (
            if resident == Some(ModelKind::Mesh) {
                "Sampling speed"
            } else {
                "Denoising speed"
            },
            ("Steps", Metric::StepRate),
            STEPS_PER_SEC,
            1.0,
        );
    }
    (
        "Decode speed",
        ("Tokens", Metric::DecodeRate),
        TOKENS_PER_SEC,
        10.0,
    )
}

const fn unit(name: &'static str, decimals: usize) -> Unit {
    Unit { name, decimals }
}

fn series(store: &TelemetryStore, (label, metric): Entry, color: Rgba, span: Duration) -> Series {
    Series {
        label,
        color,
        points: store.window(metric, span),
    }
}

/// A chart in a titled card. A lone series has no legend, so its live value sits by the title.
fn chart_card(title: &'static str, chart: LineChart) -> Div {
    let live = chart
        .series
        .first()
        .filter(|_| chart.series.len() == 1 && chart.reference.is_none())
        .and_then(|series| series.points.last())
        .map(|sample| chart.unit.reading(sample.value));
    ui::panel()
        .flex_1()
        .min_w(px(CARD_MIN_WIDTH))
        .p_3()
        .flex()
        .flex_col()
        .gap_2()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(ui::panel_title(title))
                .children(live.map(ui::value_text)),
        )
        .child(charts::line_chart(chart))
}
