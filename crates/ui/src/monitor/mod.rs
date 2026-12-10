//! The Monitor page: live hardware, every model, engine internals and recent requests.
//!
//! It only reads the telemetry store. Load and Unload leave as [`MonitorEvent`]s
//! for the app to carry out.

pub mod brief;
mod engine;
mod limits;
mod models;
mod requests;
mod tiles;
mod trends;

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use gpui::{
    AnyElement, Context, Entity, EventEmitter, InteractiveElement, IntoElement, ParentElement,
    Render, StatefulInteractiveElement, Styled, Subscription, Window, div, px,
};

use crate::telemetry::{Link, TelemetrySnapshot, TelemetryStore};
use crate::theme;
use crate::ui;

/// What the user asked for from the Monitor. The page itself changes nothing.
pub enum MonitorEvent {
    LoadModel(String),
    UnloadModel,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Range {
    Minute,
    FiveMinutes,
    FifteenMinutes,
}

impl Range {
    const ALL: [Self; 3] = [Self::Minute, Self::FiveMinutes, Self::FifteenMinutes];

    fn label(self) -> &'static str {
        match self {
            Self::Minute => "1 min",
            Self::FiveMinutes => "5 min",
            Self::FifteenMinutes => "15 min",
        }
    }

    fn span(self) -> Duration {
        match self {
            Self::Minute => Duration::from_secs(60),
            Self::FiveMinutes => Duration::from_secs(5 * 60),
            Self::FifteenMinutes => Duration::from_secs(15 * 60),
        }
    }
}

pub struct MonitorView {
    store: Entity<TelemetryStore>,
    range: Range,
    _store_changed: Subscription,
}

impl MonitorView {
    pub fn new(store: Entity<TelemetryStore>, cx: &mut Context<Self>) -> Self {
        let store_changed = cx.observe(&store, |_, _, cx| cx.notify());
        Self {
            store,
            range: Range::FiveMinutes,
            _store_changed: store_changed,
        }
    }

    /// One range for every chart on the page, so their time axes always agree.
    fn range_picker(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut picker = ui::segmented();
        for range in Range::ALL {
            picker = picker.child(
                ui::segment(range.label(), range.label(), self.range == range).on_click(
                    cx.listener(move |view, _, _, cx| {
                        view.range = range;
                        cx.notify();
                    }),
                ),
            );
        }
        picker
    }
}

impl EventEmitter<MonitorEvent> for MonitorView {}

impl Render for MonitorView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let span = self.range.span();
        let store = self.store.read(cx);
        let snapshot = store.snapshot().cloned();
        let notice = link_notice(store.link());
        let tiles = tiles::tiles(store, span).into_any_element();
        let trends = trends::trends(store, span).into_any_element();

        let mut page = div()
            .id("monitor-page")
            .size_full()
            .overflow_y_scroll()
            .p_4()
            .flex()
            .flex_col()
            .gap_4()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .child(device_line(snapshot.as_ref()))
                    .child(self.range_picker(cx)),
            )
            .children(notice)
            .child(tiles)
            .child(trends);

        if let Some(snapshot) = &snapshot {
            page = page
                .child(models::panel(snapshot, cx))
                .children(engine::panel(snapshot))
                .child(requests::panel(snapshot));
        }
        page
    }
}

/// Which machine these numbers describe.
fn device_line(snapshot: Option<&TelemetrySnapshot>) -> impl IntoElement {
    let line = div()
        .flex_1()
        .min_w_0()
        .flex()
        .items_center()
        .gap_3()
        .text_size(px(12.0))
        .text_color(theme::text_secondary());
    let Some(snapshot) = snapshot else {
        return line;
    };
    let engine = &snapshot.engine;
    let facts = format!(
        "{}   {} logical CPUs   ion serve {}, pid {}, up {}",
        engine.device_sm,
        snapshot.host.logical_cpus,
        snapshot.server.version,
        snapshot.server.pid,
        uptime_label(snapshot.server.uptime_secs)
    );
    line.child(
        div()
            .flex_none()
            .text_size(px(14.0))
            .text_color(theme::text_primary())
            .child(engine.device_name.clone()),
    )
    .child(div().flex_1().min_w_0().child(ui::ellipsized(facts)))
}

fn link_notice(link: &Link) -> Option<impl IntoElement + use<>> {
    let Link::Down(reason) = link else {
        return None;
    };
    Some(
        div()
            .px_3()
            .py_2()
            .rounded_md()
            .bg(theme::err_dim())
            .border_1()
            .border_color(theme::err())
            .flex()
            .items_center()
            .gap_2()
            .text_size(px(12.0))
            .child(ui::status_dot(ui::Tone::Err))
            .child(format!("No telemetry: {reason}")),
    )
}

fn uptime_label(secs: u64) -> String {
    if secs < 60 {
        return format!("{secs} s");
    }
    duration_label(secs * 1000)
}

/// `850 ms`, `2.14 s`, `1 min 12 s`, `2 h 05 min`.
fn duration_label(millis: u64) -> String {
    let secs = millis / 1000;
    if millis < 1000 {
        return format!("{millis} ms");
    }
    if secs < 60 {
        return format!("{:.2} s", millis as f64 / 1000.0);
    }
    if secs < 3600 {
        return format!("{} min {:02} s", secs / 60, secs % 60);
    }
    format!("{} h {:02} min", secs / 3600, secs % 3600 / 60)
}

/// How long ago a server timestamp was, in words.
fn ago(unix_ms: u64) -> String {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64);
    let secs = now_ms.saturating_sub(unix_ms) / 1000;
    if secs < 5 {
        return "just now".to_owned();
    }
    if secs < 60 {
        return format!("{secs} s ago");
    }
    if secs < 3600 {
        return format!("{} min ago", secs / 60);
    }
    format!("{} h ago", secs / 3600)
}

/// A table reading, or a dimmed dash when it does not apply to the row.
fn reading(value: Option<String>) -> AnyElement {
    let Some(value) = value else {
        return div()
            .text_color(theme::text_muted())
            .child("-")
            .into_any_element();
    };
    ui::value_text(value).into_any_element()
}
