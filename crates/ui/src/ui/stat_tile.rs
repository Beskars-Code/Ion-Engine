//! A headline number with its trend and, when it has a limit, a meter.

use gpui::{AnyElement, FontWeight, IntoElement, ParentElement, Styled, div, px};

use super::ellipsis::ellipsized;
use super::meter::{Severity, meter};
use super::panel::{field_label, panel};
use super::pill::{Tone, pill};
use crate::theme;

const METER_HEIGHT: f32 = 4.0;

pub struct StatTile {
    pub label: &'static str,
    /// `None` when the reading is unavailable.
    pub value: Option<String>,
    pub unit: &'static str,
    /// A supporting fact, such as the limit the value counts against.
    pub detail: Option<String>,
    /// The value as a share of its limit, graded.
    pub level: Option<(f32, Severity)>,
    pub trend: Option<AnyElement>,
}

pub fn stat_tile(tile: StatTile) -> impl IntoElement {
    let severity = tile
        .level
        .map_or(Severity::Normal, |(_, severity)| severity);
    let mut heading = div()
        .h(px(20.0))
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .child(field_label(tile.label));
    if let Some(flag) = severity_flag(severity) {
        heading = heading.child(flag);
    }

    let reading = div()
        .flex()
        .items_end()
        .gap(px(5.0))
        .child(
            div()
                .text_size(px(24.0))
                .line_height(px(28.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme::text_primary())
                .child(tile.value.unwrap_or_else(|| "n/a".to_owned())),
        )
        .child(
            div()
                .pb(px(3.0))
                .text_size(px(12.0))
                .text_color(theme::text_muted())
                .child(tile.unit),
        );

    // Tiles without a limit keep the meter's row, so every tile's detail sits on one line.
    let level = match tile.level {
        Some((fraction, severity)) => meter(fraction, severity),
        None => div().h(px(METER_HEIGHT)),
    };
    panel()
        .flex_1()
        .min_w(px(168.0))
        .p_3()
        .flex()
        .flex_col()
        .gap_2()
        .child(heading)
        .child(
            div()
                .flex()
                .items_end()
                .justify_between()
                .gap_3()
                .child(reading)
                .children(tile.trend.map(|trend| {
                    div()
                        .flex_1()
                        .min_w_0()
                        .max_w(px(96.0))
                        .h(px(28.0))
                        .child(trend)
                })),
        )
        .child(level)
        .child(
            div()
                .h(px(14.0))
                .font_family(theme::mono_font())
                .text_size(px(11.0))
                .line_height(px(14.0))
                .text_color(theme::text_muted())
                .children(tile.detail.map(ellipsized)),
        )
}

fn severity_flag(severity: Severity) -> Option<impl IntoElement> {
    match severity {
        Severity::Normal => None,
        Severity::Warning => Some(pill("High", Tone::Warn)),
        Severity::Critical => Some(pill("Critical", Tone::Err)),
    }
}
