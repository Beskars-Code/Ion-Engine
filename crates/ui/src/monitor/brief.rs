//! Hardware in brief, for screens that are about something else.

use gpui::{Div, ParentElement, Styled, div, px};

use super::limits;
use crate::telemetry::{GpuSample, HostSample, TelemetryStore, gib};
use crate::theme;
use crate::ui::{self, Severity};

const PERCENT: f32 = 100.0;

/// The GPU's name without its vendor prefix.
pub fn gpu_name(store: &TelemetryStore) -> Option<String> {
    let name = &store.snapshot()?.gpu.as_ref()?.name;
    let short = name
        .strip_prefix("NVIDIA GeForce ")
        .or_else(|| name.strip_prefix("NVIDIA "))
        .unwrap_or(name);
    Some(short.to_owned())
}

/// Stacked gauges for a narrow column.
pub fn gauges(store: &TelemetryStore) -> Div {
    let column = div().flex().flex_col().gap_3();
    let Some(snapshot) = store.snapshot() else {
        return column.child(
            div()
                .text_size(px(12.0))
                .text_color(theme::text_muted())
                .child("No telemetry from the server"),
        );
    };
    column
        .children(snapshot.gpu.as_ref().map(gpu_gauges))
        .child(memory_gauge(&snapshot.host))
}

fn gpu_gauges(gpu: &GpuSample) -> Div {
    let load = gpu.utilization_pct.unwrap_or(0.0);
    let vram = format!(
        "{:.1} of {:.1} GiB",
        gib(gpu.vram_used_bytes),
        gib(gpu.vram_total_bytes)
    );
    div()
        .flex()
        .flex_col()
        .gap_3()
        .child(ui::gauge(
            "GPU load",
            format!("{load:.0} %"),
            load / PERCENT,
            Severity::Normal,
        ))
        .child(ui::gauge(
            "VRAM",
            vram,
            gpu.vram_share(),
            limits::memory(gpu.vram_share()),
        ))
        .children(gpu.temperature_c.map(|celsius| {
            ui::gauge(
                "Temperature",
                format!("{celsius:.0} \u{b0}C"),
                celsius / PERCENT,
                limits::temperature(celsius),
            )
        }))
}

fn memory_gauge(host: &HostSample) -> Div {
    let memory = format!(
        "{:.1} of {:.1} GiB",
        gib(host.ram_used_bytes()),
        gib(host.ram_total_bytes)
    );
    ui::gauge(
        "System memory",
        memory,
        host.ram_share(),
        limits::memory(host.ram_share()),
    )
}
