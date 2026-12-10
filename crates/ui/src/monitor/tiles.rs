//! The headline hardware numbers, each with its trend and, where it has one, its limit.

use std::time::Duration;

use gpui::{AnyElement, Div, IntoElement, ParentElement, Styled, div};

use super::limits;
use crate::charts;
use crate::telemetry::{GpuSample, HostSample, Metric, TelemetryStore, gib};
use crate::ui::{self, Severity, StatTile};

const PERCENT: f32 = 100.0;

pub fn tiles(store: &TelemetryStore, span: Duration) -> Div {
    let snapshot = store.snapshot();
    let gpu = snapshot.and_then(|snapshot| snapshot.gpu.as_ref());
    let host = snapshot.map(|snapshot| &snapshot.host);
    let trend = |metric: Metric, ceiling: f32| -> Option<AnyElement> {
        let points = store.window(metric, span);
        if points.is_empty() {
            return None;
        }
        Some(charts::sparkline(points, span.as_secs_f32(), ceiling).into_any_element())
    };
    let vram_total = gpu.map_or(1.0, |gpu| gib(gpu.vram_total_bytes));
    let ram_total = host.map_or(1.0, |host| gib(host.ram_total_bytes));
    let power_limit = gpu.and_then(power_limit).unwrap_or(PERCENT);

    let utilization = StatTile {
        trend: trend(Metric::GpuUtilization, PERCENT),
        ..utilization_tile(store)
    };
    let vram = StatTile {
        trend: trend(Metric::VramUsed, vram_total),
        ..vram_tile(gpu)
    };
    let temperature = StatTile {
        trend: trend(Metric::Temperature, PERCENT),
        ..temperature_tile(gpu)
    };
    let power = StatTile {
        trend: trend(Metric::Power, power_limit),
        ..power_tile(gpu)
    };
    let memory = StatTile {
        trend: trend(Metric::RamUsed, ram_total),
        ..memory_tile(host)
    };
    let cpu = StatTile {
        trend: trend(Metric::Cpu, PERCENT),
        ..cpu_tile(store, host)
    };
    div()
        .flex()
        .flex_wrap()
        .gap_3()
        .child(ui::stat_tile(utilization))
        .child(ui::stat_tile(vram))
        .child(ui::stat_tile(temperature))
        .child(ui::stat_tile(power))
        .child(ui::stat_tile(memory))
        .child(ui::stat_tile(cpu))
}

fn whole(value: f32) -> String {
    format!("{value:.0}")
}

fn tenths(value: f32) -> String {
    format!("{value:.1}")
}

fn power_limit(gpu: &GpuSample) -> Option<f32> {
    gpu.power_limit_w.filter(|limit| *limit > 0.0)
}

fn utilization_tile(store: &TelemetryStore) -> StatTile {
    StatTile {
        label: "GPU utilization",
        value: store.latest(Metric::GpuUtilization).map(whole),
        unit: "%",
        detail: store
            .latest(Metric::GpuMemoryActivity)
            .map(|busy| format!("memory bus {busy:.0} %")),
        level: None,
        trend: None,
    }
}

fn vram_tile(gpu: Option<&GpuSample>) -> StatTile {
    StatTile {
        label: "VRAM",
        value: gpu.map(|gpu| tenths(gib(gpu.vram_used_bytes))),
        unit: "GiB",
        detail: gpu.map(|gpu| format!("of {:.1} GiB", gib(gpu.vram_total_bytes))),
        level: gpu.map(|gpu| (gpu.vram_share(), limits::memory(gpu.vram_share()))),
        trend: None,
    }
}

fn temperature_tile(gpu: Option<&GpuSample>) -> StatTile {
    let celsius = gpu.and_then(|gpu| gpu.temperature_c);
    StatTile {
        label: "GPU temperature",
        value: celsius.map(whole),
        unit: "\u{b0}C",
        detail: gpu
            .and_then(|gpu| gpu.fan_pct)
            .map(|fan| format!("fan {fan:.0} %")),
        level: celsius.map(|celsius| (celsius / PERCENT, limits::temperature(celsius))),
        trend: None,
    }
}

fn power_tile(gpu: Option<&GpuSample>) -> StatTile {
    let watts = gpu.and_then(|gpu| gpu.power_w);
    let limit = gpu.and_then(power_limit);
    StatTile {
        label: "GPU power",
        value: watts.map(whole),
        unit: "W",
        detail: limit.map(|limit| format!("of {limit:.0} W limit")),
        level: watts
            .zip(limit)
            .map(|(watts, limit)| (watts / limit, Severity::Normal)),
        trend: None,
    }
}

fn memory_tile(host: Option<&HostSample>) -> StatTile {
    StatTile {
        label: "System memory",
        value: host.map(|host| tenths(gib(host.ram_used_bytes()))),
        unit: "GiB",
        detail: host.map(|host| format!("of {:.1} GiB", gib(host.ram_total_bytes))),
        level: host.map(|host| (host.ram_share(), limits::memory(host.ram_share()))),
        trend: None,
    }
}

fn cpu_tile(store: &TelemetryStore, host: Option<&HostSample>) -> StatTile {
    StatTile {
        label: "CPU",
        value: store.latest(Metric::Cpu).map(whole),
        unit: "%",
        detail: host
            .and_then(|host| host.process_cpu_pct)
            .map(|share| format!("ion serve {share:.1} %")),
        level: None,
        trend: None,
    }
}
