//! What the resident model's engine is doing: cache pressure, batching, speculation, the running job.

use gpui::{Div, ParentElement, Styled, div, px};
use ion_model::ModelKind;

use super::limits;
use crate::client::{ActiveJob, ServedStatus};
use crate::telemetry::{TelemetrySnapshot, gib, share};
use crate::theme;
use crate::ui::{self, Severity, gauge};
use crate::viz;

/// Gauges and readings sit in cells of one width, so they line up as the panel wraps them.
const CELL_WIDTH: f32 = 240.0;

type Readings = Vec<(&'static str, String)>;

/// `None` when no model is resident: there is no engine to describe.
pub fn panel(snapshot: &TelemetrySnapshot) -> Option<Div> {
    let engine = &snapshot.engine;
    let kind = engine.model_kind?;
    let (gauges, pairs) = if kind == ModelKind::Text {
        (text_gauges(engine), text_readings(engine))
    } else {
        (
            job_gauge(engine.active_job.as_ref()),
            media_readings(engine),
        )
    };
    let heading = div()
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .child(ui::panel_title("Engine"))
        .child(
            ui::ellipsized(engine.model_id.clone())
                .text_size(px(11.0))
                .text_color(theme::text_secondary())
                .text_right(),
        );
    let mut panel = ui::panel().p_3().flex().flex_col().gap_3().child(heading);
    if !gauges.is_empty() {
        panel = panel.child(cells().children(gauges.into_iter().map(cell)));
    }
    Some(panel.child(readings(pairs)))
}

/// A wrapping row of equal cells.
fn cells() -> Div {
    div().flex().flex_wrap().gap_x_6().gap_y_3()
}

fn cell(content: Div) -> Div {
    content.w(px(CELL_WIDTH)).flex_none()
}

fn percent(part: u64, whole: u64) -> String {
    format!("{:.1} %", 100.0 * share(part, whole))
}

/// `1234567` as `1,234,567`.
fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Gauges that have nothing to measure on this model are left out.
fn text_gauges(engine: &ServedStatus) -> Vec<Div> {
    let kv_used = engine.total_kv_blocks.saturating_sub(engine.free_kv_blocks);
    let kv = share(kv_used, engine.total_kv_blocks);
    let lookups = engine.expert_hits + engine.expert_misses;
    let (accepted, drafted) = (engine.spec_accepted_tokens, engine.spec_drafted_tokens);
    let of = |part: u64, whole: u64| format!("{} of {}", grouped(part), grouped(whole));
    [
        Some(gauge(
            "KV cache blocks",
            of(kv_used, engine.total_kv_blocks),
            kv,
            limits::memory(kv),
        )),
        Some(gauge(
            "Batch slots",
            of(engine.active_batch_size, engine.max_batch),
            share(engine.active_batch_size, engine.max_batch),
            Severity::Normal,
        )),
        (engine.total_experts > 0).then(|| {
            gauge(
                "Experts in VRAM",
                of(engine.resident_experts, engine.total_experts),
                share(engine.resident_experts, engine.total_experts),
                Severity::Normal,
            )
        }),
        (lookups > 0).then(|| {
            gauge(
                "Expert cache hits",
                percent(engine.expert_hits, lookups),
                share(engine.expert_hits, lookups),
                Severity::Normal,
            )
        }),
        (drafted > 0).then(|| {
            gauge(
                "Drafted tokens accepted",
                percent(accepted, drafted),
                share(accepted, drafted),
                Severity::Normal,
            )
        }),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn text_readings(engine: &ServedStatus) -> Readings {
    vec![
        (
            "Context window",
            format!("{} tok", grouped(engine.max_context)),
        ),
        ("Active requests", engine.active_requests.to_string()),
        ("Requests served", grouped(engine.requests_total)),
        ("Prompt tokens", grouped(engine.prompt_tokens_total)),
        ("Generated tokens", grouped(engine.generated_tokens_total)),
        ("Prefix cache hits", grouped(engine.prefix_cache_hits_total)),
        (
            "Prefix tokens reused",
            grouped(engine.prefix_cache_tokens_saved_total),
        ),
        ("Last first token", format!("{:.0} ms", engine.last_ttft_ms)),
        (
            "Last decode speed",
            format!("{:.1} tok/s", engine.last_decode_tok_s),
        ),
        ("Speculation depth", engine.speculation_depth.to_string()),
        (
            "DFlash2 drafter",
            if engine.dflash_planned_device_bytes > 0 {
                "Active".to_owned()
            } else {
                "Off".to_owned()
            },
        ),
        (
            "PLE preload",
            if engine.preload_ple {
                "On".to_owned()
            } else {
                "Off".to_owned()
            },
        ),
        ("Expert promotions", grouped(engine.expert_promotions)),
        (
            "Expert transfers",
            format!("{:.2} GiB", gib(engine.expert_pcie_bytes)),
        ),
        (
            "Zero-copy fallbacks",
            grouped(engine.expert_zero_copy_fallbacks),
        ),
        (
            "Pinned host memory",
            format!("{:.2} GiB", gib(engine.host_pinned_bytes)),
        ),
    ]
}

/// The running job's progress through its current stage.
fn job_gauge(job: Option<&ActiveJob>) -> Vec<Div> {
    let Some(job) = job else {
        return Vec::new();
    };
    let (step, total) = (u64::from(job.step), u64::from(job.total_steps));
    vec![gauge(
        viz::human_stage_title(&job.stage),
        format!("step {step} of {total}"),
        share(step, total),
        Severity::Normal,
    )]
}

fn media_readings(engine: &ServedStatus) -> Readings {
    vec![
        ("Architecture", engine.architecture.clone()),
        ("Weight format", engine.weight_format.clone()),
    ]
}

/// Label and value pairs, one per cell.
fn readings(pairs: Readings) -> Div {
    cells()
        .pt_3()
        .border_t_1()
        .border_color(theme::hairline())
        .children(pairs.into_iter().map(|(label, value)| {
            cell(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .child(ui::field_label(label))
                    .child(ui::value_text(value)),
            )
        }))
}
