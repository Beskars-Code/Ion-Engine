//! Every model the server can serve: its state, what it costs, and a Load or Unload action.

use gpui::{
    AnyElement, Context, Div, IntoElement, ParentElement, StatefulInteractiveElement, Styled, div,
    px,
};
use ion_model::ModelKind;

use super::{MonitorEvent, MonitorView, ago, duration_label, reading};
use crate::telemetry::{ModelState, ModelTelemetry, TelemetrySnapshot, gib};
use crate::theme;
use crate::ui::{self, ButtonKind, Column, Tone};

const COLUMNS: [Column; 10] = [
    Column::fill("Model"),
    Column::text("Kind", 52.0),
    Column::text("Format", 116.0),
    Column::text("State", 96.0),
    Column::number("VRAM", 80.0),
    Column::number("Load time", 76.0),
    Column::number("Requests", 96.0),
    Column::number("Last run", 92.0),
    Column::number("Last used", 84.0),
    Column::number("", 76.0),
];

pub fn panel(snapshot: &TelemetrySnapshot, cx: &mut Context<MonitorView>) -> Div {
    let busy = is_busy(snapshot);
    let rows: Vec<_> = snapshot
        .models
        .iter()
        .enumerate()
        .map(|(index, model)| row(index, model, busy, cx))
        .collect();
    let mut table = ui::panel()
        .flex()
        .flex_col()
        .child(div().px_3().py_2().child(ui::panel_title("Models")))
        .child(ui::table("models-table", &COLUMNS, rows));
    if snapshot.models.is_empty() {
        table = table.child(
            div()
                .p_3()
                .text_size(px(12.0))
                .text_color(theme::text_secondary())
                .child("The server found no models in its models directory."),
        );
    }
    table
}

/// A load or unload would queue behind this work, so the actions rest until it ends.
fn is_busy(snapshot: &TelemetrySnapshot) -> bool {
    let engine = &snapshot.engine;
    let loading = snapshot
        .models
        .iter()
        .any(|model| model.state == ModelState::Loading);
    loading || engine.active_job.is_some() || engine.active_requests > 0
}

fn row(
    index: usize,
    model: &ModelTelemetry,
    busy: bool,
    cx: &mut Context<MonitorView>,
) -> Vec<AnyElement> {
    let format = model.quant.as_deref().unwrap_or(&model.family).to_owned();
    vec![
        ui::ellipsized(model.id.clone()).into_any_element(),
        ui::field_label(kind_label(model.kind)).into_any_element(),
        ui::ellipsized(format)
            .text_color(theme::text_secondary())
            .into_any_element(),
        state_pill(model.state).into_any_element(),
        reading(vram(model)),
        reading(model.last_load_ms.map(duration_label)),
        requests(model),
        reading(last_run(model)),
        reading(model.last_used_unix_ms.map(ago)),
        action(index, model, busy, cx),
    ]
}

fn kind_label(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Text => "Text",
        ModelKind::Image => "Image",
        ModelKind::Video => "Video",
        ModelKind::Mesh => "3D",
    }
}

fn state_pill(state: ModelState) -> Div {
    match state {
        ModelState::Resident => ui::pill("Loaded", Tone::Ok),
        ModelState::Loading => ui::pill("Loading", Tone::Info),
        ModelState::Idle => ui::pill("Not loaded", Tone::Neutral),
    }
}

fn vram(model: &ModelTelemetry) -> Option<String> {
    if model.vram_bytes == 0 {
        return None;
    }
    Some(format!("{:.2} GiB", gib(model.vram_bytes)))
}

fn requests(model: &ModelTelemetry) -> AnyElement {
    let count = ui::value_text(model.requests_total.to_string());
    if model.failures_total == 0 {
        return count.into_any_element();
    }
    div()
        .flex()
        .items_center()
        .gap_2()
        .child(
            div()
                .text_size(px(11.0))
                .text_color(theme::err_text())
                .child(format!("{} failed", model.failures_total)),
        )
        .child(count)
        .into_any_element()
}

/// Text models are judged by decode speed, media models by how long a job took.
fn last_run(model: &ModelTelemetry) -> Option<String> {
    if model.kind == ModelKind::Text {
        return model.last_tok_s.map(|speed| format!("{speed:.1} tok/s"));
    }
    model.last_job_ms.map(duration_label)
}

fn action(
    index: usize,
    model: &ModelTelemetry,
    busy: bool,
    cx: &mut Context<MonitorView>,
) -> AnyElement {
    let resident = model.state == ModelState::Resident;
    let label = if resident { "Unload" } else { "Load" };
    if busy {
        return ui::inert_button(label, ButtonKind::Secondary).into_any_element();
    }
    let model_id = model.id.clone();
    ui::button(("model-action", index), label, ButtonKind::Secondary)
        .on_click(cx.listener(move |_, _, _, cx| {
            if resident {
                cx.emit(MonitorEvent::UnloadModel);
                return;
            }
            cx.emit(MonitorEvent::LoadModel(model_id.clone()));
        }))
        .into_any_element()
}
