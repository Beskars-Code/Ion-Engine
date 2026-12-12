//! The server's most recent requests, from every client, newest first.

use gpui::{AnyElement, Div, IntoElement, ParentElement, Styled, div, px};

use super::{ago, duration_label, reading};
use crate::telemetry::{RequestOutcome, RequestRecord, TelemetrySnapshot};
use crate::theme;
use crate::ui::{self, Column, Tone};

const MAX_ROWS: usize = 20;

const COLUMNS: [Column; 8] = [
    Column::text("Finished", 76.0),
    Column::fill("Model"),
    Column::text("Result", 92.0),
    Column::number("Duration", 80.0),
    Column::number("First token", 80.0),
    Column::number("Input", 84.0),
    Column::number("Output", 100.0),
    Column::number("Speed", 84.0),
];

pub fn panel(snapshot: &TelemetrySnapshot) -> Div {
    let mut table = ui::panel()
        .flex()
        .flex_col()
        .child(
            div()
                .px_3()
                .py_2()
                .child(ui::panel_title("Recent requests")),
        )
        .child(ui::table(
            "requests-table",
            &COLUMNS,
            snapshot.requests.iter().take(MAX_ROWS).map(row),
        ));
    if snapshot.requests.is_empty() {
        table = table.child(
            div()
                .p_3()
                .text_size(px(12.0))
                .text_color(theme::text_secondary())
                .child("No requests since the server started."),
        );
    }
    table
}

fn row(request: &RequestRecord) -> Vec<AnyElement> {
    vec![
        div()
            .text_color(theme::text_secondary())
            .child(ago(request.finished_unix_ms))
            .into_any_element(),
        model(request),
        outcome_pill(request.outcome).into_any_element(),
        reading(Some(duration_label(request.duration_ms))),
        reading(request.ttft_ms.map(|millis| format!("{millis:.0} ms"))),
        reading(input(request)),
        reading(output(request)),
        reading(request.tok_s.map(|speed| format!("{speed:.1} tok/s"))),
    ]
}

/// The model, with the server's error under it when the request failed.
fn model(request: &RequestRecord) -> AnyElement {
    let error = request.error.clone().map(|error| {
        ui::ellipsized(error)
            .text_size(px(11.0))
            .text_color(theme::err_text())
    });
    div()
        .w_full()
        .min_w_0()
        .py_1()
        .flex()
        .flex_col()
        .child(ui::ellipsized(request.model_id.clone()))
        .children(error)
        .into_any_element()
}

fn outcome_pill(outcome: RequestOutcome) -> Div {
    match outcome {
        RequestOutcome::Ok => ui::pill("Done", Tone::Ok),
        RequestOutcome::Failed => ui::pill("Failed", Tone::Err),
        RequestOutcome::Cancelled => ui::pill("Cancelled", Tone::Neutral),
    }
}

/// Prompt tokens for text, frame size for media.
fn input(request: &RequestRecord) -> Option<String> {
    if let Some(tokens) = request.prompt_tokens {
        return Some(format!("{tokens} tok"));
    }
    let (width, height) = request.width.zip(request.height)?;
    Some(format!("{width}\u{d7}{height}"))
}

/// Generated tokens, mesh faces, video frames or image denoising steps.
fn output(request: &RequestRecord) -> Option<String> {
    if let Some(tokens) = request.output_tokens {
        return Some(format!("{tokens} tok"));
    }
    if let Some(faces) = request.face_count {
        return Some(format!("{faces} faces"));
    }
    if let Some(frames) = request.frames.filter(|frames| *frames > 1) {
        return Some(format!("{frames} frames"));
    }
    request.steps.map(|steps| format!("{steps} steps"))
}
