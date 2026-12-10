//! Live engine visualization components for Ion Studio (pipeline stage track,
//! live denoising preview canvas, VRAM gauge + sparkline, and waveform display).

use std::sync::Arc;

use gpui::{IntoElement, ObjectFit, ParentElement, RenderImage, Styled, StyledImage, div, img, px, relative};
use ion_model::ModelKind;

use crate::client::JobProgressUpdate;
use crate::theme;

#[derive(Clone, Copy, PartialEq, Eq)]
enum StageState {
    Done,
    Active,
    Pending,
}

/// Maps a server progress stage string onto the ordered pipeline stages for the
/// current model kind so the live stage strip shows done/active/pending clearly.
fn pipeline_stages(
    kind: ModelKind,
    has_inputs: bool,
    has_audio: bool,
) -> Vec<(&'static str, &'static str)> {
    match kind {
        ModelKind::Text => vec![("generating", "Decode")],
        ModelKind::Image => {
            let mut s = vec![("encoding_prompt", "Encode")];
            if has_inputs {
                s.push(("encoding_images", "Input VAE"));
            }
            s.push(("loading_transformer", "Load DiT"));
            s.push(("denoising", "Denoise"));
            s.push(("loading_vae", "RGBA VAE"));
            s
        }
        ModelKind::Video => {
            let mut s = vec![("encoding_prompt", "Encode")];
            if has_inputs {
                s.push(("encoding_images", "Keyframes"));
            }
            s.push(("loading_transformer", "Load DiT"));
            s.push(("denoising", "Denoise"));
            s.push(("decoding_video", "Video VAE"));
            if has_audio {
                s.push(("decoding_audio", "Audio VAE"));
            }
            s
        }
    }
}

fn canonical_stage_key(stage: &str) -> &'static str {
    match stage {
        "loading_encoder" | "encoding_prompt" => "encoding_prompt",
        "encoding_images" => "encoding_images",
        "loading_transformer" => "loading_transformer",
        "denoising" => "denoising",
        "loading_vae" => "loading_vae",
        "decoding_video" => "decoding_video",
        "decoding_audio" => "decoding_audio",
        "generating" => "generating",
        _ => "encoding_prompt",
    }
}

/// Computes overall job completion fraction `[0.0, 1.0]` across all pipeline stages.
pub fn overall_progress_fraction(
    kind: ModelKind,
    has_inputs: bool,
    has_audio: bool,
    progress: &JobProgressUpdate,
) -> f32 {
    if progress.stage == "switching" || progress.stage == "generating" {
        return 0.35;
    }
    let stages = pipeline_stages(kind, has_inputs, has_audio);
    let key = canonical_stage_key(&progress.stage);
    let active_idx = stages.iter().position(|(k, _)| *k == key).unwrap_or(0);
    let n = stages.len().max(1) as f32;
    let sub = if key == "denoising" && progress.total_steps > 0 {
        (progress.step as f32 / progress.total_steps as f32).clamp(0.0, 1.0)
    } else if progress.stage == "loading_encoder" {
        0.25
    } else {
        0.5
    };
    ((active_idx as f32 + sub) / n).clamp(0.04, 0.99)
}

/// Renders the live pipeline stage strip, progress fill bar, and step/time telemetry.
pub fn render_pipeline_strip(
    kind: ModelKind,
    has_inputs: bool,
    has_audio: bool,
    progress: &JobProgressUpdate,
    live_elapsed_secs: f64,
) -> impl IntoElement {
    let stages = pipeline_stages(kind, has_inputs, has_audio);
    let is_switching = progress.stage == "switching";
    let key = canonical_stage_key(&progress.stage);
    let active_idx = stages.iter().position(|(k, _)| *k == key).unwrap_or(0);
    let frac = overall_progress_fraction(kind, has_inputs, has_audio, progress);

    let mut pills = div().flex().items_center().gap_1().flex_wrap();
    if is_switching {
        pills = pills.child(stage_pill("Switching GPU residency", StageState::Active));
    } else {
        for (idx, &(_, label)) in stages.iter().enumerate() {
            let state = if idx < active_idx {
                StageState::Done
            } else if idx == active_idx {
                StageState::Active
            } else {
                StageState::Pending
            };
            pills = pills.child(stage_pill(label, state));
        }
    }

    let step_badge = if progress.stage == "denoising" && progress.total_steps > 0 {
        format!("Step {}/{}", progress.step, progress.total_steps)
    } else {
        human_stage_title(&progress.stage).to_owned()
    };
    let detail_str = if !progress.message.is_empty() && progress.message.contains("ms/step") {
        format!("  {}", progress.message)
    } else {
        String::new()
    };
    let vram_str = if progress.vram_mib > 0 {
        format!("  {:.2} GiB", progress.vram_mib as f64 / 1024.0)
    } else {
        String::new()
    };

    div()
        .flex()
        .flex_col()
        .gap_2()
        .px_3()
        .py_2()
        .rounded_md()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(pills)
                .child(
                    div()
                        .font_family(theme::mono_font())
                        .text_xs()
                        .text_color(theme::text_primary())
                        .child(format!(
                            "{step_badge}{detail_str}  {live_elapsed_secs:.1}s{vram_str}"
                        )),
                ),
        )
        .child(
            div()
                .w_full()
                .h(px(4.0))
                .rounded_sm()
                .bg(theme::border())
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(relative(frac))
                        .bg(if is_switching {
                            theme::warn()
                        } else {
                            theme::accent()
                        }),
                ),
        )
}

fn stage_pill(label: &str, state: StageState) -> impl IntoElement {
    let (bg, border, dot, text) = match state {
        StageState::Done => (
            theme::ok_dim(),
            theme::ok(),
            theme::ok(),
            theme::text_primary(),
        ),
        StageState::Active => (
            theme::accent_dim(),
            theme::accent(),
            theme::accent(),
            theme::text_primary(),
        ),
        StageState::Pending => (
            theme::input_bg(),
            theme::border(),
            theme::text_muted(),
            theme::text_muted(),
        ),
    };
    div()
        .flex()
        .items_center()
        .gap_1()
        .px_2()
        .py(px(2.0))
        .rounded_sm()
        .bg(bg)
        .border_1()
        .border_color(border)
        .child(div().size(px(6.0)).rounded_full().bg(dot))
        .child(div().text_xs().text_color(text).child(label.to_owned()))
}

/// Renders the live denoising `x0_hat` preview stage while a media job is running.
pub fn render_live_generation_stage(
    kind: ModelKind,
    progress: &JobProgressUpdate,
    live_preview: Option<&Arc<RenderImage>>,
    live_elapsed_secs: f64,
    dims_label: &str,
) -> impl IntoElement {
    let title = if live_preview.is_some() {
        match progress.stage.as_str() {
            "loading_vae" | "decoding_video" | "decoding_audio" => "DECODING FINAL OUTPUT",
            _ if kind == ModelKind::Video => "LIVE 4-FRAME LATENT FILMSTRIP",
            _ => "LIVE LATENT PREVIEW",
        }
    } else {
        match progress.stage.as_str() {
            "switching" => "SWITCHING ACTIVE MODEL",
            _ => "RUNNING ENGINE PIPELINE",
        }
    };
    let step_text = if progress.total_steps > 0 && progress.stage == "denoising" {
        format!("STEP {} / {}", progress.step, progress.total_steps)
    } else {
        human_stage_title(&progress.stage).to_ascii_uppercase()
    };

    let mut frame = div()
        .flex_1()
        .flex()
        .flex_col()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .rounded_md()
        .overflow_hidden()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .px_3()
                .py_2()
                .bg(theme::input_bg())
                .border_b_1()
                .border_color(theme::border())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(div().size(px(8.0)).rounded_full().bg(theme::accent()))
                        .child(
                            div()
                                .font_family(theme::mono_font())
                                .text_xs()
                                .text_color(theme::accent())
                                .child(title),
                        )
                        .child(
                            div()
                                .font_family(theme::mono_font())
                                .text_xs()
                                .text_color(theme::text_secondary())
                                .child(step_text),
                        ),
                )
                .child(
                    div()
                        .font_family(theme::mono_font())
                        .text_xs()
                        .text_color(theme::text_secondary())
                        .child(format!("{dims_label}  {live_elapsed_secs:.1}s")),
                ),
        );

    if let Some(preview) = live_preview {
        frame = frame.child(
            div()
                .flex_1()
                .min_h_0()
                .min_w_0()
                .flex()
                .items_center()
                .justify_center()
                .p_3()
                .bg(theme::canvas())
                .overflow_hidden()
                .child(
                    img(Arc::clone(preview))
                        .size_full()
                        .object_fit(ObjectFit::Contain)
                        .rounded_sm(),
                ),
        );
    } else {
        frame = frame.child(
            div()
                .flex_1()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_2()
                .bg(theme::canvas())
                .child(
                    div()
                        .font_family(theme::mono_font())
                        .text_sm()
                        .text_color(theme::text_primary())
                        .child(if progress.message.is_empty() {
                            human_stage_title(&progress.stage).to_owned()
                        } else {
                            progress.message.clone()
                        }),
                )
                .child(
                    div()
                        .font_family(theme::mono_font())
                        .text_xs()
                        .text_color(theme::text_muted())
                        .child(format!(
                            "Elapsed {live_elapsed_secs:.1}s  |  VRAM {:.2} GiB",
                            progress.vram_mib as f64 / 1024.0
                        )),
                ),
        );
    }
    frame
}

/// Renders the live VRAM gauge bar and 32-sample sparkline history in the sidebar.
pub fn render_vram_panel(
    vram_used_bytes: u64,
    vram_total_bytes: u64,
    history_mib: &[u64],
) -> impl IntoElement {
    let used_gib = vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gib = vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_mib = (vram_total_bytes / (1024 * 1024)).max(1);
    let frac = if vram_total_bytes > 0 {
        (vram_used_bytes as f32 / vram_total_bytes as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let bar_color = if frac >= 0.90 {
        theme::err()
    } else if frac >= 0.75 {
        theme::warn()
    } else {
        theme::ok()
    };

    let vram_label = if vram_total_bytes > 0 {
        format!(
            "{used_gib:.2} / {total_gib:.1} GiB ({:.0}%)",
            frac * 100.0
        )
    } else {
        format!("{used_gib:.2} GiB")
    };

    const SPARK_SLOTS: usize = 32;
    let mut spark = div()
        .w_full()
        .h(px(42.0))
        .px_1()
        .py_1()
        .rounded_sm()
        .bg(theme::canvas())
        .border_1()
        .border_color(theme::border())
        .flex()
        .flex_row()
        .items_end()
        .gap(px(2.0));

    let pad = SPARK_SLOTS.saturating_sub(history_mib.len());
    for _ in 0..pad {
        spark = spark.child(div().flex_1().h(px(2.0)).bg(theme::border()));
    }
    let slice_start = history_mib.len().saturating_sub(SPARK_SLOTS);
    let recent = &history_mib[slice_start..];
    let peak_mib = recent
        .iter()
        .copied()
        .max()
        .unwrap_or(1)
        .max(total_mib);
    for (idx, &mib) in recent.iter().enumerate() {
        let is_latest = idx + 1 == recent.len();
        let ratio = (mib as f32 / peak_mib as f32).clamp(0.0, 1.0);
        let h = (ratio * 32.0).max(2.0);
        let col = if is_latest {
            theme::accent()
        } else if ratio >= 0.90 {
            theme::err()
        } else if ratio >= 0.75 {
            theme::warn()
        } else {
            theme::bar_idle()
        };
        spark = spark.child(div().flex_1().h(px(h)).rounded_sm().bg(col));
    }

    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(div().text_xs().text_color(theme::text_muted()).child("VRAM"))
                .child(
                    div()
                        .font_family(theme::mono_font())
                        .text_xs()
                        .text_color(theme::text_primary())
                        .child(vram_label),
                ),
        )
        .child(
            div()
                .w_full()
                .h(px(7.0))
                .rounded_sm()
                .bg(theme::canvas())
                .border_1()
                .border_color(theme::border())
                .overflow_hidden()
                .child(div().h_full().w(relative(frac)).bg(bar_color)),
        )
        .child(spark)
}

/// Renders a 64-bar audio waveform strip with a cyan playhead sweep.
pub fn render_waveform_bars(bars: &[f32], playhead_frac: f32) -> impl IntoElement {
    let mut row = div()
        .flex_1()
        .h(px(32.0))
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(theme::canvas())
        .border_1()
        .border_color(theme::border())
        .flex()
        .flex_row()
        .items_center()
        .gap(px(2.0));

    let count = bars.len().max(1);
    for (i, &amp) in bars.iter().enumerate() {
        let pos = (i as f32 + 0.5) / count as f32;
        let active = pos <= playhead_frac;
        let h = (amp * 22.0).max(2.0);
        row = row.child(
            div()
                .flex_1()
                .h(px(h))
                .rounded_sm()
                .bg(if active {
                    theme::accent()
                } else {
                    theme::bar_idle()
                }),
        );
    }
    row
}

pub fn human_stage_title(stage: &str) -> &'static str {
    match stage {
        "loading_encoder" => "Loading encoder",
        "encoding_prompt" => "Encoding prompt",
        "encoding_images" => "Encoding input images",
        "loading_transformer" => "Loading transformer",
        "denoising" => "Denoising",
        "loading_vae" => "Decoding image",
        "decoding_video" => "Decoding video",
        "decoding_audio" => "Decoding audio",
        "switching" => "Switching model",
        "generating" => "Generating",
        _ => "Working",
    }
}
