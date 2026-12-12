//! Live engine visualization components for Ion Studio (pipeline stage track,
//! live denoising preview canvas, and waveform display).

use std::cmp::Ordering;
use std::sync::Arc;

use gpui::{
    Div, ObjectFit, ParentElement, RenderImage, Styled, StyledImage, div, img, px,
    relative,
};
use ion_model::ModelKind;

use crate::client::JobProgressUpdate;
use crate::theme;
use crate::ui::{self, Tone};

/// Maps a server progress stage string onto the ordered pipeline stages for the
/// current model kind so the live stage strip shows done, active and pending clearly.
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
        ModelKind::Mesh => vec![
            ("encoding_prompt", "Encode"),
            ("sampling_structure", "Structure"),
            ("decoding_structure", "Coarse shape"),
            ("sampling_shape", "Shape"),
            ("decoding_shape", "Geometry"),
            ("sampling_texture", "Texture"),
            ("decoding_texture", "Materials"),
            ("building_mesh", "Mesh"),
            ("baking_texture", "Bake"),
        ],
    }
}

fn canonical_stage_key(stage: &str) -> &'static str {
    match stage {
        "loading_encoder" | "encoding_prompt" | "removing_background" => "encoding_prompt",
        "encoding_images" => "encoding_images",
        "loading_transformer" => "loading_transformer",
        "denoising" => "denoising",
        "loading_vae" => "loading_vae",
        "decoding_video" => "decoding_video",
        "decoding_audio" => "decoding_audio",
        "sampling_structure" => "sampling_structure",
        "decoding_structure" => "decoding_structure",
        "sampling_shape" => "sampling_shape",
        "decoding_shape" => "decoding_shape",
        "sampling_texture" => "sampling_texture",
        "decoding_texture" => "decoding_texture",
        "building_mesh" => "building_mesh",
        "baking_texture" => "baking_texture",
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
    let sub = if is_stepped(key) && progress.total_steps > 0 {
        (progress.step as f32 / progress.total_steps as f32).clamp(0.0, 1.0)
    } else if progress.stage == "loading_encoder" {
        0.25
    } else {
        0.5
    };
    ((active_idx as f32 + sub) / n).clamp(0.04, 0.99)
}

/// Stages that count steps: their progress and readout follow `step` of `total_steps`.
fn is_stepped(stage: &str) -> bool {
    matches!(
        stage,
        "denoising"
            | "sampling_structure"
            | "sampling_shape"
            | "decoding_shape"
            | "sampling_texture"
            | "decoding_texture"
    )
}

/// Renders the live pipeline stage strip, progress bar, and step and time readout.
pub fn render_pipeline_strip(
    kind: ModelKind,
    has_inputs: bool,
    has_audio: bool,
    progress: &JobProgressUpdate,
    live_elapsed_secs: f64,
) -> Div {
    let fraction = overall_progress_fraction(kind, has_inputs, has_audio, progress);
    ui::panel()
        .flex_none()
        .px_3()
        .py_2()
        .flex()
        .flex_col()
        .gap_2()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .child(stage_pills(kind, has_inputs, has_audio, &progress.stage))
                .child(
                    ui::value_text(strip_readout(progress, live_elapsed_secs))
                        .flex_none()
                        .whitespace_nowrap(),
                ),
        )
        .child(
            div()
                .w_full()
                .h(px(4.0))
                .rounded_full()
                .bg(theme::track())
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(relative(fraction))
                        .rounded_full()
                        .bg(theme::info()),
                ),
        )
}

fn stage_pills(kind: ModelKind, has_inputs: bool, has_audio: bool, stage: &str) -> Div {
    let pills = div()
        .flex_1()
        .min_w_0()
        .flex()
        .items_center()
        .gap(px(6.0))
        .flex_wrap();
    if stage == "switching" {
        return pills.child(ui::pill("Switching model", Tone::Info));
    }
    let stages = pipeline_stages(kind, has_inputs, has_audio);
    let key = canonical_stage_key(stage);
    let active = stages.iter().position(|(k, _)| *k == key).unwrap_or(0);
    pills.children(stages.iter().enumerate().map(|(index, &(_, label))| {
        let tone = match index.cmp(&active) {
            Ordering::Less => Tone::Ok,
            Ordering::Equal => Tone::Info,
            Ordering::Greater => Tone::Neutral,
        };
        ui::pill(label, tone)
    }))
}

fn strip_readout(progress: &JobProgressUpdate, live_elapsed_secs: f64) -> String {
    let mut readout = if is_stepped(&progress.stage) && progress.total_steps > 0 {
        format!("Step {}/{}", progress.step, progress.total_steps)
    } else {
        human_stage_title(&progress.stage).to_owned()
    };
    if progress.message.contains("ms/step") {
        readout.push_str(&format!("  {}", progress.message));
    }
    readout.push_str(&format!("  {live_elapsed_secs:.1}s"));
    if progress.vram_mib > 0 {
        readout.push_str(&format!("  {:.2} GiB", progress.vram_mib as f64 / 1024.0));
    }
    readout
}

/// Renders the live denoising `x0_hat` preview stage while a media job is running.
pub fn render_live_generation_stage(
    kind: ModelKind,
    progress: &JobProgressUpdate,
    live_preview: Option<&Arc<RenderImage>>,
    dims_label: &str,
) -> Div {
    let frame = ui::panel()
        .flex_1()
        .min_h_0()
        .min_w_0()
        .flex()
        .flex_col()
        .overflow_hidden()
        .child(
            div()
                .h(px(40.0))
                .flex_none()
                .px_3()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .border_b_1()
                .border_color(theme::hairline())
                .child(ui::panel_title(live_title(kind, progress, live_preview.is_some())))
                .child(ui::value_text(dims_label.to_owned()).flex_none()),
        );
    let body = div()
        .flex_1()
        .min_h_0()
        .min_w_0()
        .flex()
        .items_center()
        .justify_center()
        .p_3()
        .bg(theme::canvas())
        .overflow_hidden();
    let Some(preview) = live_preview else {
        return frame.child(
            body.text_size(px(13.0))
                .text_color(theme::text_secondary())
                .child(progress.message.clone()),
        );
    };
    frame.child(
        body.child(
            img(Arc::clone(preview))
                .size_full()
                .object_fit(ObjectFit::Contain)
                .rounded_sm(),
        ),
    )
}

fn live_title(kind: ModelKind, progress: &JobProgressUpdate, has_preview: bool) -> &'static str {
    let decoding = matches!(
        progress.stage.as_str(),
        "loading_vae" | "decoding_video" | "decoding_audio"
    );
    match (has_preview, decoding, kind) {
        (false, ..) => human_stage_title(&progress.stage),
        (true, true, _) => "Decoding final output",
        (true, false, ModelKind::Video) => "Live latent filmstrip",
        (true, false, ModelKind::Mesh) => "Coarse shape",
        (true, false, _) => "Live latent preview",
    }
}

/// Renders the audio waveform strip. The bar under the playhead is the only brand-red one.
pub fn render_waveform_bars(bars: &[f32], playhead_frac: f32) -> Div {
    let last = bars.len().saturating_sub(1);
    let playhead = ((playhead_frac.clamp(0.0, 1.0) * bars.len() as f32) as usize).min(last);
    div()
        .flex_1()
        .min_w_0()
        .h(px(28.0))
        .flex()
        .items_center()
        .gap(px(2.0))
        .children(bars.iter().enumerate().map(|(index, &amplitude)| {
            let ink = match index.cmp(&playhead) {
                Ordering::Less => theme::neutral(),
                Ordering::Equal => theme::accent(),
                Ordering::Greater => theme::bar_idle(),
            };
            div()
                .flex_1()
                .h(px((amplitude * 22.0).max(2.0)))
                .rounded_sm()
                .bg(ink)
        }))
}

pub fn human_stage_title(stage: &str) -> &'static str {
    match stage {
        "loading_encoder" => "Loading encoder",
        "encoding_prompt" => "Encoding prompt",
        "encoding_images" => "Encoding input images",
        "removing_background" => "Removing background",
        "loading_transformer" => "Loading transformer",
        "denoising" => "Denoising",
        "loading_vae" => "Decoding image",
        "decoding_video" => "Decoding video",
        "decoding_audio" => "Decoding audio",
        "sampling_structure" => "Sampling structure",
        "decoding_structure" => "Decoding structure",
        "sampling_shape" => "Sampling shape",
        "decoding_shape" => "Decoding shape",
        "sampling_texture" => "Sampling texture",
        "decoding_texture" => "Decoding texture",
        "building_mesh" => "Building mesh",
        "baking_texture" => "Baking textures",
        "switching" => "Switching model",
        "generating" => "Generating",
        _ => "Working",
    }
}
