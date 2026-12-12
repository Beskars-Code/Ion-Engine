use std::cmp::Ordering;

use gpui::{Div, ParentElement, Styled, div, px, relative};
use ion_model::ModelKind;

use crate::client::JobProgressUpdate;
use crate::theme;
use crate::ui::{self, Tone};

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
            s.push(("loading_vae", "Image VAE"));
            s.push(("saving", "Saving"));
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
            s.push(("saving", "Saving"));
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
        "saving" => "saving",
        _ => "encoding_prompt",
    }
}

fn overall_progress_fraction(
    kind: ModelKind,
    has_inputs: bool,
    has_audio: bool,
    progress: &JobProgressUpdate,
) -> f32 {
    match progress.stage.as_str() {
        "saving" => return 0.99,
        "switching" => return 0.0,
        "generating" => return 0.35,
        _ => {}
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
        format!("{}/{} steps  ", progress.step, progress.total_steps)
    } else {
        String::new()
    };
    if progress.message.contains("ms/step") {
        readout.push_str(&format!("  {}", progress.message));
    }
    readout.push_str(&format!("{live_elapsed_secs:.1}s"));
    if progress.vram_mib > 0 {
        readout.push_str(&format!("  {:.2} GiB", progress.vram_mib as f64 / 1024.0));
    }
    readout
}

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
        "saving" => "Saving",
        _ => "Working",
    }
}
