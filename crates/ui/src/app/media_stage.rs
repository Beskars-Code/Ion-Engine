use std::sync::Arc;

use gpui::{
    Context, Div, InteractiveElement, ObjectFit, ParentElement, Pixels, RenderImage, SharedString,
    Stateful, StatefulInteractiveElement, Styled, StyledImage, Window, div, img, px,
};
use ion_engine::WorkflowArtifact;

use super::{IonStudioApp, centered};
use crate::client::JobProgressUpdate;
use crate::mesh_view::MeshModel;
use crate::theme;
use crate::ui::{self, ButtonKind};
use crate::viz;
use crate::workflow::SessionItem;

const SCRUB_TICKS: usize = 32;

impl IonStudioApp {
    pub(super) fn render_media_stage(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let height = (window.viewport_size().height * 0.52).clamp(px(180.0), px(520.0));
        let stage = div().py_6().flex().flex_col().gap_3();
        let stage = if self.running
            && self.run_kind == self.selected_kind
            && let Some(progress) = &self.progress
        {
            self.render_live_run(stage, progress, height)
        } else if let Some(item) = self.stage_item() {
            if let WorkflowArtifact::Video { fps, .. } = item.artifact {
                self.render_video_output(stage, item, fps, height, cx)
            } else if let Some(model) = &item.mesh {
                self.render_mesh_output(stage, item, model, cx)
            } else {
                stage
                    .children(
                        item.preview_image
                            .as_ref()
                            .map(|image| media_frame(image, height)),
                    )
                    .child(self.render_output_actions(item, cx))
            }
        } else {
            stage
        };
        div()
            .id("media-stage")
            .flex_1()
            .min_h_0()
            .px_6()
            .overflow_y_scroll()
            .child(centered(stage))
    }

    fn render_live_run(&self, stage: Div, progress: &JobProgressUpdate, height: Pixels) -> Div {
        let server_elapsed = progress.elapsed_ms as f64 / 1000.0;
        let live_elapsed = self.run_started_at.map_or(server_elapsed, |t| {
            t.elapsed().as_secs_f64().max(server_elapsed)
        });
        stage
            .child(viz::render_pipeline_strip(
                self.run_kind,
                self.run_has_inputs,
                self.run_has_audio,
                progress,
                live_elapsed,
            ))
            .children(
                self.live_preview
                    .as_ref()
                    .map(|image| media_frame(image, height)),
            )
            .children((!self.run_dims_label.is_empty()).then(|| {
                ui::value_text(self.run_dims_label.clone()).text_color(theme::text_muted())
            }))
    }

    fn render_video_output(
        &self,
        stage: Div,
        item: &SessionItem,
        fps: u32,
        height: Pixels,
        cx: &mut Context<Self>,
    ) -> Div {
        let frame_count = item.video_frames.len();
        let cur_idx = self.video_frame_idx.min(frame_count.saturating_sub(1));
        let frame = self
            .video_cache
            .frame(&item.id, cur_idx)
            .or(item.preview_image.as_ref());
        let mut stage = stage.children(frame.map(|image| media_frame(image, height)));
        if frame_count > 1 {
            stage = stage.child(self.render_video_transport(cur_idx, frame_count, fps, cx));
        }
        if !item.waveform_bars.is_empty() {
            let scrub_frac = if frame_count > 1 {
                cur_idx as f32 / (frame_count - 1) as f32
            } else {
                0.0
            };
            stage = stage.child(self.render_audio_strip(item, scrub_frac, cx));
        }
        stage.child(self.render_output_actions(item, cx))
    }

    fn render_mesh_output(
        &self,
        stage: Div,
        item: &SessionItem,
        model: &Arc<MeshModel>,
        cx: &mut Context<Self>,
    ) -> Div {
        self.mesh_view.update(cx, |view, cx| view.show(model, cx));
        stage
            .child(self.mesh_view.clone())
            .child(self.render_output_actions(item, cx))
    }

    fn render_audio_strip(
        &self,
        item: &SessionItem,
        scrub_frac: f32,
        cx: &mut Context<Self>,
    ) -> Div {
        let label = if self.audio_player.is_playing_item(&item.id) {
            "Stop audio"
        } else {
            "Play audio"
        };
        strip()
            .gap_3()
            .child(
                ui::button("audio-play-btn", label, ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.toggle_audio_playback(cx))),
            )
            .child(viz::render_waveform_bars(
                &item.waveform_bars,
                self.audio_playhead.unwrap_or(scrub_frac),
            ))
            .child(ui::value_text(format!("{:.2}s", item.audio_duration_secs)).flex_none())
    }

    fn render_video_transport(
        &self,
        cur_idx: usize,
        frame_count: usize,
        fps: u32,
        cx: &mut Context<Self>,
    ) -> Div {
        let step = frame_count.div_ceil(SCRUB_TICKS).max(1);
        let mut timeline = div()
            .flex_1()
            .min_w_0()
            .h(px(20.0))
            .flex()
            .items_center()
            .gap(px(2.0));
        for tick in (0..frame_count).step_by(step) {
            let at_playhead = tick <= cur_idx && cur_idx < tick + step;
            let (ink, height) = if at_playhead {
                (theme::accent(), 16.0)
            } else if tick < cur_idx {
                (theme::neutral(), 8.0)
            } else {
                (theme::bar_idle(), 8.0)
            };
            timeline = timeline.child(
                div()
                    .id(SharedString::from(format!("scrub-{tick}")))
                    .flex_1()
                    .h(px(height))
                    .rounded_sm()
                    .bg(ink)
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.scrub_video_frame(tick, cx);
                    })),
            );
        }

        let seconds = |frame: usize| frame as f64 / f64::from(fps.max(1));
        let readout = format!(
            "Frame {}/{frame_count}  {:.2}/{:.2}s",
            cur_idx + 1,
            seconds(cur_idx),
            seconds(frame_count.saturating_sub(1))
        );
        let play_label = if self.video_playing { "Pause" } else { "Play" };
        strip()
            .gap_2()
            .child(
                ui::button("video-prev-btn", "Previous", ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.step_video_frame(-1, cx))),
            )
            .child(
                ui::button("video-play-btn", play_label, ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.toggle_video_play(cx))),
            )
            .child(
                ui::button("video-next-btn", "Next", ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.step_video_frame(1, cx))),
            )
            .child(timeline)
            .child(ui::value_text(readout).flex_none().whitespace_nowrap())
    }

    fn render_output_actions(&self, item: &SessionItem, cx: &mut Context<Self>) -> Div {
        let is_image = matches!(item.artifact, WorkflowArtifact::Image { .. });
        let is_mesh = item.mesh.is_some();
        let mut actions = div().flex().items_center().gap_2().flex_wrap();
        if !item.prompt.is_empty() {
            if !self.using_mesh_views() {
                actions = actions.child(
                    ui::button("reuse-prompt-btn", "Reuse prompt", ButtonKind::Secondary)
                        .on_click(cx.listener(|this, _, _, cx| this.reuse_selected_prompt(cx))),
                );
            }
            actions = actions.child(
                ui::button("copy-prompt-btn", "Copy prompt", ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.copy_selected_prompt(cx))),
            );
        }
        if item.seed.is_some() {
            actions = actions.child(
                ui::button("reuse-seed-btn", "Reuse seed", ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.reuse_selected_seed(cx))),
            );
        }
        if !is_mesh
            && self.selected_supports_inputs()
            && (item.preview_png.is_some()
                || item.video_frames.encoded(self.video_frame_idx).is_some())
        {
            let label = if is_image {
                "Use as input"
            } else {
                "Use frame as input"
            };
            actions = actions.child(
                ui::button("use-input-btn", label, ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.use_selected_as_input(cx))),
            );
        }
        if is_image && item.preview_png.is_some() && self.input_video_model().is_some() {
            actions = actions.child(
                ui::button(
                    "animate-video-btn",
                    "Animate in Video",
                    ButtonKind::Secondary,
                )
                .on_click(cx.listener(|this, _, _, cx| this.use_image_as_keyframe(false, cx))),
            );
        }
        if is_image && item.preview_png.is_some() && self.can_set_last_frame() {
            actions = actions.child(
                ui::button("last-frame-btn", "Set last frame", ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.use_image_as_keyframe(true, cx))),
            );
        }
        let save = if is_mesh { "Save GLB" } else { "Save" };
        actions = if self.file_dialog_open {
            actions.child(ui::inert_button(save, ButtonKind::Secondary))
        } else {
            actions.child(
                ui::button("save-out-btn", save, ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.save_selected_output(cx))),
            )
        };

        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(div().text_size(px(13.0)).child(item.title()))
            .child(
                ui::ellipsized(output_meta(item))
                    .font_family(theme::mono_font())
                    .text_size(px(11.0))
                    .text_color(theme::text_muted()),
            )
            .child(actions.pt_1())
    }
}

fn strip() -> Div {
    ui::panel().px_3().py_2().flex().items_center()
}

fn media_frame(image: &Arc<RenderImage>, height: Pixels) -> Div {
    div()
        .h(height)
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .overflow_hidden()
        .child(
            img(Arc::clone(image))
                .size_full()
                .object_fit(ObjectFit::Contain),
        )
}

fn output_meta(item: &SessionItem) -> String {
    let seed = item
        .seed
        .map_or_else(String::new, |s| format!("  seed {s}"));
    let seconds = item.elapsed_ms as f64 / 1000.0;
    match &item.artifact {
        WorkflowArtifact::Image { width, height, .. } => {
            format!("{}  {width}x{height}{seed}  {seconds:.2}s", item.model_id)
        }
        WorkflowArtifact::Video {
            width,
            height,
            frames,
            fps,
            has_audio,
            ..
        } => {
            let audio = if *has_audio { "  with audio" } else { "" };
            format!(
                "{}  {width}x{height}  {frames} frames at {fps} fps{audio}{seed}  {seconds:.2}s",
                item.model_id
            )
        }
        WorkflowArtifact::Mesh {
            vertices, faces, ..
        } => {
            format!(
                "{}  {vertices} vertices  {faces} faces{seed}  {seconds:.2}s",
                item.model_id
            )
        }
        WorkflowArtifact::Text { .. } | WorkflowArtifact::Audio { .. } => String::new(),
    }
}
