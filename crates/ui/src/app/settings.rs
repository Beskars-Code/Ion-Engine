use gpui::{
    Context, Div, InteractiveElement, ParentElement, SharedString, Stateful,
    StatefulInteractiveElement, Styled, div, px,
};
use ion_engine::media::blip3d::sampler::{ConditionKind, SamplerPreset};
use ion_engine::media::mesh::MESH_TEXTURE_SIZES;
use ion_model::{ModelCapability, ModelKind};

use super::IonStudioApp;
use super::composer::footer_chip;
use crate::draft::{
    CHAT_CONTEXT_PRESETS, CHAT_MAX_TOKEN_PRESETS, CHAT_REASONING_PRESETS, CHAT_TEMP_PRESETS,
    IMAGE_RESOLUTIONS, MESH_FACE_PRESETS, MESH_STAGES, MESH_STEP_PRESETS, VIDEO_FRAME_PRESETS,
    VIDEO_RESOLUTIONS,
};
use crate::theme;
use crate::ui::{self, ButtonKind};

const OPTION_CHIP_HEIGHT: f32 = 30.0;
const STAGE_ROW_HEIGHT: f32 = 36.0;
const GUIDANCE_INPUT_WIDTH: f32 = 64.0;

impl IonStudioApp {
    pub(super) fn render_settings_chip(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let summary = self.draft().compact_summary(
            self.selected_kind,
            self.selected_has_capability(ModelCapability::Audio),
        );
        let chip = footer_chip("settings-chip", self.show_settings)
            .w(px(248.0))
            .min_w_0()
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_settings = !this.show_settings;
                cx.notify();
            }))
            .child(
                div().flex_1().min_w_0().child(
                    ui::ellipsized(summary)
                        .font_family(theme::mono_font())
                        .text_color(theme::text_muted()),
                ),
            );
        if self.show_settings {
            return chip.child(ui::caret_up());
        }
        chip.child(ui::caret())
    }

    pub(super) fn render_settings(&self, cx: &mut Context<Self>) -> Div {
        let section = div()
            .p_3()
            .flex()
            .flex_col()
            .gap_2()
            .border_b_1()
            .border_color(theme::hairline());
        if self.selected_kind == ModelKind::Text {
            return section
                .child(self.render_chat_knobs(cx))
                .child(self.render_chat_engine_knobs(cx));
        }
        if self.selected_kind == ModelKind::Mesh {
            return section.child(self.render_mesh_knobs(cx));
        }
        section
            .child(knob_row().child(self.render_size_knob(cx)).child(
                ui::button("model-defaults", "Reset defaults", ButtonKind::Secondary).on_click(
                    cx.listener(|this, _, _, cx| {
                        if let Some(model) = this.selected_model().cloned() {
                            this.draft_mut().apply_media_defaults(&model);
                            cx.notify();
                        }
                    }),
                ),
            ))
            .child(self.render_sampling_knobs(cx))
            .children(self.render_lora_knob(cx))
            .child(self.render_negative_knob(cx))
    }

    fn render_mesh_knobs(&self, cx: &mut Context<Self>) -> Div {
        let d = self.draft();
        let mut faces = ui::segmented();
        for &count in MESH_FACE_PRESETS {
            faces = faces.child(
                ui::segment(
                    SharedString::from(format!("mesh-faces-{count}")),
                    format!("{}k", count / 1000),
                    d.target_faces == count,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.draft_mut().target_faces = count;
                    cx.notify();
                })),
            );
        }
        let mut textures = ui::segmented();
        for size in MESH_TEXTURE_SIZES {
            textures = textures.child(
                ui::segment(
                    SharedString::from(format!("mesh-texture-{size}")),
                    format!("{}K", size / 1024),
                    d.texture_size == size,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.draft_mut().texture_size = size;
                    cx.notify();
                })),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                knob_row()
                    .child(self.render_seed_knob(cx))
                    .child(knob("Faces").child(faces))
                    .child(knob("Texture size").child(textures)),
            )
            .child(self.render_stage_knobs(cx))
    }

    fn render_stage_knobs(&self, cx: &mut Context<Self>) -> Div {
        let kind = if self.using_mesh_views() {
            ConditionKind::Image
        } else {
            ConditionKind::Text
        };
        let sampler = self.draft().mesh_sampler;
        let mut names = stage_column().child(stage_header(""));
        let mut steps = stage_column().child(stage_header("Steps"));
        let mut guidance = stage_column().child(stage_header("Guidance"));
        for ((stage, label), input) in MESH_STAGES.into_iter().zip(&self.guidance_inputs) {
            let preset = SamplerPreset::released(stage, kind);
            input.update(cx, |ti, cx| {
                ti.set_placeholder(preset.guidance.to_string(), cx);
            });
            let chosen = sampler.stage(stage).steps.unwrap_or(preset.steps);
            let mut choices = ui::segmented();
            for &count in MESH_STEP_PRESETS {
                choices = choices.child(
                    ui::segment(
                        SharedString::from(format!("mesh-steps-{label}-{count}")),
                        count.to_string(),
                        chosen == count,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.draft_mut().mesh_sampler.stage_mut(stage).steps =
                            (count != preset.steps).then_some(count);
                        cx.notify();
                    })),
                );
            }
            names = names.child(stage_cell().child(ui::field_label(label)));
            steps = steps.child(stage_cell().child(choices));
            guidance = guidance.child(
                stage_cell()
                    .w(px(GUIDANCE_INPUT_WIDTH))
                    .child(div().w_full().child(input.clone())),
            );
        }
        div()
            .flex()
            .gap_4()
            .child(names)
            .child(steps)
            .child(guidance)
    }

    fn render_chat_knobs(&self, cx: &mut Context<Self>) -> Div {
        let d = self.draft();
        let mut tokens = ui::segmented();
        for &n in CHAT_MAX_TOKEN_PRESETS {
            tokens = tokens.child(
                ui::segment(
                    SharedString::from(format!("chat-tok-{n}")),
                    n.to_string(),
                    d.max_tokens == n,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.draft_mut().max_tokens = n;
                    cx.notify();
                })),
            );
        }
        let mut temperatures = ui::segmented();
        for &t in CHAT_TEMP_PRESETS {
            temperatures = temperatures.child(
                ui::segment(
                    SharedString::from(format!("chat-temp-{}", (t * 10.0) as u32)),
                    format!("{t:.1}"),
                    (d.temperature - t).abs() < 0.05,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.draft_mut().temperature = t;
                    cx.notify();
                })),
            );
        }
        let mut reasoning = ui::segmented();
        for &(val, label) in CHAT_REASONING_PRESETS {
            reasoning = reasoning.child(
                ui::segment(
                    SharedString::from(format!("chat-reason-{val}")),
                    label,
                    d.reasoning_effort == val,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.draft_mut().reasoning_effort = val;
                    cx.notify();
                })),
            );
        }
        knob_row()
            .child(knob("Max tokens").child(tokens))
            .child(knob("Temperature").child(temperatures))
            .child(knob("Reasoning").child(reasoning))
    }

    fn render_chat_engine_knobs(&self, cx: &mut Context<Self>) -> Div {
        let d = self.draft();
        let mut contexts = ui::segmented();
        for &(label, ctx_tok) in CHAT_CONTEXT_PRESETS {
            contexts = contexts.child(
                ui::segment(
                    SharedString::from(format!("chat-ctx-{ctx_tok}")),
                    label,
                    d.context_tokens == ctx_tok,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    let dr = this.draft_mut();
                    dr.context_tokens = ctx_tok;
                    dr.text_engine_synced = true;
                    cx.notify();
                })),
            );
        }
        let spec_label = if d.speculate {
            "DFlash2 on"
        } else {
            "DFlash2 off"
        };
        let ple_label = if d.preload_ple {
            "PLE preload on"
        } else {
            "PLE preload off"
        };
        let mut row = knob_row()
            .child(knob("Context").child(contexts))
            .child(
                option_chip("toggle-dflash2", d.speculate)
                    .child(spec_label)
                    .on_click(cx.listener(|this, _, _, cx| {
                        let dr = this.draft_mut();
                        dr.speculate = !dr.speculate;
                        dr.text_engine_synced = true;
                        cx.notify();
                    })),
            )
            .child(
                option_chip("toggle-ple", d.preload_ple)
                    .child(ple_label)
                    .on_click(cx.listener(|this, _, _, cx| {
                        let dr = this.draft_mut();
                        dr.preload_ple = !dr.preload_ple;
                        dr.text_engine_synced = true;
                        cx.notify();
                    })),
            );
        if self.text_engine_dirty() && !self.running && !self.switching {
            row = row.child(
                ui::button("chat-engine-apply", "Apply & reload", ButtonKind::Secondary).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.load_selected_now(cx);
                    }),
                ),
            );
        }
        row
    }

    fn render_size_knob(&self, cx: &mut Context<Self>) -> Div {
        let d = self.draft();
        let sizes = if self.selected_kind == ModelKind::Video {
            VIDEO_RESOLUTIONS
        } else {
            IMAGE_RESOLUTIONS
        };
        let mut choices = ui::segmented();
        if let Some(defaults) = self
            .selected_model()
            .and_then(|model| model.defaults.as_ref())
            && let (Some(width), Some(height)) = (defaults.width, defaults.height)
        {
            choices = choices.child(
                ui::segment(
                    "res-default",
                    format!("{width}x{height}"),
                    d.width == width && d.height == height,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    let draft = this.draft_mut();
                    draft.width = width;
                    draft.height = height;
                    cx.notify();
                })),
            );
        }
        for &size in sizes {
            if self
                .selected_model()
                .and_then(|model| model.defaults.as_ref())
                .is_some_and(|d| d.width == Some(size.width) && d.height == Some(size.height))
            {
                continue;
            }
            choices = choices.child(
                ui::segment(
                    SharedString::from(format!("res-{}-{}", size.width, size.height)),
                    size.label,
                    d.width == size.width && d.height == size.height,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    let draft = this.draft_mut();
                    draft.width = size.width;
                    draft.height = size.height;
                    cx.notify();
                })),
            );
        }
        knob("Size").child(choices)
    }

    fn render_lora_knob(&self, cx: &mut Context<Self>) -> Option<Div> {
        let model = self.selected_model()?;
        if model.loras.is_empty() && self.draft().lora.is_none() {
            return None;
        }
        let selected = self.draft().lora.as_deref();
        let mut choices = ui::segmented()
            .h_auto()
            .min_w_0()
            .flex_1()
            .flex_wrap()
            .child(
                ui::segment("lora-none", "None", selected.is_none())
                    .h(px(26.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.draft_mut().lora = None;
                        cx.notify();
                    })),
            );
        let default = model.defaults.as_ref().and_then(|d| d.lora.as_ref());
        for name in model.loras.iter().chain(
            default
                .filter(|name| !name.eq_ignore_ascii_case("none") && !model.loras.contains(name)),
        ) {
            let current = Some(name.as_str()) == selected;
            let name = name.clone();
            choices = choices.child(
                ui::segment(
                    SharedString::from(format!("lora-{name}")),
                    name.clone(),
                    current,
                )
                .h(px(26.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.draft_mut().lora = Some(name.clone());
                    cx.notify();
                })),
            );
        }
        Some(knob("LoRA").child(choices))
    }

    fn render_sampling_knobs(&self, cx: &mut Context<Self>) -> Div {
        let d = self.draft();
        let kind = self.selected_kind;
        let mut row = knob_row()
            .child(self.render_steps_knob(cx))
            .child(self.render_guidance_knob(cx));
        if kind == ModelKind::Video {
            row = row.child(self.render_frames_knob(cx));
        }
        if kind == ModelKind::Video && self.selected_has_capability(ModelCapability::Audio) {
            let label = if d.audio { "Audio on" } else { "Audio off" };
            row = row.child(option_chip("toggle-audio", d.audio).child(label).on_click(
                cx.listener(|this, _, _, cx| {
                    this.draft_mut().audio = !this.draft().audio;
                    cx.notify();
                }),
            ));
        }
        row.child(self.render_seed_knob(cx))
    }

    fn render_steps_knob(&self, cx: &mut Context<Self>) -> Div {
        knob("Steps")
            .child(
                ui::button("steps-dec", "-", ButtonKind::Secondary).on_click(cx.listener(
                    |this, _, _, cx| {
                        let s = &mut this.draft_mut().steps;
                        *s = if *s > 12 {
                            s.saturating_sub(4)
                        } else {
                            (*s).saturating_sub(1).max(1)
                        };
                        cx.notify();
                    },
                )),
            )
            .child(mono_value(self.draft().steps.to_string()))
            .child(
                ui::button("steps-inc", "+", ButtonKind::Secondary).on_click(cx.listener(
                    |this, _, _, cx| {
                        let s = &mut this.draft_mut().steps;
                        *s = if *s >= 12 {
                            (*s + 4).min(100)
                        } else {
                            (*s + 1).min(100)
                        };
                        cx.notify();
                    },
                )),
            )
    }

    fn render_guidance_knob(&self, cx: &mut Context<Self>) -> Div {
        knob("Guidance")
            .child(
                ui::button("cfg-dec", "-", ButtonKind::Secondary).on_click(cx.listener(
                    |this, _, _, cx| {
                        let g = &mut this.draft_mut().guidance;
                        *g = ((*g - 0.5) * 2.0).round() / 2.0;
                        *g = g.max(1.0);
                        cx.notify();
                    },
                )),
            )
            .child(mono_value(format!("{:.1}", self.draft().guidance)))
            .child(
                ui::button("cfg-inc", "+", ButtonKind::Secondary).on_click(cx.listener(
                    |this, _, _, cx| {
                        let g = &mut this.draft_mut().guidance;
                        *g = ((*g + 0.5) * 2.0).round() / 2.0;
                        *g = g.min(12.0);
                        cx.notify();
                    },
                )),
            )
    }

    fn render_frames_knob(&self, cx: &mut Context<Self>) -> Div {
        let frames = self.draft().frames;
        let mut choices = ui::segmented();
        for &f in VIDEO_FRAME_PRESETS {
            choices = choices.child(
                ui::segment(
                    SharedString::from(format!("vid-f-{f}")),
                    f.to_string(),
                    frames == f,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.draft_mut().frames = f;
                    cx.notify();
                })),
            );
        }
        knob("Frames").child(choices)
    }

    fn render_seed_knob(&self, cx: &mut Context<Self>) -> Div {
        knob("Seed")
            .child(div().w(px(116.0)).child(self.seed_input.clone()))
            .children((!self.draft().seed_text.is_empty()).then(|| {
                ui::button("seed-rand", "Clear", ButtonKind::Ghost).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.draft_mut().seed_text.clear();
                        this.seed_input.update(cx, |ti, cx| ti.clear(cx));
                        cx.notify();
                    },
                ))
            }))
    }

    fn render_negative_knob(&self, cx: &mut Context<Self>) -> Div {
        knob("Negative prompt")
            .child(div().flex_1().min_w_0().child(self.negative_input.clone()))
            .child(
                ui::button("neg-clear", "Clear", ButtonKind::Ghost).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.draft_mut().negative_prompt.clear();
                        this.negative_input.update(cx, |ti, cx| ti.clear(cx));
                        cx.notify();
                    },
                )),
            )
    }
}

fn knob_row() -> Div {
    div().flex().items_center().gap_x_4().gap_y_2().flex_wrap()
}

fn knob(label: &'static str) -> Div {
    div()
        .flex()
        .items_center()
        .gap_2()
        .child(ui::field_label(label))
}

fn stage_column() -> Div {
    div().flex().flex_col().gap_1()
}

fn stage_header(label: &'static str) -> Div {
    div()
        .h(px(16.0))
        .flex()
        .items_center()
        .child(ui::field_label(label))
}

fn stage_cell() -> Div {
    div().h(px(STAGE_ROW_HEIGHT)).flex().items_center()
}

fn mono_value(value: String) -> Div {
    ui::value_text(value)
        .min_w(px(32.0))
        .flex()
        .justify_center()
}

fn option_chip(id: &'static str, on: bool) -> Stateful<Div> {
    let chip = div()
        .id(id)
        .h(px(OPTION_CHIP_HEIGHT))
        .px_3()
        .flex()
        .flex_none()
        .items_center()
        .rounded_md()
        .border_1()
        .text_size(px(12.0))
        .whitespace_nowrap()
        .cursor_pointer();
    if on {
        return chip
            .bg(theme::surface_elevated())
            .border_color(theme::border_strong())
            .text_color(theme::text_primary());
    }
    chip.bg(theme::input_bg())
        .border_color(theme::border())
        .text_color(theme::text_secondary())
        .hover(|style| {
            style
                .border_color(theme::border_strong())
                .text_color(theme::text_primary())
        })
}
