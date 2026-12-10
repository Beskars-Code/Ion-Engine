//! The composer's model chip and the menu it opens: every model by kind, with load and unload.

use gpui::{
    Context, Div, InteractiveElement, IntoElement, MouseButton, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, deferred, div, px, relative,
};
use ion_model::ModelKind;

use super::composer::footer_chip;
use super::{IonStudioApp, VIEWS};
use crate::client::ServedModel;
use crate::theme;
use crate::ui::{self, ButtonKind, Tone};

const CHIP_MAX_WIDTH: f32 = 300.0;
const MENU_WIDTH: f32 = 420.0;
const MENU_MAX_HEIGHT: f32 = 460.0;
/// Window height the menu leaves free: the composer footer under it and a gap above it.
const MENU_CLEARANCE: f32 = 96.0;

impl IonStudioApp {
    /// Picks the model for the next run. Picking never loads it.
    pub(super) fn render_model_picker(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let chosen = !self.selected_model_id.is_empty();
        let loaded = chosen && self.resident_model_id(cx) == self.selected_model_id;
        let name = if chosen {
            self.selected_model_id.clone()
        } else {
            "No model".to_owned()
        };
        let mut chip = footer_chip("model-picker", self.show_model_menu)
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_model_menu = !this.show_model_menu;
                cx.notify();
            }))
            .child(ui::status_dot(if loaded {
                Tone::Ok
            } else {
                Tone::Neutral
            }))
            .child(ui::ellipsized(name));
        if self.connected && chosen && !loaded {
            chip = chip.child(ui::field_label("loads on run").flex_none());
        }
        let menu = self
            .show_model_menu
            .then(|| deferred(self.model_menu(window, cx)).with_priority(1));
        div()
            .relative()
            .flex_1()
            .min_w_0()
            .max_w(px(CHIP_MAX_WIDTH))
            .child(chip.child(ui::caret()))
            .children(menu)
    }

    /// Opens upward from the chip, which sits at the bottom of the window.
    fn model_menu(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let mut list = div()
            .id("model-menu-list")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(2.0));
        for (kind, label) in VIEWS {
            let mut group = self
                .models
                .iter()
                .filter(|model| model.kind.unwrap_or(ModelKind::Text) == kind)
                .peekable();
            if group.peek().is_none() {
                continue;
            }
            list = list.child(div().px_2().pt_2().pb_1().child(ui::field_label(label)));
            for model in group {
                list = list.child(self.model_option(model, cx));
            }
        }
        let room = window.viewport_size().height - px(MENU_CLEARANCE);
        div()
            .absolute()
            .bottom(relative(1.0))
            .left_0()
            .mb_1()
            .w(px(MENU_WIDTH))
            .max_h(room.min(px(MENU_MAX_HEIGHT)))
            .p_1()
            .flex()
            .flex_col()
            .rounded_lg()
            .bg(theme::surface())
            .border_1()
            .border_color(theme::border())
            .shadow_lg()
            .occlude()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(list)
            .children(self.model_menu_actions(cx))
    }

    fn model_option(&self, model: &ServedModel, cx: &mut Context<Self>) -> impl IntoElement {
        let id = model.id.clone();
        let selected = model.id == self.selected_model_id;
        let loaded = model.id == self.resident_model_id(cx);
        let ink = if selected {
            theme::text_primary()
        } else {
            theme::text_secondary()
        };
        let mut option = div()
            .id(SharedString::from(format!("model-option-{id}")))
            .h(px(32.0))
            .flex_none()
            .px_2()
            .flex()
            .items_center()
            .gap_2()
            .rounded_md()
            .text_size(px(12.0))
            .text_color(ink)
            .cursor_pointer()
            .hover(|style| {
                style
                    .bg(theme::surface_elevated())
                    .text_color(theme::text_primary())
            })
            .on_click(cx.listener(move |this, _, window, cx| {
                this.select_model_ui(id.clone(), cx);
                this.focus_prompt(window, cx);
            }))
            .child(ui::ellipsized(model.id.clone()));
        if selected {
            option = option.bg(theme::input_bg());
        }
        if loaded {
            option = option.child(ui::pill("Loaded", Tone::Ok));
        }
        option
    }

    /// Loading and unloading by hand. Absent when neither applies.
    fn model_menu_actions(&self, cx: &mut Context<Self>) -> Option<Div> {
        let resident = self.resident_model_id(cx);
        let can_load = !self.selected_model_id.is_empty() && resident != self.selected_model_id;
        let can_unload = !resident.is_empty();
        if !can_load && !can_unload {
            return None;
        }
        let mut actions = div()
            .mt_1()
            .p_1()
            .border_t_1()
            .border_color(theme::hairline())
            .flex()
            .items_center()
            .justify_end()
            .gap_2();
        if can_unload {
            actions = actions.child(
                ui::button("menu-unload", "Unload", ButtonKind::Ghost)
                    .on_click(cx.listener(|this, _, _, cx| this.unload_gpu_model(cx))),
            );
        }
        if can_load {
            actions = actions.child(
                ui::button("menu-load", "Load now", ButtonKind::Secondary)
                    .on_click(cx.listener(|this, _, _, cx| this.load_selected_now(cx))),
            );
        }
        Some(actions)
    }
}
