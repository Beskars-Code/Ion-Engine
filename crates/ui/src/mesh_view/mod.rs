//! The 3D result view: a mesh drawn in software that the user orbits, zooms and reshades.
//!
//! Frames are drawn on a background thread, one at a time. Input that arrives while a frame
//! is being drawn only marks the view stale, so a drag never queues work or blocks the UI.
//! While the view moves, frames take one sample per pixel; once it rests, one supersampled
//! frame replaces the last of them.

mod model;
mod orbit;

use std::sync::Arc;
use std::time::Duration;

use gpui::{
    Bounds, Context, Div, InteractiveElement, IntoElement, MouseButton, MouseDownEvent,
    MouseMoveEvent, ObjectFit, ParentElement, Pixels, Point, Render, RenderImage, ScrollWheelEvent,
    StatefulInteractiveElement, Styled, StyledImage, Window, canvas, div, img, px,
};
use ion_mesh::render::{Quality, Shading};

pub use self::model::MeshModel;
use self::orbit::Orbit;
use crate::ui;

/// A frame is drawn at the view's size in device pixels, up to this many on its longer side.
const MAX_FRAME_SIDE: f32 = 1600.0;
const WHEEL_LINE_HEIGHT: f32 = 40.0;
/// How long the view must stay still before its final frame is drawn.
const REST: Duration = Duration::from_millis(120);

pub struct MeshView {
    model: Option<Arc<MeshModel>>,
    orbit: Orbit,
    shading: Shading,
    /// Width and height of the next frame in pixels. Zero until the view is laid out.
    frame_size: (u32, u32),
    frame: Option<Arc<RenderImage>>,
    /// The frame on hand shows the model that was on screen before this one.
    frame_outdated: bool,
    drag_from: Option<Point<Pixels>>,
    drawing: bool,
    /// The view changed while a frame was being drawn.
    stale: bool,
    /// Counts view changes, so a timer can tell whether the view rested since it started.
    changes: u64,
}

impl MeshView {
    pub fn new() -> Self {
        Self {
            model: None,
            orbit: Orbit::default(),
            shading: Shading::Material,
            frame_size: (0, 0),
            frame: None,
            frame_outdated: false,
            drag_from: None,
            drawing: false,
            stale: false,
            changes: 0,
        }
    }

    /// Shows `model` from the default angle. Showing the model already on screen changes nothing.
    pub fn show(&mut self, model: &Arc<MeshModel>, cx: &mut Context<Self>) {
        if self.is_showing(model) {
            return;
        }
        self.model = Some(Arc::clone(model));
        self.orbit = Orbit::default();
        self.shading = Shading::Material;
        self.drag_from = None;
        self.frame_outdated = true;
        self.redraw(cx);
    }

    fn is_showing(&self, model: &Arc<MeshModel>) -> bool {
        self.model
            .as_ref()
            .is_some_and(|shown| Arc::ptr_eq(shown, model))
    }

    /// Draws a draft of the changed view; the final frame follows once the view rests.
    fn redraw(&mut self, cx: &mut Context<Self>) {
        self.changes += 1;
        self.draw(Quality::Draft, cx);
    }

    fn draw(&mut self, quality: Quality, cx: &mut Context<Self>) {
        if self.drawing {
            self.stale = true;
            return;
        }
        let Some(model) = self.model.clone() else {
            return;
        };
        let size = self.frame_size;
        if size.0 == 0 || size.1 == 0 {
            return;
        }
        self.drawing = true;
        let (orbit, shading) = (self.orbit, self.shading);
        let drawn = Arc::clone(&model);
        let frame = cx
            .background_executor()
            .spawn(async move { drawn.draw(orbit, shading, quality, size) });
        cx.spawn(async move |this, cx| {
            let frame = frame.await;
            let _ = this.update(cx, |this, cx| this.present(&model, frame, quality, cx));
        })
        .detach();
    }

    /// Puts a finished frame on screen, unless the user moved on to another model meanwhile.
    fn present(
        &mut self,
        model: &Arc<MeshModel>,
        frame: Arc<RenderImage>,
        quality: Quality,
        cx: &mut Context<Self>,
    ) {
        self.drawing = false;
        let current = self.is_showing(model);
        // GPUI keeps a texture for every image it painted until it is told to drop it.
        let unused = if current {
            self.frame_outdated = false;
            self.frame.replace(frame)
        } else {
            Some(frame)
        };
        if let Some(unused) = unused {
            cx.drop_image(unused, None);
        }
        if self.stale {
            self.stale = false;
            self.draw(Quality::Draft, cx);
        } else if quality == Quality::Draft {
            self.finish_at_rest(cx);
        }
        cx.notify();
    }

    /// Draws the final frame if the view does not change for [`REST`].
    fn finish_at_rest(&mut self, cx: &mut Context<Self>) {
        let changes = self.changes;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(REST).await;
            let _ = this.update(cx, |this, cx| {
                if this.changes == changes {
                    this.draw(Quality::Final, cx);
                }
            });
        })
        .detach();
    }

    /// Follows the view's size on screen. Called while the window paints, so the new frame
    /// announces itself when it is ready.
    fn fit(&mut self, bounds: Bounds<Pixels>, scale_factor: f32, cx: &mut Context<Self>) {
        let (width, height) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
        let scale = scale_factor.min(MAX_FRAME_SIDE / width.max(height).max(1.0));
        let size = ((width * scale) as u32, (height * scale) as u32);
        if self.frame_size == size {
            return;
        }
        self.frame_size = size;
        self.redraw(cx);
    }

    fn set_shading(&mut self, shading: Shading, cx: &mut Context<Self>) {
        if self.shading == shading {
            return;
        }
        self.shading = shading;
        self.redraw(cx);
        cx.notify();
    }

    fn on_mouse_down(&mut self, event: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.drag_from = Some(event.position);
        if event.click_count == 2 {
            self.orbit = Orbit::default();
            self.redraw(cx);
        }
    }

    fn on_mouse_move(&mut self, event: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        let Some(from) = self.drag_from else {
            return;
        };
        if event.pressed_button != Some(MouseButton::Left) {
            self.drag_from = None;
            return;
        }
        let moved = event.position - from;
        self.drag_from = Some(event.position);
        self.orbit.turn(f32::from(moved.x), f32::from(moved.y));
        self.redraw(cx);
    }

    fn on_scroll_wheel(
        &mut self,
        event: &ScrollWheelEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let turned = event.delta.pixel_delta(px(WHEEL_LINE_HEIGHT)).y;
        self.orbit.zoom_by(f32::from(turned));
        self.redraw(cx);
        cx.stop_propagation();
    }

    /// Material or Clay, in the view's top right corner. Absent when the model has no
    /// textures, since both would draw the same picture.
    fn shading_switch(&self, cx: &mut Context<Self>) -> Option<Div> {
        if !self.model.as_ref().is_some_and(|model| model.is_textured()) {
            return None;
        }
        let choice = |id: &'static str, label: &'static str, shading: Shading| {
            ui::segment(id, label, self.shading == shading)
                .on_click(cx.listener(move |this, _, _, cx| this.set_shading(shading, cx)))
        };
        let switch = ui::segmented()
            .child(choice(
                "mesh-shading-material",
                "Material",
                Shading::Material,
            ))
            .child(choice("mesh-shading-clay", "Clay", Shading::Clay));
        Some(
            div()
                .absolute()
                .top_0()
                .right_0()
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(switch),
        )
    }
}

impl Render for MeshView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let frame = self
            .frame
            .as_ref()
            .filter(|_| !self.frame_outdated)
            .map(|frame| {
                img(Arc::clone(frame))
                    .size_full()
                    .object_fit(ObjectFit::Contain)
            });
        let release = cx.listener(|this: &mut Self, _, _, _| this.drag_from = None);
        let view = cx.entity();
        let measure = canvas(
            move |bounds, window, cx| {
                let scale_factor = window.scale_factor();
                view.update(cx, |this, cx| this.fit(bounds, scale_factor, cx));
            },
            |_, _, _, _| {},
        );
        div()
            .id("mesh-view")
            .relative()
            .flex_1()
            .min_h_0()
            .overflow_hidden()
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .on_mouse_up(MouseButton::Left, release)
            .on_scroll_wheel(cx.listener(Self::on_scroll_wheel))
            .child(measure.absolute().size_full())
            .children(frame)
            .children(self.shading_switch(cx))
    }
}
