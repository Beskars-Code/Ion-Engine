use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;

use gpui::{
    App, AvailableSpace, Bounds, Element, ElementId, GlobalElementId, InspectorElementId,
    IntoElement, LayoutId, Pixels, SharedString, Size, TextRun, TextStyle, Window, WrappedLine, px,
};

#[derive(Clone)]
pub struct CachedText {
    text: SharedString,
    runs: Option<Arc<[TextRun]>>,
    max_width: Option<Pixels>,
    layout: Rc<RefCell<VecDeque<ShapedText>>>,
}

struct ShapedText {
    width: Option<Pixels>,
    rem: Pixels,
    style: TextStyle,
    size: Size<Pixels>,
    lines: Vec<WrappedLine>,
}

impl CachedText {
    pub fn plain(text: impl Into<SharedString>) -> Self {
        Self {
            text: text.into(),
            runs: None,
            max_width: None,
            layout: Rc::default(),
        }
    }

    pub fn styled(text: impl Into<SharedString>, runs: Vec<TextRun>) -> Self {
        Self {
            runs: Some(runs.into()),
            ..Self::plain(text)
        }
    }

    pub fn max_width(mut self, width: Pixels) -> Self {
        self.max_width = Some(width);
        self
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl IntoElement for CachedText {
    type Element = Self;

    fn into_element(self) -> Self {
        self
    }
}

impl Element for CachedText {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        _cx: &mut App,
    ) -> (LayoutId, ()) {
        let text = self.clone();
        let style = window.text_style();
        let rem = window.rem_size();
        let font_size = style.font_size.to_pixels(rem);
        let line_height = style.line_height.to_pixels(font_size.into(), rem);
        let id = window.request_measured_layout(
            Default::default(),
            move |known, available, window, _| {
                let available_width = known.width.or(match available.width {
                    AvailableSpace::Definite(width) => Some(width),
                    _ => None,
                });
                let width = match (available_width, text.max_width) {
                    (Some(width), Some(max)) => Some(width.min(max)),
                    (available, max) => available.or(max),
                };
                let mut cache = text.layout.borrow_mut();
                if let Some(index) = cache.iter().position(|shaped| {
                    shaped.width == width && shaped.rem == rem && shaped.style == style
                }) {
                    cache.rotate_left(index);
                    return cache[0].size;
                }
                let base_run = [style.to_run(text.text.len())];
                let lines: Vec<_> = window
                    .text_system()
                    .shape_text(
                        text.text.clone(),
                        font_size,
                        text.runs.as_deref().unwrap_or(&base_run),
                        width,
                        None,
                    )
                    .unwrap_or_default()
                    .into_iter()
                    .collect();
                let mut size = Size::<Pixels>::default();
                for line in &lines {
                    let line_size = line.size(line_height);
                    size.width = size.width.max(line_size.width.ceil());
                    size.height += line_size.height;
                }
                if let Some(width) = width {
                    size.width = size.width.min(width.max(px(0.0)));
                }
                cache.truncate(1);
                cache.push_front(ShapedText {
                    width,
                    rem,
                    style: style.clone(),
                    size,
                    lines,
                });
                size
            },
        );
        (id, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _: &mut (),
        _window: &mut Window,
        _cx: &mut App,
    ) {
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        let cache = self.layout.borrow();
        let Some(shaped) = cache.front() else {
            return;
        };
        let style = &shaped.style;
        let font_size = style.font_size.to_pixels(shaped.rem);
        let line_height = style.line_height.to_pixels(font_size.into(), shaped.rem);
        let mut origin = bounds.origin;
        for line in &shaped.lines {
            let _ = line.paint_background(
                origin,
                line_height,
                style.text_align,
                Some(bounds),
                window,
                cx,
            );
            let _ = line.paint(
                origin,
                line_height,
                style.text_align,
                Some(bounds),
                window,
                cx,
            );
            origin.y += line.size(line_height).height;
        }
    }
}
