mod editing;
mod ime;
mod layout;

use layout::{LaidOutParagraph, TextElement};

use std::ops::Range;
use std::time::Instant;

use gpui::{
    App, AvailableSpace, Bounds, ClipboardItem, ContentMask, Context, CursorStyle, Element,
    ElementId, ElementInputHandler, Entity, EntityInputHandler, EventEmitter, FocusHandle,
    Focusable, GlobalElementId, InteractiveElement, IntoElement, KeyBinding, LayoutId, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, PaintQuad, ParentElement, Pixels, Point, Render,
    ScrollWheelEvent, SharedString, Size, Style, Styled, TextAlign, TextRun, UTF16Selection,
    UnderlineStyle, Window, WrappedLine, actions, div, fill, point, px, relative, size,
};

use crate::theme;

actions!(
    ion_text_input,
    [
        Backspace,
        Delete,
        DeleteWordLeft,
        DeleteWordRight,
        Left,
        Right,
        Up,
        Down,
        SelectLeft,
        SelectRight,
        SelectUp,
        SelectDown,
        WordLeft,
        WordRight,
        SelectWordLeft,
        SelectWordRight,
        Home,
        End,
        SelectHome,
        SelectEnd,
        SelectAll,
        Copy,
        Cut,
        Paste,
        Submit,
        Newline,
        Blur,
    ]
);

pub fn register_keybindings(cx: &mut App) {
    let ctx = Some("TextInput");
    cx.bind_keys([
        KeyBinding::new("backspace", Backspace, ctx),
        KeyBinding::new("delete", Delete, ctx),
        KeyBinding::new("secondary-backspace", DeleteWordLeft, ctx),
        KeyBinding::new("secondary-delete", DeleteWordRight, ctx),
        KeyBinding::new("left", Left, ctx),
        KeyBinding::new("right", Right, ctx),
        KeyBinding::new("up", Up, ctx),
        KeyBinding::new("down", Down, ctx),
        KeyBinding::new("shift-left", SelectLeft, ctx),
        KeyBinding::new("shift-right", SelectRight, ctx),
        KeyBinding::new("shift-up", SelectUp, ctx),
        KeyBinding::new("shift-down", SelectDown, ctx),
        KeyBinding::new("secondary-left", WordLeft, ctx),
        KeyBinding::new("secondary-right", WordRight, ctx),
        KeyBinding::new("secondary-shift-left", SelectWordLeft, ctx),
        KeyBinding::new("secondary-shift-right", SelectWordRight, ctx),
        KeyBinding::new("home", Home, ctx),
        KeyBinding::new("end", End, ctx),
        KeyBinding::new("shift-home", SelectHome, ctx),
        KeyBinding::new("shift-end", SelectEnd, ctx),
        KeyBinding::new("secondary-a", SelectAll, ctx),
        KeyBinding::new("secondary-c", Copy, ctx),
        KeyBinding::new("secondary-x", Cut, ctx),
        KeyBinding::new("secondary-v", Paste, ctx),
        KeyBinding::new("enter", Submit, ctx),
        KeyBinding::new("secondary-enter", Submit, ctx),
        KeyBinding::new("shift-enter", Newline, ctx),
        KeyBinding::new("escape", Blur, ctx),
    ]);
}

#[derive(Clone, Debug)]
pub enum TextInputEvent {
    Change,
    Submit,
    Blur,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputChars {
    Any,
    Digits,
    Decimal,
}

#[derive(Clone, Debug)]
pub struct TextInputConfig {
    pub placeholder: SharedString,
    pub multiline: bool,
    pub chars: InputChars,
    pub monospace: bool,
    pub font_size_px: f32,
    pub line_height_px: f32,
    pub min_lines: usize,
    pub max_lines: usize,
    pub tab_index: isize,
    pub framed: bool,
}

pub struct TextInput {
    focus_handle: FocusHandle,
    config: TextInputConfig,
    content: String,
    selected_range: Range<usize>,
    selection_reversed: bool,
    marked_range: Option<Range<usize>>,
    is_selecting: bool,
    last_paragraphs: Vec<LaidOutParagraph>,
    last_bounds: Option<Bounds<Pixels>>,
    last_content_height: Pixels,
    scroll_y: Pixels,
    scroll_x: Pixels,
    last_activity: Instant,
    blink_visible: bool,
}

impl EventEmitter<TextInputEvent> for TextInput {}

impl TextInput {
    pub fn new(config: TextInputConfig, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle().tab_index(config.tab_index).tab_stop(true);
        Self {
            focus_handle,
            config,
            content: String::new(),
            selected_range: 0..0,
            selection_reversed: false,
            marked_range: None,
            is_selecting: false,
            last_paragraphs: Vec::new(),
            last_bounds: None,
            last_content_height: px(20.0),
            scroll_y: px(0.0),
            scroll_x: px(0.0),
            last_activity: Instant::now(),
            blink_visible: true,
        }
    }

    pub fn text(&self) -> &str {
        &self.content
    }

    pub fn set_text(&mut self, value: impl Into<String>, cx: &mut Context<Self>) {
        let next = self.sanitize_text(&value.into());
        self.content = next;
        let end = self.content.len();
        self.selected_range = end..end;
        self.selection_reversed = false;
        self.marked_range = None;
        self.scroll_y = px(0.0);
        self.scroll_x = px(0.0);
        self.touch_caret();
        cx.notify();
    }

    pub fn set_placeholder(
        &mut self,
        placeholder: impl Into<SharedString>,
        cx: &mut Context<Self>,
    ) {
        let placeholder = placeholder.into();
        if self.config.placeholder == placeholder {
            return;
        }
        self.config.placeholder = placeholder;
        cx.notify();
    }

    pub fn clear(&mut self, cx: &mut Context<Self>) {
        if self.content.is_empty() {
            return;
        }
        self.content.clear();
        self.selected_range = 0..0;
        self.selection_reversed = false;
        self.marked_range = None;
        self.scroll_y = px(0.0);
        self.scroll_x = px(0.0);
        self.touch_caret();
        cx.emit(TextInputEvent::Change);
        cx.notify();
    }

    pub fn focus(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle);
        self.touch_caret();
        cx.notify();
    }

    pub fn is_focused(&self, window: &Window) -> bool {
        self.focus_handle.is_focused(window)
    }

    pub fn tick_blink(&mut self, cx: &mut Context<Self>) {
        let elapsed_ms = self.last_activity.elapsed().as_millis();
        let next = (elapsed_ms / 530) % 2 == 0;
        if next != self.blink_visible {
            self.blink_visible = next;
            cx.notify();
        }
    }

    fn touch_caret(&mut self) {
        self.last_activity = Instant::now();
        self.blink_visible = true;
    }

    fn line_height(&self) -> Pixels {
        px(self.config.line_height_px)
    }
}

impl Render for TextInput {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut container = div()
            .w_full()
            .key_context("TextInput")
            .track_focus(&self.focus_handle)
            .cursor(CursorStyle::IBeam)
            .text_size(px(self.config.font_size_px))
            .line_height(px(self.config.line_height_px))
            .on_action(cx.listener(Self::on_backspace))
            .on_action(cx.listener(Self::on_delete))
            .on_action(cx.listener(Self::on_delete_word_left))
            .on_action(cx.listener(Self::on_delete_word_right))
            .on_action(cx.listener(Self::on_left))
            .on_action(cx.listener(Self::on_right))
            .on_action(cx.listener(Self::on_up))
            .on_action(cx.listener(Self::on_down))
            .on_action(cx.listener(Self::on_select_left))
            .on_action(cx.listener(Self::on_select_right))
            .on_action(cx.listener(Self::on_select_up))
            .on_action(cx.listener(Self::on_select_down))
            .on_action(cx.listener(Self::on_word_left))
            .on_action(cx.listener(Self::on_word_right))
            .on_action(cx.listener(Self::on_select_word_left))
            .on_action(cx.listener(Self::on_select_word_right))
            .on_action(cx.listener(Self::on_home))
            .on_action(cx.listener(Self::on_end))
            .on_action(cx.listener(Self::on_select_home))
            .on_action(cx.listener(Self::on_select_end))
            .on_action(cx.listener(Self::on_select_all))
            .on_action(cx.listener(Self::on_copy))
            .on_action(cx.listener(Self::on_cut))
            .on_action(cx.listener(Self::on_paste))
            .on_action(cx.listener(Self::on_submit))
            .on_action(cx.listener(Self::on_newline))
            .on_action(cx.listener(Self::on_blur))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .on_scroll_wheel(cx.listener(Self::on_scroll_wheel));

        if self.config.monospace {
            container = container.font_family(theme::mono_font());
        }
        if self.config.framed {
            let edge = if window.is_window_active() && self.focus_handle.is_focused(window) {
                theme::accent()
            } else {
                theme::border()
            };
            container = container
                .px_3()
                .py_2()
                .rounded_sm()
                .bg(theme::input_bg())
                .border_1()
                .border_color(edge);
        }
        container.child(TextElement { input: cx.entity() })
    }
}

impl Focusable for TextInput {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

fn clamp_char_boundary(s: &str, mut offset: usize) -> usize {
    offset = offset.min(s.len());
    while offset > 0 && !s.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}

fn is_word_sep(ch: char) -> bool {
    ch.is_whitespace() || (!ch.is_alphanumeric() && ch != '_')
}
