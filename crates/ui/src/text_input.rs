//! Native GPUI text input primitive supporting single-line and auto-wrapping
//! multi-line editing, blinking caret, click/drag/double-click selection,
//! keyboard navigation, clipboard, and OS text input (`EntityInputHandler`).

use std::ops::Range;
use std::time::Instant;

use gpui::{
    App, AvailableSpace, Bounds, ClipboardItem, ContentMask, Context, CursorStyle, Element,
    ElementId, ElementInputHandler, Entity, EntityInputHandler, EventEmitter, FocusHandle,
    Focusable, GlobalElementId, InteractiveElement, IntoElement, KeyBinding, LayoutId, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, PaintQuad, ParentElement, Pixels, Point, Render,
    ScrollWheelEvent, SharedString, Size, Style, Styled, TextAlign, TextRun, UTF16Selection,
    UnderlineStyle, Window, WrappedLine, actions, div, fill, point, px, relative, rgba, size,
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

/// Registers all `TextInput` keybindings scoped to `"TextInput"` key context.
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

/// Characters an input accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputChars {
    Any,
    Digits,
    /// Digits and a decimal point.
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
    /// Draws the input's own padding, fill and focus border. Off when a card around it does.
    pub framed: bool,
}

impl Default for TextInputConfig {
    fn default() -> Self {
        Self {
            placeholder: SharedString::from(""),
            multiline: true,
            chars: InputChars::Any,
            monospace: false,
            font_size_px: 13.5,
            line_height_px: 20.0,
            min_lines: 1,
            max_lines: 5,
            tab_index: 0,
            framed: true,
        }
    }
}

#[derive(Clone)]
struct LaidOutParagraph {
    byte_start: usize,
    y_offset: Pixels,
    line: WrappedLine,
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
        let focus_handle = cx
            .focus_handle()
            .tab_index(config.tab_index)
            .tab_stop(true);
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

    pub fn set_placeholder(&mut self, placeholder: impl Into<SharedString>, cx: &mut Context<Self>) {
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

    /// Updates caret blink phase from the app's UI timer; returns true if repainted.
    pub fn tick_blink(&mut self, cx: &mut Context<Self>) -> bool {
        let elapsed_ms = self.last_activity.elapsed().as_millis();
        let next = (elapsed_ms / 530) % 2 == 0;
        if next != self.blink_visible {
            self.blink_visible = next;
            cx.notify();
            return true;
        }
        false
    }

    fn touch_caret(&mut self) {
        self.last_activity = Instant::now();
        self.blink_visible = true;
    }

    fn line_height(&self) -> Pixels {
        px(self.config.line_height_px)
    }

    fn sanitize_text(&self, raw: &str) -> String {
        let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
        let decimal = self.config.chars == InputChars::Decimal;
        if self.config.chars != InputChars::Any {
            normalized
                .chars()
                .filter(|c| c.is_ascii_digit() || (decimal && *c == '.'))
                .collect()
        } else if self.config.multiline {
            normalized
        } else {
            normalized.replace('\n', " ")
        }
    }

    fn cursor_offset(&self) -> usize {
        let raw = if self.selection_reversed {
            self.selected_range.start
        } else {
            self.selected_range.end
        };
        clamp_char_boundary(&self.content, raw)
    }

    fn move_to(&mut self, offset: usize, cx: &mut Context<Self>) {
        let pos = clamp_char_boundary(&self.content, offset);
        self.selected_range = pos..pos;
        self.selection_reversed = false;
        self.touch_caret();
        cx.notify();
    }

    fn select_to(&mut self, offset: usize, cx: &mut Context<Self>) {
        let pos = clamp_char_boundary(&self.content, offset);
        if self.selection_reversed {
            self.selected_range.start = pos;
        } else {
            self.selected_range.end = pos;
        }
        if self.selected_range.end < self.selected_range.start {
            self.selection_reversed = !self.selection_reversed;
            self.selected_range = self.selected_range.end..self.selected_range.start;
        }
        self.touch_caret();
        cx.notify();
    }

    fn previous_char(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[..clamped]
            .char_indices()
            .next_back()
            .map_or(0, |(idx, _)| idx)
    }

    fn next_char(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[clamped..]
            .chars()
            .next()
            .map_or(self.content.len(), |c| clamped + c.len_utf8())
    }

    fn previous_word(&self, offset: usize) -> usize {
        let mut pos = clamp_char_boundary(&self.content, offset);
        while pos > 0 {
            let prev = self.previous_char(pos);
            let ch = self.content[prev..pos].chars().next().unwrap_or(' ');
            if !is_word_sep(ch) {
                break;
            }
            pos = prev;
        }
        while pos > 0 {
            let prev = self.previous_char(pos);
            let ch = self.content[prev..pos].chars().next().unwrap_or(' ');
            if is_word_sep(ch) {
                break;
            }
            pos = prev;
        }
        pos
    }

    fn next_word(&self, offset: usize) -> usize {
        let mut pos = clamp_char_boundary(&self.content, offset);
        let len = self.content.len();
        while pos < len {
            let ch = self.content[pos..].chars().next().unwrap_or(' ');
            if !is_word_sep(ch) {
                break;
            }
            pos += ch.len_utf8();
        }
        while pos < len {
            let ch = self.content[pos..].chars().next().unwrap_or(' ');
            if is_word_sep(ch) {
                break;
            }
            pos += ch.len_utf8();
        }
        pos
    }

    fn line_start(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[..clamped]
            .rfind('\n')
            .map_or(0, |i| i + 1)
    }

    fn line_end(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[clamped..]
            .find('\n')
            .map_or(self.content.len(), |i| clamped + i)
    }

    fn word_range_at(&self, offset: usize) -> Range<usize> {
        if self.content.is_empty() {
            return 0..0;
        }
        let mut anchor = clamp_char_boundary(&self.content, offset);
        if anchor == self.content.len() && anchor > 0 {
            anchor = self.previous_char(anchor);
        }
        let target_sep = self.content[anchor..]
            .chars()
            .next()
            .is_some_and(is_word_sep);
        let mut start = anchor;
        while start > 0 {
            let prev = self.previous_char(start);
            let ch = self.content[prev..start].chars().next().unwrap_or(' ');
            if is_word_sep(ch) != target_sep {
                break;
            }
            start = prev;
        }
        let mut end = self.next_char(anchor);
        while end < self.content.len() {
            let ch = self.content[end..].chars().next().unwrap_or(' ');
            if is_word_sep(ch) != target_sep {
                break;
            }
            end += ch.len_utf8();
        }
        start..end
    }

    fn cursor_visual_position(&self, offset: usize) -> Option<Point<Pixels>> {
        if self.content.is_empty() {
            return Some(point(px(0.0), px(0.0)));
        }
        let lh = self.line_height();
        let clamped = clamp_char_boundary(&self.content, offset);
        for para in &self.last_paragraphs {
            let para_end = para.byte_start + para.line.len();
            if clamped >= para.byte_start && clamped <= para_end {
                let local = clamped - para.byte_start;
                let pos = para
                    .line
                    .position_for_index(local, lh)
                    .unwrap_or_else(|| point(px(0.0), px(0.0)));
                return Some(point(pos.x, para.y_offset + pos.y));
            }
        }
        None
    }

    fn index_for_local_point(&self, local: Point<Pixels>) -> usize {
        if self.content.is_empty() || self.last_paragraphs.is_empty() {
            return 0;
        }
        let lh = self.line_height();
        let y = local.y.max(px(0.0));
        let x = local.x.max(px(0.0));
        for para in &self.last_paragraphs {
            let para_h = para.line.size(lh).height;
            if y < para.y_offset + para_h {
                let rel = point(x, (y - para.y_offset).max(px(0.0)));
                let idx = match para.line.closest_index_for_position(rel, lh) {
                    Ok(i) | Err(i) => i,
                };
                return clamp_char_boundary(&self.content, para.byte_start + idx);
            }
        }
        self.content.len()
    }

    fn index_for_mouse_position(&self, position: Point<Pixels>) -> usize {
        let Some(bounds) = self.last_bounds else {
            return self.content.len();
        };
        if self.content.is_empty() {
            return 0;
        }
        let local = point(
            position.x - bounds.left() + self.scroll_x,
            position.y - bounds.top() + self.scroll_y,
        );
        self.index_for_local_point(local)
    }

    fn move_vertical(&mut self, delta_lines: i32, select: bool, cx: &mut Context<Self>) {
        if !self.config.multiline {
            let target = if delta_lines < 0 { 0 } else { self.content.len() };
            if select {
                self.select_to(target, cx);
            } else {
                self.move_to(target, cx);
            }
            return;
        }
        let lh = self.line_height();
        let cur = self.cursor_offset();
        let Some(pos) = self.cursor_visual_position(cur) else {
            return;
        };
        let target_y = pos.y + lh * (delta_lines as f32) + lh * 0.5;
        let next_offset = if target_y < px(0.0) {
            0
        } else if target_y >= self.last_content_height {
            self.content.len()
        } else {
            self.index_for_local_point(point(pos.x, target_y))
        };
        if select {
            self.select_to(next_offset, cx);
        } else {
            self.move_to(next_offset, cx);
        }
    }

    fn ensure_cursor_visible(&mut self, bounds: Bounds<Pixels>) {
        let lh = self.line_height();
        let Some(pos) = self.cursor_visual_position(self.cursor_offset()) else {
            return;
        };
        if self.config.multiline {
            let view_h = bounds.size.height.max(lh);
            let max_scroll = (self.last_content_height - view_h).max(px(0.0));
            if pos.y < self.scroll_y {
                self.scroll_y = pos.y;
            } else if pos.y + lh > self.scroll_y + view_h {
                self.scroll_y = pos.y + lh - view_h;
            }
            self.scroll_y = self.scroll_y.clamp(px(0.0), max_scroll);
            self.scroll_x = px(0.0);
        } else {
            let view_w = bounds.size.width.max(px(20.0));
            let pad = px(6.0);
            if pos.x < self.scroll_x {
                self.scroll_x = (pos.x - pad).max(px(0.0));
            } else if pos.x + pad > self.scroll_x + view_w {
                self.scroll_x = pos.x + pad - view_w;
            }
            self.scroll_y = px(0.0);
        }
    }

    fn offset_from_utf16(&self, offset: usize) -> usize {
        let mut utf8_offset = 0;
        let mut utf16_count = 0;
        for ch in self.content.chars() {
            if utf16_count >= offset {
                break;
            }
            utf16_count += ch.len_utf16();
            utf8_offset += ch.len_utf8();
        }
        utf8_offset
    }

    fn offset_to_utf16(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        let mut utf16_offset = 0;
        let mut utf8_count = 0;
        for ch in self.content.chars() {
            if utf8_count >= clamped {
                break;
            }
            utf8_count += ch.len_utf8();
            utf16_offset += ch.len_utf16();
        }
        utf16_offset
    }

    fn range_to_utf16(&self, range: &Range<usize>) -> Range<usize> {
        self.offset_to_utf16(range.start)..self.offset_to_utf16(range.end)
    }

    fn range_from_utf16(&self, range_utf16: &Range<usize>) -> Range<usize> {
        self.offset_from_utf16(range_utf16.start)..self.offset_from_utf16(range_utf16.end)
    }

    // ---- Action handlers ----

    fn on_left(&mut self, _: &Left, _: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            self.move_to(self.previous_char(self.cursor_offset()), cx);
        } else {
            self.move_to(self.selected_range.start, cx);
        }
    }

    fn on_right(&mut self, _: &Right, _: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            self.move_to(self.next_char(self.cursor_offset()), cx);
        } else {
            self.move_to(self.selected_range.end, cx);
        }
    }

    fn on_up(&mut self, _: &Up, _: &mut Window, cx: &mut Context<Self>) {
        self.move_vertical(-1, false, cx);
    }

    fn on_down(&mut self, _: &Down, _: &mut Window, cx: &mut Context<Self>) {
        self.move_vertical(1, false, cx);
    }

    fn on_select_left(&mut self, _: &SelectLeft, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.previous_char(self.cursor_offset()), cx);
    }

    fn on_select_right(&mut self, _: &SelectRight, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.next_char(self.cursor_offset()), cx);
    }

    fn on_select_up(&mut self, _: &SelectUp, _: &mut Window, cx: &mut Context<Self>) {
        self.move_vertical(-1, true, cx);
    }

    fn on_select_down(&mut self, _: &SelectDown, _: &mut Window, cx: &mut Context<Self>) {
        self.move_vertical(1, true, cx);
    }

    fn on_word_left(&mut self, _: &WordLeft, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.previous_word(self.cursor_offset()), cx);
    }

    fn on_word_right(&mut self, _: &WordRight, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.next_word(self.cursor_offset()), cx);
    }

    fn on_select_word_left(&mut self, _: &SelectWordLeft, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.previous_word(self.cursor_offset()), cx);
    }

    fn on_select_word_right(&mut self, _: &SelectWordRight, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.next_word(self.cursor_offset()), cx);
    }

    fn on_home(&mut self, _: &Home, _: &mut Window, cx: &mut Context<Self>) {
        let target = self.line_start(self.cursor_offset());
        self.move_to(target, cx);
    }

    fn on_end(&mut self, _: &End, _: &mut Window, cx: &mut Context<Self>) {
        let target = self.line_end(self.cursor_offset());
        self.move_to(target, cx);
    }

    fn on_select_home(&mut self, _: &SelectHome, _: &mut Window, cx: &mut Context<Self>) {
        let target = self.line_start(self.cursor_offset());
        self.select_to(target, cx);
    }

    fn on_select_end(&mut self, _: &SelectEnd, _: &mut Window, cx: &mut Context<Self>) {
        let target = self.line_end(self.cursor_offset());
        self.select_to(target, cx);
    }

    fn on_select_all(&mut self, _: &SelectAll, _: &mut Window, cx: &mut Context<Self>) {
        self.selected_range = 0..self.content.len();
        self.selection_reversed = false;
        self.touch_caret();
        cx.notify();
    }

    fn on_backspace(&mut self, _: &Backspace, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            let prev = self.previous_char(self.cursor_offset());
            self.select_to(prev, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    fn on_delete(&mut self, _: &Delete, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            let next = self.next_char(self.cursor_offset());
            self.select_to(next, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    fn on_delete_word_left(
        &mut self,
        _: &DeleteWordLeft,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.selected_range.is_empty() {
            let prev = self.previous_word(self.cursor_offset());
            self.select_to(prev, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    fn on_delete_word_right(
        &mut self,
        _: &DeleteWordRight,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.selected_range.is_empty() {
            let next = self.next_word(self.cursor_offset());
            self.select_to(next, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    fn on_copy(&mut self, _: &Copy, _: &mut Window, cx: &mut Context<Self>) {
        if !self.selected_range.is_empty() {
            cx.write_to_clipboard(ClipboardItem::new_string(
                self.content[self.selected_range.clone()].to_owned(),
            ));
        }
    }

    fn on_cut(&mut self, _: &Cut, window: &mut Window, cx: &mut Context<Self>) {
        if !self.selected_range.is_empty() {
            cx.write_to_clipboard(ClipboardItem::new_string(
                self.content[self.selected_range.clone()].to_owned(),
            ));
            self.replace_text_in_range(None, "", window, cx);
        }
    }

    fn on_paste(&mut self, _: &Paste, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
            self.replace_text_in_range(None, &text, window, cx);
        }
    }

    fn on_submit(&mut self, _: &Submit, _: &mut Window, cx: &mut Context<Self>) {
        cx.emit(TextInputEvent::Submit);
    }

    fn on_newline(&mut self, _: &Newline, window: &mut Window, cx: &mut Context<Self>) {
        if self.config.multiline {
            self.replace_text_in_range(None, "\n", window, cx);
        } else {
            cx.emit(TextInputEvent::Submit);
        }
    }

    fn on_blur(&mut self, _: &Blur, _: &mut Window, cx: &mut Context<Self>) {
        cx.emit(TextInputEvent::Blur);
    }

    // ---- Mouse & scroll handlers ----

    fn on_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle);
        cx.stop_propagation();
        let idx = self.index_for_mouse_position(event.position);
        if event.click_count >= 3 {
            self.selected_range = 0..self.content.len();
            self.selection_reversed = false;
            self.is_selecting = false;
            self.touch_caret();
            cx.notify();
            return;
        }
        if event.click_count == 2 {
            self.selected_range = self.word_range_at(idx);
            self.selection_reversed = false;
            self.is_selecting = false;
            self.touch_caret();
            cx.notify();
            return;
        }
        self.is_selecting = true;
        if event.modifiers.shift {
            self.select_to(idx, cx);
        } else {
            self.move_to(idx, cx);
        }
    }

    fn on_mouse_up(&mut self, _: &MouseUpEvent, _: &mut Window, _: &mut Context<Self>) {
        self.is_selecting = false;
    }

    fn on_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.is_selecting {
            let idx = self.index_for_mouse_position(event.position);
            self.select_to(idx, cx);
        }
    }

    fn on_scroll_wheel(
        &mut self,
        event: &ScrollWheelEvent,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.config.multiline {
            return;
        }
        let Some(bounds) = self.last_bounds else {
            return;
        };
        let max_scroll = (self.last_content_height - bounds.size.height).max(px(0.0));
        if max_scroll <= px(0.0) {
            return;
        }
        let delta = event.delta.pixel_delta(self.line_height());
        self.scroll_y = (self.scroll_y - delta.y).clamp(px(0.0), max_scroll);
        cx.stop_propagation();
        cx.notify();
    }
}

impl EntityInputHandler for TextInput {
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        actual_range: &mut Option<Range<usize>>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<String> {
        let range = self.range_from_utf16(&range_utf16);
        actual_range.replace(self.range_to_utf16(&range));
        Some(self.content[range].to_owned())
    }

    fn selected_text_range(
        &mut self,
        _ignore_disabled_input: bool,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.range_to_utf16(&self.selected_range),
            reversed: self.selection_reversed,
        })
    }

    fn marked_text_range(
        &self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Range<usize>> {
        self.marked_range
            .as_ref()
            .map(|range| self.range_to_utf16(range))
    }

    fn unmark_text(&mut self, _window: &mut Window, _cx: &mut Context<Self>) {
        self.marked_range = None;
    }

    fn replace_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let sanitized = self.sanitize_text(new_text);
        if self.config.chars != InputChars::Any && !new_text.is_empty() && sanitized.is_empty() {
            return;
        }
        let range = range_utf16
            .as_ref()
            .map(|r| self.range_from_utf16(r))
            .or_else(|| self.marked_range.clone())
            .unwrap_or_else(|| self.selected_range.clone());
        let start = clamp_char_boundary(&self.content, range.start);
        let end = clamp_char_boundary(&self.content, range.end).max(start);

        self.content.replace_range(start..end, &sanitized);
        let cursor = start + sanitized.len();
        self.selected_range = cursor..cursor;
        self.selection_reversed = false;
        self.marked_range = None;
        self.touch_caret();
        cx.emit(TextInputEvent::Change);
        cx.notify();
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let sanitized = self.sanitize_text(new_text);
        let range = range_utf16
            .as_ref()
            .map(|r| self.range_from_utf16(r))
            .or_else(|| self.marked_range.clone())
            .unwrap_or_else(|| self.selected_range.clone());
        let start = clamp_char_boundary(&self.content, range.start);
        let end = clamp_char_boundary(&self.content, range.end).max(start);

        self.content.replace_range(start..end, &sanitized);
        if !sanitized.is_empty() {
            self.marked_range = Some(start..start + sanitized.len());
        } else {
            self.marked_range = None;
        }
        let next_sel = new_selected_range_utf16
            .as_ref()
            .map(|r| {
                let s = self.offset_from_utf16(self.offset_to_utf16(start) + r.start);
                let e = self.offset_from_utf16(self.offset_to_utf16(start) + r.end);
                s..e
            })
            .unwrap_or_else(|| start + sanitized.len()..start + sanitized.len());
        self.selected_range = next_sel;
        self.selection_reversed = false;
        self.touch_caret();
        cx.emit(TextInputEvent::Change);
        cx.notify();
    }

    fn bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        bounds: Bounds<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let range = self.range_from_utf16(&range_utf16);
        let start_pos = self.cursor_visual_position(range.start)?;
        let end_pos = self.cursor_visual_position(range.end)?;
        let lh = self.line_height();
        Some(Bounds::from_corners(
            point(
                bounds.left() + start_pos.x - self.scroll_x,
                bounds.top() + start_pos.y - self.scroll_y,
            ),
            point(
                bounds.left() + end_pos.x - self.scroll_x + px(2.0),
                bounds.top() + end_pos.y + lh - self.scroll_y,
            ),
        ))
    }

    fn character_index_for_point(
        &mut self,
        pt: Point<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        let utf8_idx = self.index_for_mouse_position(pt);
        Some(self.offset_to_utf16(utf8_idx))
    }
}

struct TextElement {
    input: Entity<TextInput>,
}

struct PrepaintState {
    paragraphs: Vec<LaidOutParagraph>,
    content_height: Pixels,
    selections: Vec<PaintQuad>,
    cursor: Option<PaintQuad>,
}

impl IntoElement for TextElement {
    type Element = Self;

    fn into_element(self) -> Self::Element {
        self
    }
}

impl Element for TextElement {
    type RequestLayoutState = ();
    type PrepaintState = PrepaintState;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        window: &mut Window,
        _cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let input_entity = self.input.clone();
        let mut style = Style::default();
        style.size.width = relative(1.0).into();
        let layout_id = window.request_measured_layout(
            style,
            move |known_dims, available, window, cx| {
                let input = input_entity.read(cx);
                let lh = input.line_height();
                let width = known_dims.width.unwrap_or_else(|| match available.width {
                    AvailableSpace::Definite(w) => w,
                    AvailableSpace::MaxContent => px(480.0),
                    AvailableSpace::MinContent => px(120.0),
                });
                if !input.config.multiline {
                    return Size { width, height: lh };
                }
                let text = if input.content.is_empty() {
                    input.config.placeholder.clone()
                } else {
                    SharedString::from(input.content.clone())
                };
                let text_style = window.text_style();
                let font_size = px(input.config.font_size_px);
                let run = TextRun {
                    len: text.len(),
                    font: text_style.font(),
                    color: text_style.color,
                    background_color: None,
                    underline: None,
                    strikethrough: None,
                };
                let wrap_w = Some(width.max(px(40.0)));
                let visual_lines = window
                    .text_system()
                    .shape_text(text, font_size, &[run], wrap_w, None)
                    .map(|lines| {
                        lines
                            .iter()
                            .map(|l| l.wrap_boundaries.len() + 1)
                            .sum::<usize>()
                    })
                    .unwrap_or(1);
                let clamped = visual_lines.clamp(input.config.min_lines, input.config.max_lines);
                Size {
                    width,
                    height: lh * (clamped as f32),
                }
            },
        );
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let (display_text, is_placeholder, config, selected_range, marked_range, cursor_offset) = {
            let input = self.input.read(cx);
            let is_placeholder = input.content.is_empty();
            let display = if is_placeholder {
                input.config.placeholder.clone()
            } else {
                SharedString::from(input.content.clone())
            };
            (
                display,
                is_placeholder,
                input.config.clone(),
                input.selected_range.clone(),
                input.marked_range.clone(),
                input.cursor_offset(),
            )
        };

        let text_style = window.text_style();
        let font_size = px(config.font_size_px);
        let lh = px(config.line_height_px);
        let text_color = if is_placeholder {
            theme::text_muted().into()
        } else {
            theme::text_primary().into()
        };
        let base_run = TextRun {
            len: display_text.len(),
            font: text_style.font(),
            color: text_color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let runs = build_text_runs(&display_text, base_run, is_placeholder, marked_range);
        let wrap_width = config
            .multiline
            .then(|| bounds.size.width.max(px(40.0)));
        let shaped = window
            .text_system()
            .shape_text(display_text, font_size, &runs, wrap_width, None)
            .unwrap_or_default();

        let mut paragraphs = Vec::with_capacity(shaped.len());
        let mut byte_cursor = 0usize;
        let mut y_cursor = px(0.0);
        for line in shaped {
            let line_len = line.len();
            let line_h = line.size(lh).height;
            paragraphs.push(LaidOutParagraph {
                byte_start: byte_cursor,
                y_offset: y_cursor,
                line,
            });
            byte_cursor += line_len + 1;
            y_cursor += line_h;
        }
        let content_height = y_cursor.max(lh);

        // Update cached layout and clamp scroll so the caret stays in view.
        let (scroll_x, scroll_y, show_caret) = self.input.update(cx, |input, _cx| {
            input.last_paragraphs = paragraphs.clone();
            input.last_bounds = Some(bounds);
            input.last_content_height = content_height;
            input.ensure_cursor_visible(bounds);
            (input.scroll_x, input.scroll_y, input.blink_visible)
        });

        let mut selections = Vec::new();
        if !is_placeholder && !selected_range.is_empty() {
            let sel_color = rgba(0xff174445);
            for para in &paragraphs {
                collect_selection_quads(
                    para,
                    &selected_range,
                    bounds,
                    lh,
                    scroll_x,
                    scroll_y,
                    sel_color,
                    &mut selections,
                );
            }
        }

        let cursor = if selected_range.is_empty() && show_caret {
            let caret_local = if is_placeholder {
                Some(point(px(0.0), px(0.0)))
            } else {
                self.input.read(cx).cursor_visual_position(cursor_offset)
            };
            caret_local.map(|pos| {
                let x = bounds.left() + pos.x - scroll_x;
                let y = bounds.top() + pos.y - scroll_y + px(2.0);
                fill(
                    Bounds::new(point(x, y), size(px(1.5), (lh - px(4.0)).max(px(10.0)))),
                    theme::accent(),
                )
            })
        } else {
            None
        };

        PrepaintState {
            paragraphs,
            content_height,
            selections,
            cursor,
        }
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let (focus_handle, lh, scroll_x, scroll_y) = {
            let input = self.input.read(cx);
            (
                input.focus_handle.clone(),
                input.line_height(),
                input.scroll_x,
                input.scroll_y,
            )
        };
        window.handle_input(
            &focus_handle,
            ElementInputHandler::new(bounds, self.input.clone()),
            cx,
        );
        let is_focused = focus_handle.is_focused(window);
        let _ = prepaint.content_height;

        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            for quad in prepaint.selections.drain(..) {
                window.paint_quad(quad);
            }
            for para in &prepaint.paragraphs {
                let origin = point(
                    bounds.left() - scroll_x,
                    bounds.top() + para.y_offset - scroll_y,
                );
                let _ = para
                    .line
                    .paint(origin, lh, TextAlign::Left, Some(bounds), window, cx);
            }
            if is_focused
                && let Some(cursor_quad) = prepaint.cursor.take()
            {
                window.paint_quad(cursor_quad);
            }
        });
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
            let edge = if self.focus_handle.is_focused(window) {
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

fn build_text_runs(
    display_text: &str,
    base_run: TextRun,
    is_placeholder: bool,
    marked_range: Option<Range<usize>>,
) -> Vec<TextRun> {
    if is_placeholder {
        return vec![base_run];
    }
    let Some(marked) = marked_range else {
        return vec![base_run];
    };
    let start = marked.start.min(display_text.len());
    let end = marked.end.min(display_text.len()).max(start);
    [
        TextRun {
            len: start,
            ..base_run.clone()
        },
        TextRun {
            len: end - start,
            underline: Some(UnderlineStyle {
                color: Some(base_run.color),
                thickness: px(1.0),
                wavy: false,
            }),
            ..base_run.clone()
        },
        TextRun {
            len: display_text.len() - end,
            ..base_run
        },
    ]
    .into_iter()
    .filter(|r| r.len > 0)
    .collect()
}

#[allow(clippy::too_many_arguments)]
fn collect_selection_quads(
    para: &LaidOutParagraph,
    selected: &Range<usize>,
    bounds: Bounds<Pixels>,
    lh: Pixels,
    scroll_x: Pixels,
    scroll_y: Pixels,
    color: gpui::Rgba,
    out: &mut Vec<PaintQuad>,
) {
    let para_start = para.byte_start;
    let para_end = para_start + para.line.len();
    if selected.end <= para_start || selected.start > para_end {
        return;
    }
    let sel_start = selected.start.saturating_sub(para_start).min(para.line.len());
    let sel_end = selected.end.saturating_sub(para_start).min(para.line.len());
    let spans_newline = selected.end > para_end;

    let mut sub_start = 0usize;
    let wrap_ends: Vec<usize> = para
        .line
        .wrap_boundaries
        .iter()
        .map(|wb| {
            let run = &para.line.unwrapped_layout.runs[wb.run_ix];
            run.glyphs[wb.glyph_ix].index
        })
        .chain(std::iter::once(para.line.len()))
        .collect();

    for (sub_ix, &sub_end) in wrap_ends.iter().enumerate() {
        let is_last_sub = sub_ix + 1 == wrap_ends.len();
        let line_y = bounds.top() + para.y_offset + lh * (sub_ix as f32) - scroll_y;
        let line_start_x = para.line.unwrapped_layout.x_for_index(sub_start);

        let ov_start = sel_start.max(sub_start);
        let ov_end = sel_end.min(sub_end);
        if ov_start < ov_end || (is_last_sub && spans_newline && sel_start <= sub_end) {
            let x0 = para.line.unwrapped_layout.x_for_index(ov_start) - line_start_x;
            let mut x1 = para.line.unwrapped_layout.x_for_index(ov_end) - line_start_x;
            if is_last_sub && spans_newline {
                x1 += px(6.0);
            }
            if x1 > x0 {
                out.push(fill(
                    Bounds::from_corners(
                        point(bounds.left() + x0 - scroll_x, line_y),
                        point(bounds.left() + x1 - scroll_x, line_y + lh),
                    ),
                    color,
                ));
            }
        }
        sub_start = sub_end;
    }
}
