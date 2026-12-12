use super::*;

impl TextInput {
    pub(super) fn sanitize_text(&self, raw: &str) -> String {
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

    pub(super) fn cursor_offset(&self) -> usize {
        let raw = if self.selection_reversed {
            self.selected_range.start
        } else {
            self.selected_range.end
        };
        clamp_char_boundary(&self.content, raw)
    }

    pub(super) fn move_to(&mut self, offset: usize, cx: &mut Context<Self>) {
        let pos = clamp_char_boundary(&self.content, offset);
        self.selected_range = pos..pos;
        self.selection_reversed = false;
        self.touch_caret();
        cx.notify();
    }

    pub(super) fn select_to(&mut self, offset: usize, cx: &mut Context<Self>) {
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

    pub(super) fn previous_char(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[..clamped]
            .char_indices()
            .next_back()
            .map_or(0, |(idx, _)| idx)
    }

    pub(super) fn next_char(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[clamped..]
            .chars()
            .next()
            .map_or(self.content.len(), |c| clamped + c.len_utf8())
    }

    pub(super) fn previous_word(&self, offset: usize) -> usize {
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

    pub(super) fn next_word(&self, offset: usize) -> usize {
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

    pub(super) fn line_start(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[..clamped].rfind('\n').map_or(0, |i| i + 1)
    }

    pub(super) fn line_end(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[clamped..]
            .find('\n')
            .map_or(self.content.len(), |i| clamped + i)
    }

    pub(super) fn word_range_at(&self, offset: usize) -> Range<usize> {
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

    pub(super) fn cursor_visual_position(&self, offset: usize) -> Option<Point<Pixels>> {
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

    pub(super) fn index_for_local_point(&self, local: Point<Pixels>) -> usize {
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

    pub(super) fn index_for_mouse_position(&self, position: Point<Pixels>) -> usize {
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

    pub(super) fn move_vertical(&mut self, delta_lines: i32, select: bool, cx: &mut Context<Self>) {
        if !self.config.multiline {
            let target = if delta_lines < 0 {
                0
            } else {
                self.content.len()
            };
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

    pub(super) fn ensure_cursor_visible(&mut self, bounds: Bounds<Pixels>) {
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

    pub(super) fn offset_from_utf16(&self, offset: usize) -> usize {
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

    pub(super) fn offset_to_utf16(&self, offset: usize) -> usize {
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

    pub(super) fn range_to_utf16(&self, range: &Range<usize>) -> Range<usize> {
        self.offset_to_utf16(range.start)..self.offset_to_utf16(range.end)
    }

    pub(super) fn range_from_utf16(&self, range_utf16: &Range<usize>) -> Range<usize> {
        self.offset_from_utf16(range_utf16.start)..self.offset_from_utf16(range_utf16.end)
    }

    pub(super) fn on_left(&mut self, _: &Left, _: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            self.move_to(self.previous_char(self.cursor_offset()), cx);
        } else {
            self.move_to(self.selected_range.start, cx);
        }
    }

    pub(super) fn on_right(&mut self, _: &Right, _: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            self.move_to(self.next_char(self.cursor_offset()), cx);
        } else {
            self.move_to(self.selected_range.end, cx);
        }
    }

    pub(super) fn on_up(&mut self, _: &Up, _: &mut Window, cx: &mut Context<Self>) {
        self.move_vertical(-1, false, cx);
    }

    pub(super) fn on_down(&mut self, _: &Down, _: &mut Window, cx: &mut Context<Self>) {
        self.move_vertical(1, false, cx);
    }

    pub(super) fn on_select_left(
        &mut self,
        _: &SelectLeft,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.select_to(self.previous_char(self.cursor_offset()), cx);
    }

    pub(super) fn on_select_right(
        &mut self,
        _: &SelectRight,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.select_to(self.next_char(self.cursor_offset()), cx);
    }

    pub(super) fn on_select_up(&mut self, _: &SelectUp, _: &mut Window, cx: &mut Context<Self>) {
        self.move_vertical(-1, true, cx);
    }

    pub(super) fn on_select_down(
        &mut self,
        _: &SelectDown,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.move_vertical(1, true, cx);
    }

    pub(super) fn on_word_left(&mut self, _: &WordLeft, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.previous_word(self.cursor_offset()), cx);
    }

    pub(super) fn on_word_right(&mut self, _: &WordRight, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.next_word(self.cursor_offset()), cx);
    }

    pub(super) fn on_select_word_left(
        &mut self,
        _: &SelectWordLeft,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.select_to(self.previous_word(self.cursor_offset()), cx);
    }

    pub(super) fn on_select_word_right(
        &mut self,
        _: &SelectWordRight,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.select_to(self.next_word(self.cursor_offset()), cx);
    }

    pub(super) fn on_home(&mut self, _: &Home, _: &mut Window, cx: &mut Context<Self>) {
        let target = self.line_start(self.cursor_offset());
        self.move_to(target, cx);
    }

    pub(super) fn on_end(&mut self, _: &End, _: &mut Window, cx: &mut Context<Self>) {
        let target = self.line_end(self.cursor_offset());
        self.move_to(target, cx);
    }

    pub(super) fn on_select_home(
        &mut self,
        _: &SelectHome,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let target = self.line_start(self.cursor_offset());
        self.select_to(target, cx);
    }

    pub(super) fn on_select_end(&mut self, _: &SelectEnd, _: &mut Window, cx: &mut Context<Self>) {
        let target = self.line_end(self.cursor_offset());
        self.select_to(target, cx);
    }

    pub(super) fn on_select_all(&mut self, _: &SelectAll, _: &mut Window, cx: &mut Context<Self>) {
        self.selected_range = 0..self.content.len();
        self.selection_reversed = false;
        self.touch_caret();
        cx.notify();
    }

    pub(super) fn on_backspace(
        &mut self,
        _: &Backspace,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.selected_range.is_empty() {
            let prev = self.previous_char(self.cursor_offset());
            self.select_to(prev, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    pub(super) fn on_delete(&mut self, _: &Delete, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            let next = self.next_char(self.cursor_offset());
            self.select_to(next, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    pub(super) fn on_delete_word_left(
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

    pub(super) fn on_delete_word_right(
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

    pub(super) fn on_copy(&mut self, _: &Copy, _: &mut Window, cx: &mut Context<Self>) {
        if !self.selected_range.is_empty() {
            cx.write_to_clipboard(ClipboardItem::new_string(
                self.content[self.selected_range.clone()].to_owned(),
            ));
        }
    }

    pub(super) fn on_cut(&mut self, _: &Cut, window: &mut Window, cx: &mut Context<Self>) {
        if !self.selected_range.is_empty() {
            cx.write_to_clipboard(ClipboardItem::new_string(
                self.content[self.selected_range.clone()].to_owned(),
            ));
            self.replace_text_in_range(None, "", window, cx);
        }
    }

    pub(super) fn on_paste(&mut self, _: &Paste, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
            self.replace_text_in_range(None, &text, window, cx);
        }
    }

    pub(super) fn on_submit(&mut self, _: &Submit, _: &mut Window, cx: &mut Context<Self>) {
        cx.emit(TextInputEvent::Submit);
    }

    pub(super) fn on_newline(&mut self, _: &Newline, window: &mut Window, cx: &mut Context<Self>) {
        if self.config.multiline {
            self.replace_text_in_range(None, "\n", window, cx);
        } else {
            cx.emit(TextInputEvent::Submit);
        }
    }

    pub(super) fn on_blur(&mut self, _: &Blur, _: &mut Window, cx: &mut Context<Self>) {
        cx.emit(TextInputEvent::Blur);
    }

    pub(super) fn on_mouse_down(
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

    pub(super) fn on_mouse_up(&mut self, _: &MouseUpEvent, _: &mut Window, _: &mut Context<Self>) {
        self.is_selecting = false;
    }

    pub(super) fn on_mouse_move(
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

    pub(super) fn on_scroll_wheel(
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
