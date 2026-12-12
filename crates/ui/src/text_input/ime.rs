use super::*;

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
