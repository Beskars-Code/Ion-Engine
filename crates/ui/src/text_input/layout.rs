use super::*;

#[derive(Clone)]
pub(super) struct LaidOutParagraph {
    pub(super) byte_start: usize,
    pub(super) y_offset: Pixels,
    pub(super) line: WrappedLine,
}

pub(super) struct TextElement {
    pub(super) input: Entity<TextInput>,
}

pub(super) struct PrepaintState {
    paragraphs: Vec<LaidOutParagraph>,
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
        let layout_id =
            window.request_measured_layout(style, move |known_dims, available, window, cx| {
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
            });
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
        let wrap_width = config.multiline.then(|| bounds.size.width.max(px(40.0)));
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

        let (scroll_x, scroll_y, show_caret) = self.input.update(cx, |input, _cx| {
            input.last_paragraphs = paragraphs.clone();
            input.last_bounds = Some(bounds);
            input.last_content_height = content_height;
            input.ensure_cursor_visible(bounds);
            (input.scroll_x, input.scroll_y, input.blink_visible)
        });

        let mut selections = Vec::new();
        if !is_placeholder && !selected_range.is_empty() {
            for para in &paragraphs {
                collect_selection_quads(
                    para,
                    &selected_range,
                    bounds.origin - point(scroll_x, scroll_y),
                    lh,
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
        let is_focused = window.is_window_active() && focus_handle.is_focused(window);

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
            if is_focused && let Some(cursor_quad) = prepaint.cursor.take() {
                window.paint_quad(cursor_quad);
            }
        });
    }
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

fn collect_selection_quads(
    para: &LaidOutParagraph,
    selected: &Range<usize>,
    origin: Point<Pixels>,
    lh: Pixels,
    out: &mut Vec<PaintQuad>,
) {
    let para_start = para.byte_start;
    let para_end = para_start + para.line.len();
    if selected.end <= para_start || selected.start > para_end {
        return;
    }
    let sel_start = selected
        .start
        .saturating_sub(para_start)
        .min(para.line.len());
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
        let line_y = origin.y + para.y_offset + lh * (sub_ix as f32);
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
                        point(origin.x + x0, line_y),
                        point(origin.x + x1, line_y + lh),
                    ),
                    theme::text_selection(),
                ));
            }
        }
        sub_start = sub_end;
    }
}
