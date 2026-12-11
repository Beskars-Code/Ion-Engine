use std::cell::OnceCell;

use gpui::{
    ClipboardItem, Context, Div, InteractiveElement, ParentElement, Pixels, ScrollHandle,
    SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
};

use ion_model::ModelKind;

use super::{COLUMN_WIDTH, IonStudioApp, centered};
use crate::markdown::Markdown;
use crate::theme;
use crate::ui::{self, ButtonKind, CachedText, Tone};
use crate::viz;

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";
const FOLLOW_SLACK: f32 = 24.0;
const BUBBLE_SHARE: f32 = 0.8;
const BUBBLE_RADIUS: f32 = 14.0;
const TEXT_SIZE: f32 = 14.0;
const LINE_HEIGHT: f32 = 22.0;
const FOOTER_HEIGHT: f32 = 28.0;

#[derive(Default)]
pub(super) struct ChatThread {
    turns: Vec<ChatTurn>,
    scroll: ScrollHandle,
}

struct ChatTurn {
    prompt: CachedText,
    reply: ChatReply,
    state: TurnState,
}

#[derive(PartialEq, Eq)]
enum TurnState {
    Streaming,
    Complete,
    Interrupted,
}

struct ChatReply {
    raw: String,
    body: OnceCell<ReplyBody>,
    reasoning_open: Option<bool>,
    starts_in_reasoning: bool,
    model_id: String,
    elapsed_ms: u64,
    tokens: u32,
}

struct ReplyBody {
    reasoning: Option<CachedText>,
    answer: String,
    markdown: Option<Markdown>,
}

impl ChatThread {
    pub(super) fn clear(&mut self) {
        self.turns.clear();
        self.scroll.scroll_to_bottom();
    }

    pub(super) fn start(&mut self, prompt: String, model_id: String) -> Vec<(String, String)> {
        self.turns.push(ChatTurn {
            prompt: CachedText::plain(prompt),
            reply: ChatReply {
                raw: String::new(),
                body: OnceCell::new(),
                reasoning_open: None,
                starts_in_reasoning: false,
                model_id,
                elapsed_ms: 0,
                tokens: 0,
            },
            state: TurnState::Streaming,
        });
        self.scroll.scroll_to_bottom();
        let mut history = Vec::new();
        for turn in &self.turns {
            if turn.state != TurnState::Interrupted {
                history.push(("user".to_owned(), turn.prompt.as_str().trim().to_owned()));
            }
            if turn.state == TurnState::Complete {
                history.push(("assistant".to_owned(), turn.reply.history_content()));
            }
        }
        history
    }

    pub(super) fn expect_reasoning(&mut self) {
        if let Some(turn) = self.streaming_turn_mut() {
            turn.reply.starts_in_reasoning = true;
            turn.reply.body.take();
        }
    }

    pub(super) fn push_delta(&mut self, delta: &str) {
        self.follow_if_near_end();
        if let Some(turn) = self.streaming_turn_mut() {
            turn.reply.raw.push_str(delta);
            turn.reply.body.take();
        }
    }

    pub(super) fn finish(&mut self, reply: &str, elapsed_ms: u64, tokens: u32) -> Option<&str> {
        self.follow_if_near_end();
        let turn = self.streaming_turn_mut()?;
        turn.state = TurnState::Complete;
        if turn.reply.raw != reply {
            turn.reply.raw.clear();
            turn.reply.raw.push_str(reply);
        }
        turn.reply.body.take();
        turn.reply.elapsed_ms = elapsed_ms;
        turn.reply.tokens = tokens;
        Some(turn.prompt.as_str())
    }

    pub(super) fn interrupt(&mut self, elapsed_ms: u64) {
        self.follow_if_near_end();
        let Some(turn) = self.streaming_turn_mut() else {
            return;
        };
        if turn.reply.raw.trim().is_empty() {
            self.turns.pop();
            return;
        }
        turn.state = TurnState::Interrupted;
        turn.reply.body.take();
        turn.reply.elapsed_ms = elapsed_ms;
    }

    fn streaming_turn_mut(&mut self) -> Option<&mut ChatTurn> {
        self.turns
            .last_mut()
            .filter(|turn| turn.state == TurnState::Streaming)
    }

    fn follow_if_near_end(&self) {
        let below = self.scroll.max_offset().height + self.scroll.offset().y;
        if below <= px(FOLLOW_SLACK) {
            self.scroll.scroll_to_bottom();
        }
    }
}

impl ChatReply {
    fn body(&self, streaming: bool) -> &ReplyBody {
        self.body.get_or_init(|| {
            let (reasoning, answer) =
                split_reasoning(&self.raw, streaming, self.starts_in_reasoning);
            ReplyBody {
                reasoning: reasoning.map(|text| CachedText::plain(text.to_owned())),
                answer: answer.to_owned(),
                markdown: (!answer.is_empty()).then(|| Markdown::new(answer)),
            }
        })
    }

    fn history_content(&self) -> String {
        let body = self.raw.trim_start();
        if !self.starts_in_reasoning && !body.starts_with(OPEN) {
            return self.raw.clone();
        }
        let reasoning = body.strip_prefix(OPEN).unwrap_or(body);
        if reasoning.contains(CLOSE) {
            return format!("{OPEN}{reasoning}");
        }
        format!("{OPEN}{}{CLOSE}", without_partial_close(reasoning))
    }

    fn stats(&self) -> String {
        let seconds = self.elapsed_ms as f64 / 1000.0;
        if self.tokens == 0 || self.elapsed_ms == 0 {
            return format!("{}  {seconds:.2}s", self.model_id);
        }
        let rate = f64::from(self.tokens) / seconds.max(0.01);
        format!(
            "{}  {} tok  {rate:.1} tok/s  {seconds:.2}s",
            self.model_id, self.tokens
        )
    }
}

impl IonStudioApp {
    pub(super) fn render_chat(&self, window: &Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let padding = px(24.0);
        let column_width =
            (window.viewport_size().width - px(super::sidebar::WIDTH) - padding * 2.0)
                .min(px(COLUMN_WIDTH));
        let bubble_text_width = (column_width * BUBBLE_SHARE - px(34.0)).max(px(1.0));
        let mut thread = div().py_6().flex().flex_col().gap_5();
        for (index, turn) in self.chat.turns.iter().enumerate() {
            thread = thread
                .child(user_bubble(&turn.prompt, bubble_text_width))
                .child(self.render_reply(index, turn, cx));
        }
        if self.switching && self.run_kind == ModelKind::Text {
            thread = thread.child(self.render_stream_status());
        }
        div()
            .id("chat-thread")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.chat.scroll)
            .px(padding)
            .child(centered(thread))
    }

    fn render_reply(&self, index: usize, turn: &ChatTurn, cx: &mut Context<Self>) -> Div {
        let streaming = turn.state == TurnState::Streaming;
        let body = turn.reply.body(streaming);
        let open = turn.reply.reasoning_open.unwrap_or(body.answer.is_empty());
        let reasoning = body.reasoning.as_ref().map(|text| {
            let toggle = reasoning_toggle(index, open)
                .cursor_pointer()
                .hover(|style| style.text_color(theme::text_primary()))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(turn) = this.chat.turns.get_mut(index) {
                        turn.reply.reasoning_open = Some(!open);
                        this.chat.follow_if_near_end();
                        cx.notify();
                    }
                }));
            reasoning_section(toggle, text, open)
        });

        let status = if streaming {
            self.render_stream_status()
        } else {
            self.render_reply_footer(index, turn, &body.answer, cx)
        };
        reply()
            .children(reasoning)
            .children(body.markdown.as_ref().map(Markdown::render))
            .child(status)
    }

    fn render_reply_footer(
        &self,
        index: usize,
        turn: &ChatTurn,
        answer: &str,
        cx: &mut Context<Self>,
    ) -> Div {
        let copy = (!answer.is_empty()).then(|| {
            let answer = answer.to_owned();
            ui::button(
                SharedString::from(format!("copy-reply-{index}")),
                "Copy",
                ButtonKind::Ghost,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(answer.clone()));
                this.set_toast("Copied message");
                cx.notify();
            }))
        });
        footer()
            .children(
                (turn.state == TurnState::Interrupted)
                    .then(|| ui::pill("Interrupted", Tone::Neutral)),
            )
            .child(caption(turn.reply.stats()))
            .children(copy)
    }

    fn render_stream_status(&self) -> Div {
        let elapsed = self
            .run_started_at
            .map_or(0.0, |started| started.elapsed().as_secs_f64());
        let stage = self
            .progress
            .as_ref()
            .map_or("generating", |p| p.stage.as_str());
        let label = if self.switching && stage == "switching" {
            self.progress
                .as_ref()
                .map(|p| p.message.as_str())
                .filter(|message| !message.is_empty())
                .unwrap_or_else(|| viz::human_stage_title(stage))
        } else {
            viz::human_stage_title(stage)
        };
        footer()
            .child(ui::pill(label.to_owned(), Tone::Info))
            .child(caption(format!("{elapsed:.1}s")))
    }
}

fn split_reasoning(
    content: &str,
    streaming: bool,
    starts_in_reasoning: bool,
) -> (Option<&str>, &str) {
    let body = content.trim_start();
    if streaming && OPEN.starts_with(body) {
        return (None, "");
    }
    let opened = body.strip_prefix(OPEN);
    let rest = opened.unwrap_or(body);
    let (reasoning, answer) = match rest.split_once(CLOSE) {
        Some(parts) => parts,
        None if opened.is_some() || starts_in_reasoning => (without_partial_close(rest), ""),
        None => return (None, content),
    };
    let reasoning = reasoning.trim();
    (
        (!reasoning.is_empty()).then_some(reasoning),
        answer.trim_start(),
    )
}

fn without_partial_close(reasoning: &str) -> &str {
    for len in (1..CLOSE.len()).rev() {
        if let Some(trimmed) = reasoning.strip_suffix(&CLOSE[..len]) {
            return trimmed;
        }
    }
    reasoning
}

fn user_bubble(text: &CachedText, max_width: Pixels) -> Div {
    div().flex().justify_end().child(
        div()
            .min_w_0()
            .px_4()
            .py(px(10.0))
            .rounded(px(BUBBLE_RADIUS))
            .bg(theme::input_bg())
            .text_size(px(TEXT_SIZE))
            .line_height(px(LINE_HEIGHT))
            .child(text.clone().max_width(max_width)),
    )
}

fn reply() -> Div {
    div().flex().flex_col().gap_3()
}

fn footer() -> Div {
    div().h(px(FOOTER_HEIGHT)).flex().items_center().gap_2()
}

fn caption(text: String) -> Div {
    div()
        .flex_1()
        .min_w_0()
        .font_family(theme::mono_font())
        .text_size(px(11.0))
        .text_color(theme::text_muted())
        .child(ui::ellipsized(text))
}

fn reasoning_toggle(index: usize, open: bool) -> Stateful<Div> {
    let toggle = div()
        .id(("reasoning", index))
        .h(px(24.0))
        .flex()
        .items_center()
        .gap_2()
        .text_size(px(12.0))
        .text_color(theme::text_secondary())
        .child("Reasoning");
    if open {
        return toggle.child(ui::caret_up());
    }
    toggle.child(ui::caret())
}

fn reasoning_section(toggle: Stateful<Div>, text: &CachedText, open: bool) -> Div {
    let section = div()
        .flex()
        .flex_col()
        .gap_2()
        .child(div().flex().child(toggle));
    if !open {
        return section;
    }
    section.child(
        div()
            .pl_3()
            .border_l_2()
            .border_color(theme::hairline())
            .text_size(px(13.0))
            .line_height(px(20.0))
            .text_color(theme::text_secondary())
            .child(text.clone()),
    )
}
