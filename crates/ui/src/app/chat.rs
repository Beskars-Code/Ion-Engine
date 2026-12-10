//! The Chat view: a thread of user bubbles and plain assistant replies with folded reasoning.

use gpui::{
    ClipboardItem, Context, Div, InteractiveElement, ParentElement, SharedString, Stateful,
    StatefulInteractiveElement, Styled, div, px, relative,
};

use super::{ChatEntry, IonStudioApp, centered};
use crate::markdown::markdown;
use crate::theme;
use crate::ui::{self, ButtonKind, Tone};
use crate::viz;

const REASONING_OPEN: &str = "<think>";
const REASONING_CLOSE: &str = "</think>";
/// How far above the end the reader can be and still count as following the reply.
const FOLLOW_SLACK: f32 = 24.0;
const BUBBLE_SHARE: f32 = 0.8;
const BUBBLE_RADIUS: f32 = 14.0;
const TEXT_SIZE: f32 = 14.0;
const LINE_HEIGHT: f32 = 22.0;
const FOOTER_HEIGHT: f32 = 28.0;

impl IonStudioApp {
    pub(super) fn render_chat(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        self.follow_reply();
        let mut thread = div().py_6().flex().flex_col().gap_5();
        for (index, message) in self.chat_messages.iter().enumerate() {
            thread = thread.child(self.render_message(index, message, cx));
        }
        div()
            .id("chat-thread")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.chat_scroll)
            .px_6()
            .child(centered(thread.children(self.render_streaming_reply())))
    }

    /// Keeps the end of a streaming reply in view, unless the reader has scrolled up.
    fn follow_reply(&self) {
        if !self.text_run_active() {
            return;
        }
        let below = self.chat_scroll.max_offset().height + self.chat_scroll.offset().y;
        if below <= px(FOLLOW_SLACK) {
            self.chat_scroll.scroll_to_bottom();
        }
    }

    fn render_message(&self, index: usize, message: &ChatEntry, cx: &mut Context<Self>) -> Div {
        if message.role == "user" {
            return user_bubble(&message.content);
        }
        let (reasoning, answer) = split_reasoning(&message.content);
        // Reasoning is folded under its answer. A reply that ended before any answer shows it.
        let open = answer.is_empty() != self.reasoning_flipped.contains(&index);
        let reasoning = reasoning.map(|text| {
            let toggle = reasoning_toggle(index, open)
                .cursor_pointer()
                .hover(|style| style.text_color(theme::text_primary()))
                .on_click(cx.listener(move |this, _, _, cx| this.toggle_reasoning(index, cx)));
            reasoning_section(toggle, text, open)
        });
        reply()
            .children(reasoning)
            .children((!answer.is_empty()).then(|| markdown(answer)))
            .child(self.render_reply_footer(index, message, answer, cx))
    }

    fn render_reply_footer(
        &self,
        index: usize,
        message: &ChatEntry,
        answer: &str,
        cx: &mut Context<Self>,
    ) -> Div {
        let answer = answer.to_owned();
        let copy = ui::button(
            SharedString::from(format!("copy-reply-{index}")),
            "Copy",
            ButtonKind::Ghost,
        )
        .on_click(cx.listener(move |this, _, _, cx| {
            cx.write_to_clipboard(ClipboardItem::new_string(answer.clone()));
            this.set_toast("Copied message");
            cx.notify();
        }));
        footer().child(caption(reply_stats(message))).child(copy)
    }

    /// The reply still being written, shown as the thread's last message.
    fn render_streaming_reply(&self) -> Option<Div> {
        if !self.text_run_active() {
            return None;
        }
        let text = self.streaming_chat_reply.as_deref().unwrap_or_default();
        let (reasoning, answer) = split_reasoning(text);
        let thinking = answer.is_empty();
        let index = self.chat_messages.len();
        let reasoning = reasoning
            .map(|text| reasoning_section(reasoning_toggle(index, thinking), text, thinking));
        Some(
            reply()
                .children(reasoning)
                .children((!thinking).then(|| markdown(answer)))
                .child(self.render_stream_status(text.is_empty())),
        )
    }

    /// What the run is doing and for how long. Before the first token it also says why it waits.
    fn render_stream_status(&self, waiting: bool) -> Div {
        let elapsed = self
            .run_started_at
            .map_or(0.0, |started| started.elapsed().as_secs_f64());
        let stage = self
            .progress
            .as_ref()
            .map_or("generating", |p| p.stage.as_str());
        let mut note = format!("{elapsed:.1}s");
        if waiting && let Some(progress) = &self.progress {
            note = format!("{note}  {}", progress.message);
        }
        footer()
            .child(ui::pill(viz::human_stage_title(stage), Tone::Info))
            .child(caption(note))
    }
}

/// Splits a reply into the model's reasoning and its answer. The stream opens with the
/// reasoning tag, but some models leave it out and send only the closing one.
fn split_reasoning(content: &str) -> (Option<&str>, &str) {
    let body = content.trim_start();
    let opened = body.strip_prefix(REASONING_OPEN);
    let rest = opened.unwrap_or(body);
    let (reasoning, answer) = match rest.split_once(REASONING_CLOSE) {
        Some(parts) => parts,
        None if opened.is_some() => (rest, ""),
        None => return (None, content),
    };
    let reasoning = reasoning.trim();
    (
        (!reasoning.is_empty()).then_some(reasoning),
        answer.trim_start(),
    )
}

fn reply_stats(message: &ChatEntry) -> String {
    let seconds = message.elapsed_ms as f64 / 1000.0;
    if message.tokens == 0 || message.elapsed_ms == 0 {
        return format!("{}  {seconds:.2}s", message.model_id);
    }
    let rate = f64::from(message.tokens) / seconds.max(0.01);
    format!(
        "{}  {} tok  {rate:.1} tok/s  {seconds:.2}s",
        message.model_id, message.tokens
    )
}

fn user_bubble(text: &str) -> Div {
    div().flex().justify_end().child(
        div()
            .max_w(relative(BUBBLE_SHARE))
            .px_4()
            .py(px(10.0))
            .rounded(px(BUBBLE_RADIUS))
            .bg(theme::input_bg())
            .text_size(px(TEXT_SIZE))
            .line_height(px(LINE_HEIGHT))
            .child(SharedString::from(text.to_owned())),
    )
}

/// An assistant message: no bubble, the full width of the column.
fn reply() -> Div {
    div().flex().flex_col().gap_3()
}

/// The quiet row under a reply.
fn footer() -> Div {
    div().h(px(FOOTER_HEIGHT)).flex().items_center().gap_2()
}

/// Muted facts that take the row's spare width and shorten to fit it.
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

/// The toggle sits in a row of its own so the text under it keeps the section's full width.
/// Text in a column that does not stretch its children is measured unwrapped and overflows.
fn reasoning_section(toggle: Stateful<Div>, text: &str, open: bool) -> Div {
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
            .child(SharedString::from(text.to_owned())),
    )
}
