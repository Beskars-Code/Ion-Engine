use std::convert::Infallible;

use axum::Json;
use axum::http::StatusCode;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use tokio::sync::{OwnedRwLockReadGuard, mpsc};

use super::handlers::{STREAM_BUFFER_CAPACITY, api_error, send_error_event, send_json_event};
use super::reasoning::ReasoningFormat;
use super::sse::sse_response;
use super::tool_calls::{ToolCall, ToolCallDelta, ToolOutput};
use super::types::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionResponse, ChatDelta,
    ChatMessageOutput, PromptTokensDetails, Usage,
};
use super::worker::{StreamEvent, StreamReceiver};

pub(super) struct ChatResponse {
    pub(super) id: String,
    pub(super) created: u64,
    pub(super) model: String,
}

pub(super) struct AssistantOutput {
    format: ReasoningFormat,
    thinking: bool,
    thinking_tail: String,
    tools: Option<ToolOutput>,
}

impl AssistantOutput {
    pub(super) fn new(format: ReasoningFormat, thinking: bool, tools: Option<ToolOutput>) -> Self {
        Self {
            format,
            thinking: thinking && (format == ReasoningFormat::Split || tools.is_some()),
            thinking_tail: String::new(),
            tools,
        }
    }

    fn push(&mut self, piece: String) -> ChatDelta {
        let (thought, answer) = self.separate_thinking(piece);
        let answer = match &mut self.tools {
            Some(tools) if !answer.is_empty() => tools.push(answer),
            _ => answer,
        };
        match self.format {
            ReasoningFormat::Inline => ChatDelta {
                content: nonempty(thought + &answer),
                ..ChatDelta::default()
            },
            ReasoningFormat::Split => ChatDelta {
                content: nonempty(answer),
                reasoning_content: nonempty(thought),
                ..ChatDelta::default()
            },
        }
    }

    fn separate_thinking(&mut self, piece: String) -> (String, String) {
        const CLOSE: &str = "</think>";
        if !self.thinking {
            return (String::new(), piece);
        }
        self.thinking_tail.push_str(&piece);
        if let Some(end) = self.thinking_tail.find(CLOSE) {
            self.thinking = false;
            let answer = self.thinking_tail.split_off(end + CLOSE.len());
            if self.format == ReasoningFormat::Split {
                self.thinking_tail.truncate(end);
            }
            return (std::mem::take(&mut self.thinking_tail), answer);
        }
        let held = (1..CLOSE.len())
            .rev()
            .find(|&len| self.thinking_tail.ends_with(&CLOSE[..len]))
            .unwrap_or_default();
        let end = self.thinking_tail.len() - held;
        (self.thinking_tail.drain(..end).collect(), String::new())
    }

    fn finish(self, id: &str) -> (ChatDelta, Vec<ToolCall>) {
        let (calls, text) = match self.tools.map(|tools| tools.finish(id)) {
            Some(Ok(calls)) => (calls, String::new()),
            Some(Err(text)) => (Vec::new(), text),
            None => (Vec::new(), String::new()),
        };
        let tail = match self.format {
            ReasoningFormat::Inline => ChatDelta {
                content: nonempty(self.thinking_tail + &text),
                ..ChatDelta::default()
            },
            ReasoningFormat::Split => ChatDelta {
                content: nonempty(text),
                reasoning_content: nonempty(self.thinking_tail),
                ..ChatDelta::default()
            },
        };
        (tail, calls)
    }
}

fn nonempty(text: String) -> Option<String> {
    (!text.is_empty()).then_some(text)
}

impl ChatResponse {
    pub(super) async fn collect(
        self,
        mut rx: StreamReceiver,
        mut output: AssistantOutput,
    ) -> Response {
        let mut content = String::new();
        let mut reasoning = String::new();
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::Delta(delta) => {
                    let delta = output.push(rx.decode(delta));
                    content.push_str(delta.content.as_deref().unwrap_or_default());
                    reasoning.push_str(delta.reasoning_content.as_deref().unwrap_or_default());
                }
                StreamEvent::Finished {
                    prompt_tokens,
                    cached_prompt_tokens,
                    completion_tokens,
                    finish_reason,
                } => {
                    let (tail, tool_calls) = output.finish(&self.id);
                    content.push_str(tail.content.as_deref().unwrap_or_default());
                    reasoning.push_str(tail.reasoning_content.as_deref().unwrap_or_default());
                    let finish_reason = finish_reason_with_calls(finish_reason, &tool_calls);
                    let content = (tool_calls.is_empty() || !content.is_empty()).then_some(content);
                    return Json(ChatCompletionResponse {
                        id: self.id,
                        object: "chat.completion",
                        created: self.created,
                        model: self.model,
                        choices: vec![ChatChoice {
                            index: 0,
                            message: ChatMessageOutput {
                                role: "assistant",
                                content,
                                reasoning_content: nonempty(reasoning),
                                tool_calls,
                            },
                            finish_reason,
                        }],
                        usage: usage(prompt_tokens, cached_prompt_tokens, completion_tokens),
                    })
                    .into_response();
                }
                StreamEvent::Failed(message) => {
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, message, None);
                }
            }
        }
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation worker terminated before completing request",
            None,
        )
    }

    pub(super) fn stream(
        self,
        mut rx: StreamReceiver,
        residency_guard: OwnedRwLockReadGuard<()>,
        mut output: AssistantOutput,
        include_usage: Option<bool>,
    ) -> Response {
        let (tx, event_rx) = mpsc::channel(STREAM_BUFFER_CAPACITY);
        tokio::spawn(async move {
            let mut writer = ChatStream {
                response: self,
                tx,
                sent_role: false,
            };
            loop {
                let event = tokio::select! {
                    biased;
                    _ = writer.tx.closed() => return,
                    event = rx.recv() => match event {
                        Some(event) => event,
                        None => break,
                    },
                };
                match event {
                    StreamEvent::Delta(delta) => {
                        if writer
                            .send_delta(output.push(rx.decode(delta)))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    StreamEvent::Finished {
                        prompt_tokens,
                        cached_prompt_tokens,
                        completion_tokens,
                        finish_reason,
                    } => {
                        drop(residency_guard);
                        let (tail, calls) = output.finish(&writer.response.id);
                        let usage = usage(prompt_tokens, cached_prompt_tokens, completion_tokens);
                        let _ = writer
                            .finish(tail, calls, finish_reason, usage, include_usage)
                            .await;
                        return;
                    }
                    StreamEvent::Failed(message) => {
                        drop(residency_guard);
                        send_error_event(&writer.tx, message).await;
                        return;
                    }
                }
            }
            drop(residency_guard);
            send_error_event(
                &writer.tx,
                "generation worker terminated before completing stream".to_owned(),
            )
            .await;
        });
        sse_response(event_rx)
    }
}

struct ChatStream {
    response: ChatResponse,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    sent_role: bool,
}

impl ChatStream {
    async fn send_delta(&mut self, mut delta: ChatDelta) -> Result<(), ()> {
        if delta.content.is_none()
            && delta.reasoning_content.is_none()
            && delta.tool_calls.is_empty()
        {
            return Ok(());
        }
        delta.role = (!self.sent_role).then_some("assistant");
        self.sent_role = true;
        self.send(vec![choice(delta, None)], None).await
    }

    async fn finish(
        &mut self,
        tail: ChatDelta,
        calls: Vec<ToolCall>,
        finish_reason: &'static str,
        usage: Usage,
        include_usage: Option<bool>,
    ) -> Result<(), ()> {
        self.send_delta(tail).await?;
        let finish_reason = finish_reason_with_calls(finish_reason, &calls);
        for (index, call) in calls.into_iter().enumerate() {
            self.send_delta(ChatDelta {
                tool_calls: vec![ToolCallDelta { index, call }],
                ..ChatDelta::default()
            })
            .await?;
        }
        if !self.sent_role {
            self.send_delta(ChatDelta {
                content: Some(String::new()),
                ..ChatDelta::default()
            })
            .await?;
        }

        let done = vec![choice(ChatDelta::default(), Some(finish_reason))];
        match include_usage {
            None => self.send(done, Some(usage)).await,
            Some(false) => self.send(done, None).await,
            Some(true) => {
                self.send(done, None).await?;
                self.send(Vec::new(), Some(usage)).await
            }
        }
    }

    async fn send(&self, choices: Vec<ChatChunkChoice>, usage: Option<Usage>) -> Result<(), ()> {
        send_json_event(
            &self.tx,
            &ChatCompletionChunk {
                id: self.response.id.clone(),
                object: "chat.completion.chunk",
                created: self.response.created,
                model: self.response.model.clone(),
                choices,
                usage,
            },
        )
        .await
    }
}

fn choice(delta: ChatDelta, finish_reason: Option<&'static str>) -> ChatChunkChoice {
    ChatChunkChoice {
        index: 0,
        delta,
        finish_reason,
    }
}

fn finish_reason_with_calls(reason: &'static str, calls: &[ToolCall]) -> &'static str {
    if calls.is_empty() {
        reason
    } else {
        "tool_calls"
    }
}

fn usage(prompt_tokens: u32, cached_tokens: u32, completion_tokens: u32) -> Usage {
    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
        prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
    }
}
