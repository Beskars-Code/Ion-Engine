use std::fmt::Write;
use std::ops::Range;
use std::sync::Arc;

use clap::ValueEnum;
use ion_model::{PromptEncoding, Tokenizer};
use serde::{Deserialize, Serialize};

use super::tool_calls::Tool;
use super::tool_prompt;
use super::types::ChatMessageInput;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningFormat {
    #[default]
    Inline,
    Split,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    #[serde(alias = "none")]
    Off,
    Low,
    High,
    Xhigh,
}

impl ReasoningEffort {
    pub(super) fn from_request(value: &str) -> Option<Self> {
        match value {
            "off" | "none" => Some(Self::Off),
            "minimal" | "low" => Some(Self::Low),
            "medium" | "high" => Some(Self::High),
            "xhigh" | "max" => Some(Self::Xhigh),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

pub(super) struct ChatPrompt {
    messages: Vec<ChatMessageInput>,
    effort: Option<ReasoningEffort>,
    message_ends: Vec<usize>,
    encoding: PromptEncoding,
}

#[derive(Default)]
pub(super) struct PromptText {
    text: String,
    data: Vec<Range<usize>>,
}

impl PromptText {
    fn prefix(encoding: &PromptEncoding, end: usize) -> Self {
        let data = encoding.data_ranges();
        let count = data.partition_point(|range| range.end <= end);
        Self {
            text: encoding.text()[..end].to_owned(),
            data: data[..count].to_vec(),
        }
    }

    pub(super) fn control(&mut self, text: &str) {
        self.text.push_str(text);
    }

    pub(super) fn data(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(text);
        self.data.push(start..self.text.len());
    }

    fn encode(self, tokenizer: &Arc<Tokenizer>, previous: Option<&ChatPrompt>) -> PromptEncoding {
        tokenizer.encode_with_data_ranges(
            self.text,
            self.data,
            previous.map(|prompt| &prompt.encoding),
        )
    }
}

impl Write for PromptText {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.control(text);
        Ok(())
    }
}

impl ChatPrompt {
    pub(super) fn encode(
        tokenizer: &Arc<Tokenizer>,
        messages: Vec<ChatMessageInput>,
        effort: Option<ReasoningEffort>,
        tools: Option<&[Tool]>,
        format: ReasoningFormat,
        previous: Option<&Self>,
    ) -> Result<Self, String> {
        if let Some(tools) = tools {
            let text = tool_prompt::render(
                &messages,
                effort.unwrap_or(ReasoningEffort::High),
                tools,
                format,
            )?;
            return Ok(Self {
                messages: Vec::new(),
                effort,
                message_ends: Vec::new(),
                encoding: text.encode(tokenizer, previous),
            });
        }
        let same_template = previous.filter(|prompt| prompt.effort == effort);
        let shared = same_template.map_or(0, |prompt| {
            messages
                .iter()
                .zip(&prompt.messages)
                .take_while(|(message, old)| message == old)
                .count()
        });
        let (mut text, mut message_ends) =
            if let Some(prompt) = same_template.filter(|_| shared > 0) {
                (
                    PromptText::prefix(&prompt.encoding, prompt.message_ends[shared - 1]),
                    prompt.message_ends[..shared].to_vec(),
                )
            } else {
                let mut header = PromptText::default();
                if let Some(effort) = effort {
                    let _ = write!(
                        header,
                        "<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n",
                        effort.name()
                    );
                }
                (header, Vec::new())
            };
        for message in &messages[shared..] {
            render_message(&mut text, message, effort.is_some())?;
            message_ends.push(text.text.len());
        }
        text.control("<|im_start|>assistant\n");
        if let Some(effort) = effort {
            text.control("<think>");
            if effort == ReasoningEffort::Off {
                text.control("</think>");
            }
        }
        Ok(Self {
            messages,
            effort,
            message_ends,
            encoding: text.encode(tokenizer, previous),
        })
    }

    pub(super) fn tokens(&self) -> &[u32] {
        self.encoding.tokens()
    }
}

fn render_message(
    out: &mut PromptText,
    message: &ChatMessageInput,
    with_reasoning: bool,
) -> Result<(), String> {
    let content = message.content.text();
    if with_reasoning {
        let role = match message.role.as_str() {
            "developer" => "system",
            "system" | "assistant" | "tool" | "user" => message.role.as_str(),
            role => return Err(format!("Unsupported Qwen4 message role: {role}")),
        };
        let _ = writeln!(out, "<|im_start|>{role}");
        match role {
            "assistant" => render_legacy_assistant(out, message, &content),
            "tool" => {
                out.data(&content);
                out.control("\n");
            }
            _ => out.data(&content),
        }
    } else {
        out.control("<|im_start|>");
        out.data(&message.role);
        out.control("\n");
        out.data(&content);
    }
    out.control("<|im_end|>\n");
    Ok(())
}

fn render_legacy_assistant(out: &mut PromptText, message: &ChatMessageInput, content: &str) {
    let supplied = message
        .reasoning_content
        .as_ref()
        .or(message.reasoning.as_ref());
    if supplied.is_none() {
        let trimmed = content.trim_start();
        if let Some(body) = trimmed.strip_prefix("<think>") {
            out.data(&content[..content.len() - trimmed.len()]);
            out.control("<think>");
            render_legacy_inline_body(out, body);
            return;
        }
        if content.contains("</think>") {
            out.control("<think>");
            render_legacy_inline_body(out, content);
            return;
        }
    }
    let reasoning = supplied.map_or_else(Default::default, |part| part.text());
    let answer = match content.strip_prefix(reasoning.as_ref()) {
        Some(answer) if !reasoning.is_empty() => answer.strip_prefix("</think>").unwrap_or(answer),
        _ => content,
    };
    out.control("<think>");
    out.data(&reasoning);
    out.control("</think>");
    out.data(answer);
}

fn render_legacy_inline_body(out: &mut PromptText, body: &str) {
    if let Some((reasoning, answer)) = body.split_once("</think>") {
        out.data(reasoning);
        out.control("</think>");
        out.data(answer);
    } else {
        out.data(body);
    }
}
