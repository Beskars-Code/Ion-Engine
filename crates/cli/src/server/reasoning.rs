use std::fmt::Write;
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

impl ChatPrompt {
    pub(super) fn encode(
        tokenizer: &Arc<Tokenizer>,
        messages: Vec<ChatMessageInput>,
        effort: Option<ReasoningEffort>,
        tools: Option<&[Tool]>,
        previous: Option<&Self>,
    ) -> Result<Self, String> {
        if let Some(tools) = tools {
            let text =
                tool_prompt::render(&messages, effort.unwrap_or(ReasoningEffort::High), tools)?;
            return Ok(Self {
                messages: Vec::new(),
                effort,
                message_ends: Vec::new(),
                encoding: tokenizer
                    .encode_with_prefix(text, previous.map(|prompt| &prompt.encoding)),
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
                    prompt.encoding.text()[..prompt.message_ends[shared - 1]].to_owned(),
                    prompt.message_ends[..shared].to_vec(),
                )
            } else {
                let header = effort.map_or_else(String::new, |effort| {
                    format!(
                        "<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n",
                        effort.name()
                    )
                });
                (header, Vec::new())
            };
        for message in &messages[shared..] {
            render_message(&mut text, message, effort.is_some())?;
            message_ends.push(text.len());
        }
        text.push_str("<|im_start|>assistant\n");
        if let Some(effort) = effort {
            text.push_str("<think>");
            if effort == ReasoningEffort::Off {
                text.push_str("</think>");
            }
        }
        Ok(Self {
            messages,
            effort,
            message_ends,
            encoding: tokenizer.encode_with_prefix(text, previous.map(|prompt| &prompt.encoding)),
        })
    }

    pub(super) fn tokens(&self) -> &[u32] {
        self.encoding.tokens()
    }
}

fn render_message(
    out: &mut String,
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
            "assistant" if content.trim_start().starts_with("<think>") => out.push_str(&content),
            "assistant" => {
                let reasoning = message
                    .reasoning_content
                    .as_ref()
                    .or(message.reasoning.as_ref())
                    .map_or_else(Default::default, |part| part.text());
                out.push_str("<think>");
                if reasoning.is_empty() && content.contains("</think>") {
                    out.push_str(&content);
                } else {
                    let content = content
                        .strip_prefix(reasoning.as_ref())
                        .unwrap_or(&content)
                        .strip_prefix("</think>")
                        .unwrap_or(&content);
                    let _ = write!(out, "{reasoning}</think>{content}");
                }
            }
            "tool" => {
                let _ = writeln!(out, "{content}");
            }
            _ => out.push_str(&content),
        }
    } else {
        let _ = write!(out, "<|im_start|>{}\n{content}", message.role);
    }
    out.push_str("<|im_end|>\n");
    Ok(())
}
