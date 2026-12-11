//! Qwen4's text-only compatibility template, used for an explicit effort.
use std::fmt::Write;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use super::types::ChatMessageInput;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    #[serde(alias = "none")]
    Off,
    Low,
    High,
    Xhigh,
}

pub(super) fn format_qwen4(
    messages: Vec<ChatMessageInput>,
    effort: ReasoningEffort,
) -> Result<String, String> {
    let name = effort
        .to_possible_value()
        .expect("all effort variants are visible");
    let mut out = format!(
        "<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n",
        name.get_name()
    );
    for message in messages {
        let role = match message.role.as_str() {
            "developer" => "system",
            "system" | "assistant" | "tool" | "user" => message.role.as_str(),
            _ => return Err(message.role),
        };
        let content = message.content.into_text();
        let _ = writeln!(out, "<|im_start|>{role}");
        match role {
            "assistant" if content.trim_start().starts_with("<think>") => out.push_str(&content),
            "assistant" => {
                let reasoning = message
                    .reasoning_content
                    .or(message.reasoning)
                    .unwrap_or_default()
                    .into_text();
                out.push_str("<think>");
                if reasoning.is_empty() && content.contains("</think>") {
                    out.push_str(&content);
                } else {
                    let content = content
                        .strip_prefix(&reasoning)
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
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n<think>");
    if effort == ReasoningEffort::Off {
        out.push_str("</think>");
    }
    Ok(out)
}
