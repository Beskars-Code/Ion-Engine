//! Qwen ChatML prompt formatting.

use std::fmt::Write as _;

/// One chat turn in an OpenAI-style messages list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Formats messages with the Qwen ChatML template (`<|im_start|>` / `<|im_end|>`).
pub(crate) fn format_qwen_chat(messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for msg in messages {
        let _ = write!(out, "<|im_start|>{}\n{}<|im_end|>\n", msg.role, msg.content);
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}
