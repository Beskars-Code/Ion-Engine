//! Native HuggingFace `tokenizer.json` BPE tokenizer and Qwen chat template.

mod bpe;
mod chat;

use std::path::Path;

use bpe::BpeModel;
pub use chat::ChatMessage;

use crate::error::Result;

/// Byte-level BPE tokenizer loaded directly from a checkpoint's `tokenizer.json`.
pub struct Tokenizer {
    bpe: BpeModel,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        Ok(Self {
            bpe: BpeModel::from_file(path)?,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode(text)
    }

    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        self.bpe.decode(tokens, skip_special)
    }

    /// Appends `token`'s bytes to `pending_bytes` and returns any newly completed
    /// valid UTF-8 prefix, keeping partial multi-byte sequences buffered.
    pub fn decode_stream_step(
        &self,
        pending_bytes: &mut Vec<u8>,
        token: u32,
        skip_special: bool,
    ) -> String {
        self.bpe
            .decode_stream_step(pending_bytes, token, skip_special)
    }

    pub fn format_chat(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> String {
        chat::format_qwen_chat(messages, add_generation_prompt)
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.bpe.special_token_id(token)
    }
}
