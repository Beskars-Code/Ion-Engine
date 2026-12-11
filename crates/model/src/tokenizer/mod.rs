mod bpe;
mod chat;

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use bpe::BpeModel;
pub use chat::ChatMessage;

use crate::error::Result;

pub struct Tokenizer {
    bpe: BpeModel,
}

pub struct PromptEncoding {
    tokenizer: Arc<Tokenizer>,
    text: String,
    data: Vec<Range<usize>>,
    tokens: Vec<u32>,
    boundaries: Vec<(usize, usize)>,
}

impl PromptEncoding {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn data_ranges(&self) -> &[Range<usize>] {
        &self.data
    }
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

    pub fn encode_with_prefix(
        self: &Arc<Self>,
        text: String,
        previous: Option<&PromptEncoding>,
    ) -> PromptEncoding {
        self.encode_with_data_ranges(text, Vec::new(), previous)
    }

    pub fn encode_with_data_ranges(
        self: &Arc<Self>,
        text: String,
        data: Vec<Range<usize>>,
        previous: Option<&PromptEncoding>,
    ) -> PromptEncoding {
        let mut start = 0;
        let mut tokens = Vec::new();
        let mut boundaries = Vec::new();
        if let Some(previous) = previous.filter(|old| Arc::ptr_eq(self, &old.tokenizer)) {
            let common_text = text
                .bytes()
                .zip(previous.text.bytes())
                .take_while(|(current, old)| current == old)
                .count();
            let common_bytes = common_text.min(common_data_boundary(&data, &previous.data));
            if common_bytes == text.len() && common_bytes == previous.text.len() {
                start = common_bytes;
                tokens.clone_from(&previous.tokens);
                boundaries.clone_from(&previous.boundaries);
            } else {
                let safe_bytes = common_bytes.saturating_sub(self.bpe.max_special_token_bytes);
                let count = previous
                    .boundaries
                    .partition_point(|(end, _)| *end <= safe_bytes);
                if let Some(&(end, token_count)) = previous.boundaries[..count].last() {
                    start = end;
                    tokens.extend_from_slice(&previous.tokens[..token_count]);
                    boundaries.extend_from_slice(&previous.boundaries[..count]);
                }
            }
        }
        self.bpe
            .encode_from(&text, start, &data, &mut tokens, |bytes, count| {
                boundaries.push((bytes, count));
            });
        PromptEncoding {
            tokenizer: Arc::clone(self),
            text,
            data,
            tokens,
            boundaries,
        }
    }

    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        self.bpe.decode(tokens, skip_special)
    }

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

fn common_data_boundary(current: &[Range<usize>], previous: &[Range<usize>]) -> usize {
    for (current, previous) in current.iter().zip(previous) {
        if current.start != previous.start {
            return current.start.min(previous.start);
        }
        if current.end != previous.end {
            return current.end.min(previous.end);
        }
    }
    let shared = current.len().min(previous.len());
    current
        .get(shared)
        .or_else(|| previous.get(shared))
        .map_or(usize::MAX, |range| range.start)
}
