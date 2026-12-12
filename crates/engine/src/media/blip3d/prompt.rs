//! Prompt wording and the structural token filter of `BLIP-3D` conditioning.

use ion_model::Tokenizer;

/// Task tag the model was trained with, in front of every user turn.
const TASK_TAG: &str = "[3D Gen] ";

/// Chat markers whose hidden states never reach the connector.
const STRUCTURAL_TOKENS: [&str; 6] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<think>",
    "</think>",
];

/// Role words dropped wherever they occur, inside a caption too (the model was trained that way).
const ROLE_WORDS: [&str; 2] = ["user", "assistant"];

/// User turn content for text to 3D.
pub fn text_prompt(caption: &str) -> String {
    format!("{TASK_TAG}Generate a 3D asset: {caption}")
}

/// User turn content for image to 3D: one image block per view, then the instruction.
pub fn image_prompt(views: usize) -> String {
    let blocks = "<|vision_start|><|image_pad|><|vision_end|>".repeat(views);
    format!("{TASK_TAG}{blocks}\nReconstruct this object in 3D.")
}

/// Decides which Qwen hidden rows are conditioning and which are chat scaffolding.
pub struct StructuralFilter {
    dropped: Vec<u32>,
}

impl StructuralFilter {
    pub fn new(tokenizer: &Tokenizer) -> Self {
        let markers = STRUCTURAL_TOKENS
            .iter()
            .filter_map(|token| tokenizer.special_token_id(token));
        let roles = ROLE_WORDS.iter().flat_map(|word| tokenizer.encode(word));
        Self {
            dropped: markers.chain(roles).collect(),
        }
    }

    pub fn keeps(&self, token_id: u32) -> bool {
        !self.dropped.contains(&token_id)
    }
}
