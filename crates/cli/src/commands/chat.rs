use crate::tui::{ChatCliArgs, run_chat};

pub fn chat(
    url: String,
    prompt: Option<String>,
    system: Option<String>,
    max_tokens: u32,
    temperature: f32,
    reasoning_effort: Option<crate::ReasoningEffort>,
) -> anyhow::Result<()> {
    run_chat(ChatCliArgs {
        url,
        prompt,
        system,
        max_tokens,
        temperature,
        reasoning_effort,
    })
}
