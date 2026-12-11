use std::fmt::Write;

use super::reasoning::ReasoningEffort;
use super::tool_calls::{Arguments, CALL_CLOSE, CALL_OPEN, Tool, ToolFunction};
use super::types::ChatMessageInput;

const TOOLS_INTRO: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_FORMAT: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

pub(super) fn render(
    messages: &[ChatMessageInput],
    effort: ReasoningEffort,
    tools: &[Tool],
) -> Result<String, String> {
    let mut text = String::new();
    let _ = write!(
        text,
        "<|im_start|>system\nReasoning effort is set to {}.",
        effort.name()
    );
    if !tools.is_empty() {
        text.push_str("\n\n");
        text.push_str(TOOLS_INTRO);
        for tool in tools {
            text.push_str(&reference_json(tool.schema()));
            text.push('\n');
        }
        text.push_str(TOOLS_FORMAT);
    }
    text.push_str("<|im_end|>\n");

    for message in ordered_messages(messages) {
        render_message(&mut text, message)?;
    }
    text.push_str("<|im_start|>assistant\n<think>");
    if effort == ReasoningEffort::Off {
        text.push_str("</think>");
    }
    Ok(text)
}

fn ordered_messages(messages: &[ChatMessageInput]) -> Vec<&ChatMessageInput> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut calls = &[][..];
    let mut remaining = messages;
    while let Some((message, tail)) = remaining.split_first() {
        if message.role == "tool" {
            let count = remaining
                .iter()
                .take_while(|msg| msg.role == "tool")
                .count();
            let run = &remaining[..count];
            let positions: Option<Vec<_>> = run
                .iter()
                .map(|msg| {
                    let id = msg.tool_call_id.as_deref()?;
                    calls
                        .iter()
                        .position(|call: &super::tool_calls::ToolCall| call.id == id)
                })
                .collect();
            if let Some(positions) = positions {
                let mut ranked = positions.into_iter().zip(run).collect::<Vec<_>>();
                ranked.sort_by_key(|(position, _)| *position);
                ordered.extend(ranked.into_iter().map(|(_, msg)| msg));
            } else {
                ordered.extend(run);
            }
            remaining = &remaining[count..];
            continue;
        }
        if message.role == "assistant" {
            calls = message.tool_calls.as_deref().unwrap_or_default();
        }
        ordered.push(message);
        remaining = tail;
    }
    ordered
}

fn render_message(text: &mut String, message: &ChatMessageInput) -> Result<(), String> {
    let role = match message.role.as_str() {
        "developer" => "system",
        "system" | "user" | "assistant" | "tool" => &message.role,
        role => return Err(format!("Unsupported Qwen4 message role: {role}")),
    };
    let _ = writeln!(text, "<|im_start|>{role}");
    match role {
        "assistant" => render_assistant(text, message)?,
        "tool" => {
            let _ = writeln!(text, "{}", message.content.text());
        }
        _ => text.push_str(&message.content.text()),
    }
    text.push_str("<|im_end|>\n");
    Ok(())
}

fn render_assistant(text: &mut String, message: &ChatMessageInput) -> Result<(), String> {
    let reasoning = message
        .reasoning_content
        .as_ref()
        .or(message.reasoning.as_ref())
        .map_or_else(Default::default, |part| part.text());
    let content = message.content.text();
    let (reasoning, content) = if message.reasoning_content.is_some() || message.reasoning.is_some()
    {
        (reasoning.as_ref(), content.as_ref())
    } else {
        inline_reasoning(&content)
    };
    let _ = write!(
        text,
        "<think>{}</think>{}",
        reasoning.trim(),
        content.trim()
    );
    for call in message.tool_calls.iter().flatten() {
        render_call(text, &call.function)?;
    }
    Ok(())
}

fn inline_reasoning(content: &str) -> (&str, &str) {
    let body = content.strip_prefix("<think>").unwrap_or(content);
    body.split_once("</think>").unwrap_or(("", content))
}

fn render_call(text: &mut String, function: &ToolFunction) -> Result<(), String> {
    let _ = writeln!(text, "{CALL_OPEN}\n<function={}>", function.name);
    if !function.arguments.trim().is_empty() {
        let args: Arguments = serde_json::from_str(&function.arguments)
            .map_err(|err| format!("Invalid tool arguments for {}: {err}", function.name))?;
        for (name, value) in args.0 {
            let value = serde_json::from_str::<String>(value.get())
                .unwrap_or_else(|_| reference_json(value.get()));
            let _ = writeln!(text, "<parameter={name}>\n{value}\n</parameter>");
        }
    }
    let _ = write!(text, "</function>\n{CALL_CLOSE}");
    Ok(())
}

fn reference_json(raw: &str) -> String {
    let mut json = String::new();
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                let rest = chars.as_str();
                let mut escaped = false;
                let end = chars.by_ref().find_map(|ch| {
                    let end = ch == '"' && !escaped;
                    escaped = ch == '\\' && !escaped;
                    end.then_some(())
                });
                debug_assert!(end.is_some());
                let consumed = rest.len() - chars.as_str().len();
                let quoted = &raw[raw.len() - rest.len() - 1..raw.len() - rest.len() + consumed];
                let decoded: String = serde_json::from_str(quoted).expect("validated JSON string");
                json.push_str(&serde_json::to_string(&decoded).expect("string is serializable"));
            }
            ':' => json.push_str(": "),
            ',' => json.push_str(", "),
            c if c.is_ascii_whitespace() => {}
            c => json.push(c),
        }
    }
    json
}
