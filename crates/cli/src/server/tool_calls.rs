use std::fmt::{self, Write};
use std::sync::Arc;

use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, value::RawValue};

pub(super) const CALL_OPEN: &str = "<tool_call>";
pub(super) const CALL_CLOSE: &str = "</tool_call>";

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoice {
    Auto,
    None,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum ToolKind {
    Function,
}

#[derive(Deserialize)]
struct FunctionSchema {
    name: String,
    #[serde(default)]
    parameters: Value,
}

#[derive(Deserialize)]
struct ToolSchema {
    #[serde(rename = "type")]
    _kind: ToolKind,
    function: FunctionSchema,
}

pub(super) struct Tool {
    schema: Box<RawValue>,
    function: FunctionSchema,
}

impl Tool {
    pub(super) fn from_schema(schema: Box<RawValue>) -> serde_json::Result<Self> {
        let ToolSchema { function, .. } = serde_json::from_str(schema.get())?;
        Ok(Self { schema, function })
    }

    pub(super) fn schema(&self) -> &str {
        self.schema.get()
    }
}

#[derive(Deserialize, PartialEq, Serialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    kind: ToolKind,
    pub function: ToolFunction,
}

#[derive(Deserialize, PartialEq, Serialize)]
pub struct ToolFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Serialize)]
pub struct ToolCallDelta {
    pub index: usize,
    #[serde(flatten)]
    pub call: ToolCall,
}

pub(super) struct Arguments(pub(super) Vec<(String, Box<RawValue>)>);

impl<'de> Deserialize<'de> for Arguments {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ArgumentVisitor;

        impl<'de> Visitor<'de> for ArgumentVisitor {
            type Value = Arguments;

            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                out.write_str("an object of tool arguments")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Arguments, A::Error> {
                let mut args = Arguments(Vec::new());
                while let Some((key, value)) = map.next_entry()? {
                    args.insert(key, value);
                }
                Ok(args)
            }
        }

        deserializer.deserialize_map(ArgumentVisitor)
    }
}

impl Arguments {
    fn insert(&mut self, key: String, value: Box<RawValue>) {
        if let Some((_, current)) = self.0.iter_mut().find(|(name, _)| *name == key) {
            *current = value;
        } else {
            self.0.push((key, value));
        }
    }

    fn into_json(self) -> String {
        let mut json = String::from("{");
        for (index, (key, value)) in self.0.into_iter().enumerate() {
            if index > 0 {
                json.push(',');
            }
            let key = serde_json::to_string(&key).expect("string is serializable");
            let _ = write!(json, "{key}:{}", value.get());
        }
        json.push('}');
        json
    }
}

pub(super) struct ToolOutput {
    tools: Arc<[Tool]>,
    pending: String,
}

impl ToolOutput {
    pub(super) fn new(tools: Arc<[Tool]>) -> Self {
        Self {
            tools,
            pending: String::new(),
        }
    }

    pub(super) fn push(&mut self, piece: String) -> String {
        self.pending.push_str(&piece);
        let end = if let Some(start) = self.pending.find(CALL_OPEN) {
            start
        } else {
            let held = (1..CALL_OPEN.len())
                .rev()
                .find(|&len| self.pending.ends_with(&CALL_OPEN[..len]))
                .unwrap_or(0);
            self.pending.len() - held
        };
        self.pending.drain(..end).collect()
    }

    pub(super) fn finish(self, id: &str) -> Result<Vec<ToolCall>, String> {
        parse_calls(&self.pending, &self.tools, id).ok_or(self.pending)
    }
}

fn parse_calls(mut text: &str, tools: &[Tool], id: &str) -> Option<Vec<ToolCall>> {
    let mut calls = Vec::new();
    while !text.is_empty() {
        let body = text.strip_prefix(CALL_OPEN)?;
        let (body, rest) = body.split_once(CALL_CLOSE)?;
        let function = parse_function(body, tools)?;
        calls.push(ToolCall {
            id: format!("call_{id}_{}", calls.len()),
            kind: ToolKind::Function,
            function,
        });
        text = rest.trim_start();
    }
    Some(calls)
}

fn parse_function(body: &str, tools: &[Tool]) -> Option<ToolFunction> {
    let (name, parameters) = field_header(strip_line_break(body)?, "<function=")?;
    let parameters = strip_last_line_break(parameters)?.strip_suffix("</function>")?;
    let properties = tools
        .iter()
        .find(|tool| tool.function.name == name)
        .map(|tool| &tool.function.parameters["properties"]);
    let arguments = parse_arguments(parameters, properties)?;
    Some(ToolFunction {
        name: name.to_owned(),
        arguments,
    })
}

fn parse_arguments(mut body: &str, properties: Option<&Value>) -> Option<String> {
    let mut args = Arguments(Vec::new());
    while !body.is_empty() {
        let (key, rest) = field_header(body, "<parameter=")?;
        let (value, rest) = rest.split_once("\n</parameter>")?;
        let value = value.strip_suffix('\r').unwrap_or(value);
        let is_string = properties.is_some_and(|schema| schema[key]["type"] == "string");
        let raw = (!is_string)
            .then(|| serde_json::from_str::<Box<RawValue>>(value).ok())
            .flatten()
            .unwrap_or_else(|| {
                let json = serde_json::to_string(value).expect("string is serializable");
                RawValue::from_string(json).expect("serialized string is JSON")
            });
        args.insert(key.to_owned(), raw);
        body = strip_line_break(rest)?;
    }
    Some(args.into_json())
}

fn field_header<'a>(text: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let (header, rest) = text.strip_prefix(prefix)?.split_once('\n')?;
    let name = header.trim_end_matches('\r').strip_suffix('>')?;
    (!name.is_empty() && !name.contains(['<', '>'])).then_some((name, rest))
}

fn strip_line_break(text: &str) -> Option<&str> {
    text.strip_prefix("\r\n")
        .or_else(|| text.strip_prefix('\n'))
}

fn strip_last_line_break(text: &str) -> Option<&str> {
    text.strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
}
