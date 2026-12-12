use std::borrow::Cow;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use super::tool_calls::{ToolCall, ToolCallDelta, ToolChoice};

#[derive(Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessageInput>,
    pub reasoning_effort: Option<String>,
    pub reasoning_format: Option<super::ReasoningFormat>,
    pub tools: Option<Vec<Box<RawValue>>>,
    pub tool_choice: Option<ToolChoice>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(flatten)]
    pub logit_options: LogitOptionsRequest,
}

#[derive(Deserialize)]
pub struct LogitOptionsRequest {
    pub min_p: Option<f32>,
    pub logit_bias: Option<BTreeMap<String, f32>>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
}

#[derive(Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Deserialize, PartialEq)]
pub struct ChatMessageInput {
    pub role: String,
    #[serde(default)]
    pub content: MessageContent,
    #[serde(default, deserialize_with = "read_reasoning_content")]
    pub reasoning_content: Option<MessageContent>,
    pub reasoning: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    pub tool_call_id: Option<String>,
}

fn read_reasoning_content<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<MessageContent>, D::Error> {
    MessageContent::deserialize(d).map(Some)
}

#[derive(Deserialize, Default, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    #[default]
    Null,
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    pub fn text(&self) -> Cow<'_, str> {
        match self {
            Self::Null => Cow::Borrowed(""),
            Self::Text(s) => Cow::Borrowed(s),
            Self::Parts(parts) => Cow::Owned(
                parts
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::String(s) => Some(s.as_str()),
                        ContentPart::Object { text } => text.as_deref(),
                    })
                    .collect(),
            ),
        }
    }
}

#[derive(Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ContentPart {
    String(String),
    Object { text: Option<String> },
}

#[derive(Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: PromptParam,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(flatten)]
    pub logit_options: LogitOptionsRequest,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum PromptParam {
    Single(String),
    List(Vec<String>),
}

impl PromptParam {
    pub fn into_single(self) -> Result<String, &'static str> {
        match self {
            Self::Single(s) => Ok(s),
            Self::List(mut list) if list.len() == 1 => Ok(list.pop().expect("len == 1")),
            Self::List(list) if list.is_empty() => Err("prompt must not be empty"),
            Self::List(_) => {
                Err("multiple prompts in one /v1/completions request are not supported yet")
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) if !s.is_empty() => vec![s],
            Self::Single(_) => Vec::new(),
            Self::Multiple(list) => list.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Serialize)]
pub struct ModelListResponse {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

#[derive(Serialize)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<ion_model::ModelKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<ion_model::ModelCapability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defaults: Option<ion_model::MediaDefaults>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<String>,
    #[serde(default)]
    pub active: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct TextRuntimeOverrides {
    #[serde(default)]
    pub context: Option<u64>,
    #[serde(default)]
    pub speculate: Option<bool>,
    #[serde(default)]
    pub preload_ple: Option<bool>,
}

#[derive(Deserialize)]
pub struct SelectModelRequest {
    pub model: String,
    #[serde(flatten)]
    pub runtime: TextRuntimeOverrides,
}

#[derive(Deserialize)]
pub struct ImageGenerationApiRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub input_images: Vec<String>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub lora: Option<String>,
    #[serde(default)]
    pub lora_strength: Option<f32>,
    #[serde(default)]
    pub async_job: Option<bool>,
}

#[derive(Serialize)]
pub struct ImageDataItem {
    pub b64_json: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Serialize)]
pub struct ImageGenerationApiResponse {
    pub created: u64,
    pub model: String,
    pub seed: u64,
    pub steps: u32,
    pub elapsed_ms: u64,
    pub artifact_id: String,
    pub artifact_url: String,
    pub data: Vec<ImageDataItem>,
}

#[derive(Deserialize)]
pub struct VideoGenerationApiRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub first_frame_b64: Option<String>,
    #[serde(default)]
    pub last_frame_b64: Option<String>,
    #[serde(default)]
    pub reference_images_b64: Vec<String>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub frames: Option<u32>,
    #[serde(default)]
    pub fps: Option<u32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub audio: Option<bool>,
    #[serde(default)]
    pub lora: Option<String>,
    #[serde(default)]
    pub lora_strength: Option<f32>,
    #[serde(default)]
    pub async_job: Option<bool>,
}

#[derive(Serialize, Clone, Debug)]
pub struct VideoGenerationApiResponse {
    pub created: u64,
    pub model: String,
    pub seed: u64,
    pub steps: u32,
    pub elapsed_ms: u64,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub artifact_id: String,
    pub artifact_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_artifact_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview_artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview_artifact_url: Option<String>,
}

#[derive(Deserialize)]
pub struct MeshGenerationApiRequest {
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    /// Optional base64-encoded PNG/JPEG/WebP views of the object.
    #[serde(default)]
    pub input_images: Vec<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub texture_size: Option<u32>,
    #[serde(default)]
    pub target_faces: Option<u32>,
    #[serde(default)]
    pub sampler: ion_engine::MeshSampling,
    #[serde(default)]
    pub async_job: Option<bool>,
}

#[derive(Serialize)]
pub struct JobAcceptedResponse {
    pub job_id: String,
    pub status: &'static str,
    pub status_url: String,
    pub events_url: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct JobStatusResponse {
    pub job_id: String,
    pub model_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<ion_engine::ProgressEvent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_artifact_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview_artifact_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview_artifact_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertex_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
}

impl JobStatusResponse {
    /// A job that waits for the GPU: no progress, no result.
    pub fn queued(job_id: String, model_id: String) -> Self {
        Self {
            job_id,
            model_id,
            status: "queued".to_owned(),
            progress: None,
            error: None,
            artifact_id: None,
            artifact_url: None,
            audio_artifact_id: None,
            audio_artifact_url: None,
            preview_artifact_id: None,
            preview_artifact_url: None,
            width: None,
            height: None,
            frames: None,
            fps: None,
            vertex_count: None,
            face_count: None,
            seed: None,
            elapsed_ms: None,
        }
    }
}

#[derive(Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessageOutput,
    pub finish_reason: &'static str,
}

#[derive(Serialize)]
pub struct ChatMessageOutput {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Serialize)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: ChatDelta,
    pub finish_reason: Option<&'static str>,
}

#[derive(Default, Serialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallDelta>,
}

#[derive(Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Serialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: u32,
    pub logprobs: Option<()>,
    pub finish_reason: &'static str,
}

#[derive(Serialize)]
pub struct CompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Serialize)]
pub struct CompletionChunkChoice {
    pub text: String,
    pub index: u32,
    pub logprobs: Option<()>,
    pub finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
pub struct ErrorEnvelope {
    pub error: ErrorDetail,
}

#[derive(Serialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub code: Option<&'static str>,
}
