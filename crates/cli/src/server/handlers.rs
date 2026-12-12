use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::http::StatusCode;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use ion_engine::{LogitOptions, SamplingParams};
use tokio::sync::{OwnedRwLockReadGuard, mpsc};

use super::chat_response::{AssistantOutput, ChatResponse};
use super::reasoning::{ReasoningEffort, ReasoningFormat};
use super::sse::sse_response;
use super::tool_calls::{Tool, ToolChoice, ToolOutput};
use super::types::{
    ChatCompletionRequest, CompletionChoice, CompletionChunk, CompletionChunkChoice,
    CompletionRequest, CompletionResponse, ErrorDetail, ErrorEnvelope, LogitOptionsRequest,
    PromptTokensDetails, Usage,
};
use super::worker::{EnqueueError, GenerationJob, StreamEvent, StreamReceiver, WorkerHandle};

const DEFAULT_MAX_TOKENS: u32 = 256;
pub(super) const STREAM_BUFFER_CAPACITY: usize = 64;
const SSE_SEND_TIMEOUT: Duration = Duration::from_secs(3);
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

pub async fn chat_completions(
    worker: WorkerHandle,
    req: ChatCompletionRequest,
    residency_guard: OwnedRwLockReadGuard<()>,
    default_format: ReasoningFormat,
) -> Response {
    let started_at = Instant::now();
    let model = match validate_model(&worker, req.model.as_deref()) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let sampling = match build_sampling(
        &worker,
        req.temperature,
        req.top_p,
        req.top_k,
        req.seed,
        req.logit_options,
    ) {
        Ok(sampling) => sampling,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, message, None),
    };
    if req.messages.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "messages must not be empty", None);
    }
    let tool_chat = req.tools.is_some()
        || req.messages.iter().any(|msg| {
            msg.role == "tool" || msg.tool_calls.is_some() || msg.tool_call_id.is_some()
        });
    let qwen4 = worker.uses_qwen4_chat();
    if tool_chat && !qwen4 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "Tool calling requires a Qwen4 model",
            None,
        );
    }
    let tools: Arc<[Tool]> = match req
        .tools
        .unwrap_or_default()
        .into_iter()
        .map(Tool::from_schema)
        .collect()
    {
        Ok(tools) => tools,
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                format!("Invalid tool definition: {error}"),
                None,
            );
        }
    };
    let allow_calls = tool_chat && req.tool_choice != Some(ToolChoice::None);
    let format = req.reasoning_format.unwrap_or(default_format);
    let reference_chat = qwen4 && (tool_chat || format == ReasoningFormat::Split);
    let effort = match req
        .reasoning_effort
        .as_deref()
        .map(ReasoningEffort::from_request)
    {
        Some(Some(effort)) => qwen4.then_some(effort),
        Some(None) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "Unknown reasoning_effort {:?}; expected off, none, minimal, low, medium, high, xhigh, or max",
                    req.reasoning_effort.as_deref().unwrap_or_default()
                ),
                None,
            );
        }
        None => reference_chat.then_some(ReasoningEffort::High),
    };
    let output = AssistantOutput::new(
        format,
        effort.is_some_and(|effort| effort != ReasoningEffort::Off),
        allow_calls.then(|| ToolOutput::new(Arc::clone(&tools))),
    );
    let encode_worker = worker.clone();
    let prompt_tokens = match tokio::task::spawn_blocking(move || {
        let tools = reference_chat.then_some(if allow_calls { tools.as_ref() } else { &[] });
        encode_worker.encode_chat_prompt(req.messages, effort, tools, format)
    })
    .await
    {
        Ok(Ok(tokens)) => tokens,
        Ok(Err(message)) => return api_error(StatusCode::BAD_REQUEST, message, None),
        Err(error) => {
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, error.to_string(), None);
        }
    };
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    if let Err(resp) = validate_lengths(&worker, &prompt_tokens, max_tokens) {
        return resp;
    }

    let stop_strings = req.stop.map_or_else(Vec::new, |s| s.into_vec());
    let (event_tx, event_rx) = worker.stream_channel(STREAM_BUFFER_CAPACITY, allow_calls);
    if let Err(resp) = enqueue_or_error(
        &worker,
        GenerationJob {
            started_at,
            prompt_tokens,
            max_tokens,
            sampling,
            stop_strings,
            preserve_tool_calls: allow_calls,
            event_tx,
        },
    ) {
        return resp;
    }

    let response = ChatResponse {
        id: format!(
            "chatcmpl-{}",
            NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
        ),
        created: unix_now(),
        model,
    };
    if req.stream.unwrap_or(false) {
        response.stream(
            event_rx,
            residency_guard,
            output,
            req.stream_options.map(|options| options.include_usage),
        )
    } else {
        let resp = response.collect(event_rx, output).await;
        drop(residency_guard);
        resp
    }
}

pub async fn completions(
    worker: WorkerHandle,
    req: CompletionRequest,
    residency_guard: OwnedRwLockReadGuard<()>,
) -> Response {
    let started_at = Instant::now();
    let model = match validate_model(&worker, req.model.as_deref()) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let sampling = match build_sampling(
        &worker,
        req.temperature,
        req.top_p,
        req.top_k,
        req.seed,
        req.logit_options,
    ) {
        Ok(sampling) => sampling,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, message, None),
    };
    let prompt_text = match req.prompt.into_single() {
        Ok(p) => p,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg, None),
    };
    let tokenizer = worker.tokenizer.clone();
    let prompt_tokens =
        match tokio::task::spawn_blocking(move || tokenizer.encode(&prompt_text)).await {
            Ok(tokens) => tokens,
            Err(error) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, error.to_string(), None);
            }
        };
    let max_tokens = req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    if let Err(resp) = validate_lengths(&worker, &prompt_tokens, max_tokens) {
        return resp;
    }

    let stop_strings = req.stop.map_or_else(Vec::new, |s| s.into_vec());
    let (event_tx, event_rx) = worker.stream_channel(STREAM_BUFFER_CAPACITY, false);
    if let Err(resp) = enqueue_or_error(
        &worker,
        GenerationJob {
            started_at,
            prompt_tokens,
            max_tokens,
            sampling,
            stop_strings,
            preserve_tool_calls: false,
            event_tx,
        },
    ) {
        return resp;
    }

    let id = format!("cmpl-{}", NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed));
    let created = unix_now();
    if req.stream.unwrap_or(false) {
        stream_completion_sse(id, created, model, event_rx, residency_guard)
    } else {
        let resp = collect_completion_json(id, created, model, event_rx).await;
        drop(residency_guard);
        resp
    }
}

fn validate_model(worker: &WorkerHandle, requested: Option<&str>) -> Result<String, Response> {
    match requested {
        None => Ok(worker.model_id.clone()),
        Some(name) if name == worker.model_id => Ok(worker.model_id.clone()),
        Some(name) => Err(api_error(
            StatusCode::NOT_FOUND,
            format!("model `{name}` not found; serving `{}`", worker.model_id),
            Some("model_not_found"),
        )),
    }
}

fn enqueue_or_error(worker: &WorkerHandle, job: GenerationJob) -> Result<(), Response> {
    match worker.enqueue(job) {
        Ok(()) => Ok(()),
        Err(EnqueueError::ContextCapacity {
            required_blocks,
            total_blocks,
        }) => Err(api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "request requires {required_blocks} KV cache blocks, but context capacity is {total_blocks} blocks"
            ),
            Some("context_length_exceeded"),
        )),
        Err(EnqueueError::Overloaded) => Err(api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "inference queue is full; retry later",
            Some("server_overloaded"),
        )),
        Err(EnqueueError::Closed) => Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "GPU worker is no longer running",
            None,
        )),
    }
}

fn validate_lengths(
    worker: &WorkerHandle,
    prompt_tokens: &[u32],
    max_tokens: u32,
) -> Result<(), Response> {
    if prompt_tokens.is_empty() {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "prompt encoded to zero tokens",
            None,
        ));
    }
    if max_tokens == 0 {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "max_tokens must be at least 1",
            None,
        ));
    }
    if prompt_tokens.len() >= worker.max_context {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "prompt length {} reaches or exceeds max context {}",
                prompt_tokens.len(),
                worker.max_context
            ),
            Some("context_length_exceeded"),
        ));
    }
    Ok(())
}

fn build_sampling(
    worker: &WorkerHandle,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    seed: Option<u64>,
    request: LogitOptionsRequest,
) -> Result<SamplingParams, String> {
    let min_p = request.min_p.unwrap_or(0.0);
    if !(0.0..=1.0).contains(&min_p) {
        return Err("min_p must be between 0 and 1".into());
    }
    let repetition_penalty = request.repetition_penalty.unwrap_or(1.0);
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return Err("repetition_penalty must be finite and greater than 0".into());
    }
    let presence_penalty = request.presence_penalty.unwrap_or(0.0);
    let frequency_penalty = request.frequency_penalty.unwrap_or(0.0);
    for (name, value) in [
        ("presence_penalty", presence_penalty),
        ("frequency_penalty", frequency_penalty),
    ] {
        if !(-2.0..=2.0).contains(&value) {
            return Err(format!("{name} must be between -2 and 2"));
        }
    }
    let mut logit_bias = std::collections::BTreeMap::new();
    for (key, bias) in request.logit_bias.unwrap_or_default() {
        let id = key
            .parse::<u32>()
            .map_err(|_| format!("logit_bias key {key:?} must be a token ID"))?;
        if key != id.to_string() {
            return Err(format!("logit_bias key {key:?} must be a decimal token ID"));
        }
        if id >= worker.vocab_size {
            return Err(format!(
                "logit_bias token ID {id} is outside the model vocabulary"
            ));
        }
        if !(-100.0..=100.0).contains(&bias) {
            return Err(format!(
                "logit_bias for token ID {id} must be between -100 and 100"
            ));
        }
        if bias != 0.0 {
            logit_bias.insert(id, bias);
        }
    }
    let options = LogitOptions {
        logit_bias,
        min_p,
        repetition_penalty,
        presence_penalty,
        frequency_penalty,
    };
    let active = min_p > 0.0 || !options.logit_bias.is_empty() || options.has_history_penalties();
    Ok(SamplingParams {
        temperature: temperature.unwrap_or(0.0).max(0.0),
        top_p: top_p.unwrap_or(1.0).clamp(0.0, 1.0),
        top_k: top_k.unwrap_or(0),
        seed,
        logit_options: active.then(|| Arc::new(options)),
    })
}

async fn collect_completion_json(
    id: String,
    created: u64,
    model: String,
    mut rx: StreamReceiver,
) -> Response {
    let mut text = String::new();
    let mut finished = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta(delta) => text.push_str(&rx.decode(delta)),
            StreamEvent::Finished {
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                finish_reason,
            } => {
                finished = Some((
                    prompt_tokens,
                    cached_prompt_tokens,
                    completion_tokens,
                    finish_reason,
                ));
                break;
            }
            StreamEvent::Failed(msg) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, msg, None);
            }
        }
    }

    let Some((prompt_tokens, cached_prompt_tokens, completion_tokens, finish_reason)) = finished
    else {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation worker terminated before completing request",
            None,
        );
    };

    Json(CompletionResponse {
        id,
        object: "text_completion",
        created,
        model,
        choices: vec![CompletionChoice {
            text,
            index: 0,
            logprobs: None,
            finish_reason,
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: cached_prompt_tokens,
            }),
        },
    })
    .into_response()
}

fn stream_completion_sse(
    id: String,
    created: u64,
    model: String,
    mut rx: StreamReceiver,
    residency_guard: OwnedRwLockReadGuard<()>,
) -> Response {
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(STREAM_BUFFER_CAPACITY);
    tokio::spawn(async move {
        let mut residency_guard = Some(residency_guard);
        loop {
            let ev = tokio::select! {
                biased;
                _ = sse_tx.closed() => return,
                ev = rx.recv() => match ev {
                    Some(ev) => ev,
                    None => break,
                },
            };
            match ev {
                StreamEvent::Delta(delta) => {
                    let piece = rx.decode(delta);
                    if piece.is_empty() {
                        continue;
                    }
                    let chunk = CompletionChunk {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChunkChoice {
                            text: piece,
                            index: 0,
                            logprobs: None,
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if send_json_event(&sse_tx, &chunk).await.is_err() {
                        return;
                    }
                }
                StreamEvent::Finished {
                    prompt_tokens,
                    cached_prompt_tokens,
                    completion_tokens,
                    finish_reason,
                } => {
                    residency_guard.take();
                    let chunk = CompletionChunk {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChunkChoice {
                            text: String::new(),
                            index: 0,
                            logprobs: None,
                            finish_reason: Some(finish_reason),
                        }],
                        usage: Some(Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                            prompt_tokens_details: Some(PromptTokensDetails {
                                cached_tokens: cached_prompt_tokens,
                            }),
                        }),
                    };
                    let _ = send_json_event(&sse_tx, &chunk).await;
                    return;
                }
                StreamEvent::Failed(message) => {
                    residency_guard.take();
                    send_error_event(&sse_tx, message).await;
                    return;
                }
            }
        }
        residency_guard.take();
        send_error_event(
            &sse_tx,
            "generation worker terminated before completing stream".to_owned(),
        )
        .await;
    });
    sse_response(sse_rx)
}

async fn send_raw_event(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    event: Event,
) -> Result<(), ()> {
    tokio::time::timeout(SSE_SEND_TIMEOUT, tx.send(Ok(event)))
        .await
        .map_err(|_| ())?
        .map_err(|_| ())
}

pub(super) async fn send_json_event<T: serde::Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    value: &T,
) -> Result<(), ()> {
    let json = serde_json::to_string(value).map_err(|_| ())?;
    send_raw_event(tx, Event::default().data(json)).await
}

pub(super) async fn send_error_event(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    message: String,
) {
    let err = ErrorEnvelope {
        error: ErrorDetail {
            message,
            kind: "server_error",
            code: None,
        },
    };
    let _ = send_json_event(tx, &err).await;
}

pub(super) fn api_error(
    status: StatusCode,
    message: impl Into<String>,
    code: Option<&'static str>,
) -> Response {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(ErrorEnvelope {
            error: ErrorDetail {
                message: message.into(),
                kind,
                code,
            },
        }),
    )
        .into_response()
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
