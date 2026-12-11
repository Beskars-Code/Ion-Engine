//! Axum HTTP and SSE handlers for the OpenAI-compatible API and `/metrics`.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use ion_engine::SamplingParams;
use ion_model::ChatMessage;
use tokio::sync::{OwnedRwLockReadGuard, mpsc};
use tokio_stream::wrappers::ReceiverStream;

use super::types::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatMessageOutput, CompletionChoice, CompletionChunk,
    CompletionChunkChoice, CompletionRequest, CompletionResponse, ErrorDetail, ErrorEnvelope,
    PromptTokensDetails, Usage,
};
use super::worker::{EnqueueError, GenerationJob, StreamEvent, WorkerHandle};

const DEFAULT_MAX_TOKENS: u32 = 256;
const STREAM_BUFFER_CAPACITY: usize = 64;
const SSE_SEND_TIMEOUT: Duration = Duration::from_secs(3);
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

pub async fn chat_completions(
    worker: WorkerHandle,
    req: ChatCompletionRequest,
    residency_guard: OwnedRwLockReadGuard<()>,
) -> Response {
    let model = match validate_model(&worker, req.model.as_deref()) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    if req.messages.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "messages must not be empty", None);
    }
    let prompt_text = if let Some(effort) = req.reasoning_effort
        && worker.uses_qwen4_chat()
    {
        match super::reasoning::format_qwen4(req.messages, effort) {
            Ok(prompt) => prompt,
            Err(role) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    format!("Unsupported Qwen4 message role: {role}"),
                    None,
                );
            }
        }
    } else {
        let messages: Vec<ChatMessage> = req
            .messages
            .into_iter()
            .map(|m| ChatMessage {
                role: m.role,
                content: m.content.into_text(),
            })
            .collect();
        worker.tokenizer.format_chat(&messages, true)
    };
    let prompt_tokens = worker.tokenizer.encode(&prompt_text);
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    if let Err(resp) = validate_lengths(&worker, &prompt_tokens, max_tokens) {
        return resp;
    }

    let sampling = build_sampling(req.temperature, req.top_p, req.top_k, req.seed);
    let stop_strings = req.stop.map_or_else(Vec::new, |s| s.into_vec());
    let (event_tx, event_rx) = mpsc::channel(STREAM_BUFFER_CAPACITY);
    if let Err(resp) = enqueue_or_error(
        &worker,
        GenerationJob {
            prompt_tokens,
            max_tokens,
            sampling,
            stop_strings,
            event_tx,
        },
    ) {
        return resp;
    }

    let id = format!(
        "chatcmpl-{}",
        NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_now();
    if req.stream.unwrap_or(false) {
        stream_chat_sse(id, created, model, event_rx, residency_guard)
    } else {
        let resp = collect_chat_json(id, created, model, event_rx).await;
        drop(residency_guard);
        resp
    }
}

pub async fn completions(
    worker: WorkerHandle,
    req: CompletionRequest,
    residency_guard: OwnedRwLockReadGuard<()>,
) -> Response {
    let model = match validate_model(&worker, req.model.as_deref()) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let prompt_text = match req.prompt.into_single() {
        Ok(p) => p,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg, None),
    };
    let prompt_tokens = worker.tokenizer.encode(&prompt_text);
    let max_tokens = req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    if let Err(resp) = validate_lengths(&worker, &prompt_tokens, max_tokens) {
        return resp;
    }

    let sampling = build_sampling(req.temperature, req.top_p, req.top_k, req.seed);
    let stop_strings = req.stop.map_or_else(Vec::new, |s| s.into_vec());
    let (event_tx, event_rx) = mpsc::channel(STREAM_BUFFER_CAPACITY);
    if let Err(resp) = enqueue_or_error(
        &worker,
        GenerationJob {
            prompt_tokens,
            max_tokens,
            sampling,
            stop_strings,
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
            None,
        ));
    }
    Ok(())
}

fn build_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    seed: Option<u64>,
) -> SamplingParams {
    SamplingParams {
        temperature: temperature.unwrap_or(0.0).max(0.0),
        top_p: top_p.unwrap_or(1.0).clamp(0.0, 1.0),
        top_k: top_k.unwrap_or(0),
        seed,
    }
}

async fn collect_chat_json(
    id: String,
    created: u64,
    model: String,
    mut rx: mpsc::Receiver<StreamEvent>,
) -> Response {
    let mut content = String::new();
    let mut finished = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta(piece) => content.push_str(&piece),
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

    Json(ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessageOutput {
                role: "assistant",
                content,
            },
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

fn stream_chat_sse(
    id: String,
    created: u64,
    model: String,
    mut rx: mpsc::Receiver<StreamEvent>,
    residency_guard: OwnedRwLockReadGuard<()>,
) -> Response {
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(STREAM_BUFFER_CAPACITY);
    tokio::spawn(async move {
        let mut residency_guard = Some(residency_guard);
        let mut sent_role = false;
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
                StreamEvent::Delta(piece) => {
                    let role = (!sent_role).then_some("assistant");
                    sent_role = true;
                    let chunk = ChatCompletionChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role,
                                content: Some(piece),
                            },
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
                    // Release GPU residency as soon as generation finishes; final SSE
                    // delivery is bounded separately by `SSE_SEND_TIMEOUT`.
                    residency_guard.take();
                    if !sent_role {
                        let role_chunk = ChatCompletionChunk {
                            id: id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatDelta {
                                    role: Some("assistant"),
                                    content: Some(String::new()),
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let _ = send_json_event(&sse_tx, &role_chunk).await;
                    }
                    let done_chunk = ChatCompletionChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: None,
                                content: None,
                            },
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
                    let _ = send_json_event(&sse_tx, &done_chunk).await;
                    let _ = send_raw_event(&sse_tx, Event::default().data("[DONE]")).await;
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
    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn collect_completion_json(
    id: String,
    created: u64,
    model: String,
    mut rx: mpsc::Receiver<StreamEvent>,
) -> Response {
    let mut text = String::new();
    let mut finished = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta(piece) => text.push_str(&piece),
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
    mut rx: mpsc::Receiver<StreamEvent>,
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
                StreamEvent::Delta(piece) => {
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
                    let _ = send_raw_event(&sse_tx, Event::default().data("[DONE]")).await;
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
    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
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

async fn send_json_event<T: serde::Serialize>(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    value: &T,
) -> Result<(), ()> {
    let json = serde_json::to_string(value).map_err(|_| ())?;
    send_raw_event(tx, Event::default().data(json)).await
}

async fn send_error_event(tx: &mpsc::Sender<Result<Event, Infallible>>, message: String) {
    let err = ErrorEnvelope {
        error: ErrorDetail {
            message,
            kind: "server_error",
            code: None,
        },
    };
    let _ = send_json_event(tx, &err).await;
}

fn api_error(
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
