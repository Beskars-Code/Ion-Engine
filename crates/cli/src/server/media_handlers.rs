//! HTTP/SSE handlers for multi-model selection, image generation/editing,
//! video and mesh generation, job progress/cancellation, and generated media artifacts.

use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use ion_engine::media::codec::{decode_image_bytes, inspect_image_dimensions};
use ion_engine::media::mesh::{DEFAULT_MESH_FACES, DEFAULT_MESH_TEXTURE_SIZE, MAX_MESH_VIEWS};
use ion_engine::media::{
    MAX_AGGREGATE_INPUT_PIXELS, MAX_IMAGE_INPUTS, MAX_INPUT_IMAGE_DIM, MAX_VIDEO_REFERENCES,
};
use ion_engine::{ImageBuffer, ImageRequest, MeshRequest, VideoRequest};
use ion_model::{ModelKind, ModelManifest};
use tokio::sync::{broadcast, mpsc};
use tokio_stream::wrappers::ReceiverStream;

use super::handlers;
use super::hub::{HubError, ServerHub, is_terminal_status};
use super::telemetry::TelemetrySnapshot;
use super::types::{
    ChatCompletionRequest, CompletionRequest, ErrorDetail, ErrorEnvelope,
    ImageGenerationApiRequest, JobAcceptedResponse, MeshGenerationApiRequest, ModelListResponse,
    ModelObject, SelectModelRequest, VideoGenerationApiRequest,
};
use super::worker::ServerStatusSnapshot;

/// Maximum encoded bytes accepted for a single base64 image attachment (24 MiB).
const MAX_ENCODED_IMAGE_BYTES: usize = 24 * 1024 * 1024;

pub async fn list_models(State(hub): State<ServerHub>) -> Json<ModelListResponse> {
    let created = unix_now();
    let data = hub
        .descriptors()
        .into_iter()
        .map(|d| ModelObject {
            id: d.id,
            object: "model",
            created,
            owned_by: "ion-engine",
            kind: Some(d.kind),
            family: Some(d.family),
            capabilities: d.capabilities,
            defaults: Some(d.defaults),
            loras: d.loras,
            active: d.active,
        })
        .collect();
    Json(ModelListResponse {
        object: "list",
        data,
    })
}

pub async fn status(State(hub): State<ServerHub>) -> Json<ServerStatusSnapshot> {
    Json(hub.status_snapshot())
}

pub async fn telemetry(State(hub): State<ServerHub>) -> Json<TelemetrySnapshot> {
    Json(hub.telemetry_snapshot())
}

pub async fn select_model(
    State(hub): State<ServerHub>,
    payload: Result<Json<SelectModelRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(err) => return json_rejection_error(err),
    };
    match hub.select_model(&req.model).await {
        Ok(snapshot) => Json(snapshot).into_response(),
        Err(err) => hub_error_response(err),
    }
}

pub async fn unload_model(State(hub): State<ServerHub>) -> Response {
    match hub.unload_active().await {
        Ok(snapshot) => Json(snapshot).into_response(),
        Err(err) => hub_error_response(err),
    }
}

pub async fn metrics(State(hub): State<ServerHub>) -> Response {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        hub.render_metrics(),
    )
        .into_response()
}

pub async fn chat_completions(
    State(hub): State<ServerHub>,
    Json(mut req): Json<ChatCompletionRequest>,
) -> Response {
    let (worker, model_id, residency_guard) =
        match hub.acquire_text_worker(req.model.as_deref()).await {
            Ok(triple) => triple,
            Err(err) => return hub_error_response(err),
        };
    req.model = Some(model_id);
    handlers::chat_completions(worker, req, residency_guard).await
}

pub async fn completions(
    State(hub): State<ServerHub>,
    Json(mut req): Json<CompletionRequest>,
) -> Response {
    let (worker, model_id, residency_guard) =
        match hub.acquire_text_worker(req.model.as_deref()).await {
            Ok(triple) => triple,
            Err(err) => return hub_error_response(err),
        };
    req.model = Some(model_id);
    handlers::completions(worker, req, residency_guard).await
}

pub async fn image_generations(
    State(hub): State<ServerHub>,
    payload: Result<Json<ImageGenerationApiRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(err) => return json_rejection_error(err),
    };
    handle_image_request(hub, req, false).await
}

pub async fn image_edits(
    State(hub): State<ServerHub>,
    payload: Result<Json<ImageGenerationApiRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(err) => return json_rejection_error(err),
    };
    handle_image_request(hub, req, true).await
}

async fn handle_image_request(
    hub: ServerHub,
    req: ImageGenerationApiRequest,
    require_input_image: bool,
) -> Response {
    let manifest = match hub.resolve_model_id(req.model.as_deref()) {
        Ok(m) => m,
        Err(err) => return hub_error_response(err),
    };
    if manifest.kind != ModelKind::Image {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{}` is {:?}, not an image model", manifest.id, manifest.kind),
        );
    }
    if require_input_image && req.input_images.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "/v1/images/edits requires at least one base64 entry in `input_images`",
        );
    }
    if !req.input_images.is_empty() && !manifest.has_capability(ion_model::ModelCapability::ImageEdit) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{}` does not support image_edit", manifest.id),
        );
    }
    // Validate cheap scalar bounds & attachment count before decoding any images.
    if req.input_images.len() > MAX_IMAGE_INPUTS {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("at most {MAX_IMAGE_INPUTS} input reference images are supported"),
        );
    }
    let d = &manifest.defaults;
    let mut image_req = ImageRequest {
        prompt: req.prompt,
        negative_prompt: req.negative_prompt,
        input_images: Vec::new(),
        width: req.width.or(d.width).unwrap_or(1024),
        height: req.height.or(d.height).unwrap_or(1024),
        steps: req.steps.or(d.steps).unwrap_or(4),
        guidance_scale: req.guidance_scale.or(d.guidance_scale).unwrap_or(1.0),
        seed: req.seed.unwrap_or_else(unix_now),
        lora: req.lora.or_else(|| d.lora.clone()),
        lora_strength: req.lora_strength.unwrap_or(1.0),
    };
    if let Err(e) = image_req.validate(&manifest) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
    }
    let mut running_pixels = 0u64;
    let raw_payloads_and_dims =
        match parse_b64_headers_checked(&req.input_images, &mut running_pixels) {
            Ok(items) => items,
            Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
        };
    let dims: Vec<(u32, u32)> = raw_payloads_and_dims.iter().map(|(_, d)| *d).collect();
    if let Err(e) = ion_engine::media::factory::validate_family_image_headers(
        &manifest,
        &dims,
        image_req.guidance_scale,
    ) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
    }
    let input_images: Vec<ImageBuffer> = match raw_payloads_and_dims
        .iter()
        .map(|(raw, _)| decode_image_bytes(raw).map_err(|e| e.to_string()))
        .collect()
    {
        Ok(imgs) => imgs,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    image_req.input_images = input_images;
    if let Err(e) = image_req.validate(&manifest) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
    }

    let (job_id, done_rx) = match hub.submit_image_job(manifest, image_req) {
        Ok(pair) => pair,
        Err(err) => return hub_error_response(err),
    };

    if req.async_job.unwrap_or(false) {
        return job_accepted(job_id);
    }

    match done_rx.await {
        Ok(Ok(resp)) => Json(resp).into_response(),
        Ok(Err(err)) => hub_error_response(err),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "image job task dropped",
        ),
    }
}

pub async fn video_generations(
    State(hub): State<ServerHub>,
    payload: Result<Json<VideoGenerationApiRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(err) => return json_rejection_error(err),
    };
    let manifest = match hub.resolve_model_id(req.model.as_deref()) {
        Ok(m) => m,
        Err(err) => return hub_error_response(err),
    };
    if manifest.kind != ModelKind::Video {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{}` is {:?}, not a video model", manifest.id, manifest.kind),
        );
    }
    if req.reference_images_b64.len() > MAX_VIDEO_REFERENCES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("at most {MAX_VIDEO_REFERENCES} video reference images are supported"),
        );
    }

    let d = &manifest.defaults;
    let mut video_req = VideoRequest {
        prompt: req.prompt,
        negative_prompt: req.negative_prompt,
        first_frame: None,
        last_frame: None,
        reference_images: Vec::new(),
        width: req.width.or(d.width).unwrap_or(768),
        height: req.height.or(d.height).unwrap_or(448),
        frames: req.frames.or(d.frames).unwrap_or(49),
        fps: req.fps.or(d.fps).unwrap_or(24),
        steps: req.steps.or(d.steps).unwrap_or(4),
        guidance_scale: req.guidance_scale.or(d.guidance_scale).unwrap_or(1.0),
        seed: req.seed.unwrap_or_else(unix_now),
        generate_audio: req.audio.or(d.audio).unwrap_or(true),
        lora: req.lora.or_else(|| d.lora.clone()),
        lora_strength: req.lora_strength.unwrap_or(1.0),
    };
    // Validate cheap scalar bounds & LoRA allowlist before inspecting or decoding frames.
    if let Err(e) = video_req.validate(&manifest) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
    }
    let has_frame_cond = req.first_frame_b64.is_some()
        || req.last_frame_b64.is_some()
        || !req.reference_images_b64.is_empty();
    if has_frame_cond && !manifest.has_capability(ion_model::ModelCapability::ImageToVideo) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{}` does not support image_to_video", manifest.id),
        );
    }
    if req.last_frame_b64.is_some()
        && !manifest.has_capability(ion_model::ModelCapability::FirstLastFrame)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{}` does not support first_last_frame", manifest.id),
        );
    }

    // Inspect EVERY attachment header and enforce cumulative pixel limits BEFORE decoding RGBA.
    let mut running_pixels = 0u64;
    let first_raw = match req
        .first_frame_b64
        .as_deref()
        .map(|s| decode_b64_and_check_header(s, &mut running_pixels))
        .transpose()
    {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let last_raw = match req
        .last_frame_b64
        .as_deref()
        .map(|s| decode_b64_and_check_header(s, &mut running_pixels))
        .transpose()
    {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let ref_raws = match parse_b64_headers_checked(&req.reference_images_b64, &mut running_pixels) {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };

    let first_frame = match first_raw
        .as_ref()
        .map(|(raw, _)| decode_image_bytes(raw).map_err(|e| e.to_string()))
        .transpose()
    {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let last_frame = match last_raw
        .as_ref()
        .map(|(raw, _)| decode_image_bytes(raw).map_err(|e| e.to_string()))
        .transpose()
    {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let reference_images: Vec<ImageBuffer> = match ref_raws
        .iter()
        .map(|(raw, _)| decode_image_bytes(raw).map_err(|e| e.to_string()))
        .collect()
    {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    video_req.first_frame = first_frame;
    video_req.last_frame = last_frame;
    video_req.reference_images = reference_images;
    if let Err(e) = video_req.validate(&manifest) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string());
    }

    let (job_id, done_rx) = match hub.submit_video_job(manifest, video_req) {
        Ok(pair) => pair,
        Err(err) => return hub_error_response(err),
    };
    if req.async_job.unwrap_or(true) {
        return job_accepted(job_id);
    }

    match done_rx.await {
        Ok(Ok(resp)) => Json(resp).into_response(),
        Ok(Err(err)) => hub_error_response(err),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "video job task dropped",
        ),
    }
}

pub async fn mesh_generations(
    State(hub): State<ServerHub>,
    payload: Result<Json<MeshGenerationApiRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(j) => j,
        Err(err) => return json_rejection_error(err),
    };
    let manifest = match hub.resolve_model_id(req.model.as_deref()) {
        Ok(m) => m,
        Err(err) => return hub_error_response(err),
    };
    let wait = !req.async_job.unwrap_or(true);
    let mesh_req = match mesh_request(&manifest, req) {
        Ok(mesh_req) => mesh_req,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let (job_id, done_rx) = match hub.submit_mesh_job(manifest, mesh_req) {
        Ok(pair) => pair,
        Err(err) => return hub_error_response(err),
    };
    if !wait {
        return job_accepted(job_id);
    }
    match done_rx.await {
        Ok(Ok(job)) => Json(job).into_response(),
        Ok(Err(err)) => hub_error_response(err),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "mesh job task dropped",
        ),
    }
}

/// Builds the engine request. Image sizes are checked from the file headers before any
/// image is decoded.
fn mesh_request(
    manifest: &ModelManifest,
    req: MeshGenerationApiRequest,
) -> Result<MeshRequest, String> {
    if manifest.kind != ModelKind::Mesh {
        return Err(format!(
            "model `{}` is {:?}, not a mesh model",
            manifest.id, manifest.kind
        ));
    }
    if req.input_images.len() > MAX_MESH_VIEWS {
        return Err(format!(
            "at most {MAX_MESH_VIEWS} input views are supported"
        ));
    }
    let mut running_pixels = 0u64;
    let encoded = parse_b64_headers_checked(&req.input_images, &mut running_pixels)?;
    let input_images = encoded
        .iter()
        .map(|(raw, _)| decode_image_bytes(raw).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let mesh_req = MeshRequest {
        prompt: req.prompt,
        input_images,
        seed: req.seed.unwrap_or_else(unix_now),
        texture_size: req.texture_size.unwrap_or(DEFAULT_MESH_TEXTURE_SIZE),
        target_faces: req.target_faces.unwrap_or(DEFAULT_MESH_FACES),
        sampler: req.sampler,
    };
    mesh_req.validate(manifest).map_err(|e| e.to_string())?;
    Ok(mesh_req)
}

fn job_accepted(job_id: String) -> Response {
    let accepted = JobAcceptedResponse {
        status_url: format!("/v1/jobs/{job_id}"),
        events_url: format!("/v1/jobs/{job_id}/events"),
        job_id,
        status: "queued",
    };
    (StatusCode::ACCEPTED, Json(accepted)).into_response()
}

pub async fn get_job(State(hub): State<ServerHub>, Path(job_id): Path<String>) -> Response {
    match hub.get_job(&job_id) {
        Some(status) => Json(status).into_response(),
        None => api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("unknown job `{job_id}`"),
        ),
    }
}

pub async fn cancel_job(State(hub): State<ServerHub>, Path(job_id): Path<String>) -> Response {
    match hub.cancel_job(&job_id) {
        Ok(status) => Json(status).into_response(),
        Err(err) => hub_error_response(err),
    }
}

pub async fn job_events(State(hub): State<ServerHub>, Path(job_id): Path<String>) -> Response {
    let Some((initial, mut rx)) = hub.subscribe_job(&job_id) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("unknown job `{job_id}`"),
        );
    };
    let (tx, stream_rx) = mpsc::channel::<Result<Event, Infallible>>(32);
    let hub_bg = hub.clone();
    let jid = job_id.clone();
    tokio::spawn(async move {
        if let Ok(json) = serde_json::to_string(&initial)
            && tx.send(Ok(Event::default().data(json))).await.is_err()
        {
            return;
        }
        if is_terminal_status(&initial.status) {
            return;
        }
        loop {
            tokio::select! {
                _ = tx.closed() => break,
                recv = rx.recv() => {
                    match recv {
                        Ok(update) => {
                            let terminal = is_terminal_status(&update.status);
                            if let Ok(json) = serde_json::to_string(&update)
                                && tx.send(Ok(Event::default().data(json))).await.is_err()
                            {
                                break;
                            }
                            if terminal {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {
                            // Slow subscriber lagged: emit authoritative latest snapshot
                            // if still retained; if evicted from retention, keep draining
                            // rx so any buffered terminal event still reaches the client.
                            if let Some(latest) = hub_bg.get_job(&jid) {
                                let terminal = is_terminal_status(&latest.status);
                                if let Ok(json) = serde_json::to_string(&latest)
                                    && tx.send(Ok(Event::default().data(json))).await.is_err()
                                {
                                    break;
                                }
                                if terminal {
                                    break;
                                }
                            }
                        }
                        Err(broadcast::error::RecvError::Closed) => {
                            if let Some(latest) = hub_bg.get_job(&jid)
                                && let Ok(json) = serde_json::to_string(&latest)
                            {
                                let _ = tx.send(Ok(Event::default().data(json))).await;
                            }
                            break;
                        }
                    }
                }
            }
        }
    });
    Sse::new(ReceiverStream::new(stream_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub async fn get_artifact(
    State(hub): State<ServerHub>,
    Path(artifact_id): Path<String>,
) -> Response {
    let Some(art) = hub.get_artifact(&artifact_id) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("unknown artifact `{artifact_id}`"),
        );
    };
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static(art.content_type),
        )],
        (*art.bytes).clone(),
    )
        .into_response()
}

type EncodedImageHeader = (Vec<u8>, (u32, u32));

/// Validates encoded size, image header dimensions, and cumulative pixel bounds
/// BEFORE decoding any image into uncompressed RGBA pixels.
fn parse_b64_headers_checked(
    items: &[String],
    running_pixels: &mut u64,
) -> Result<Vec<EncodedImageHeader>, String> {
    let mut out = Vec::with_capacity(items.len());
    for s in items {
        out.push(decode_b64_and_check_header(s, running_pixels)?);
    }
    Ok(out)
}

fn decode_b64_and_check_header(
    s: &str,
    running_pixels: &mut u64,
) -> Result<(Vec<u8>, (u32, u32)), String> {
    let payload = s.split_once(',').map_or(s, |(_, rhs)| rhs).trim();
    if payload.len() > (MAX_ENCODED_IMAGE_BYTES * 4) / 3 + 4 {
        return Err(format!(
            "encoded image exceeds {} MiB limit",
            MAX_ENCODED_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let raw = BASE64
        .decode(payload)
        .map_err(|e| format!("invalid base64 image: {e}"))?;
    if raw.len() > MAX_ENCODED_IMAGE_BYTES {
        return Err(format!(
            "decoded image file exceeds {} MiB limit",
            MAX_ENCODED_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let (w, h) = inspect_image_dimensions(&raw).map_err(|e| e.to_string())?;
    if w == 0 || h == 0 || w > MAX_INPUT_IMAGE_DIM || h > MAX_INPUT_IMAGE_DIM {
        return Err(format!(
            "input image {w}x{h} exceeds maximum 1..={MAX_INPUT_IMAGE_DIM}"
        ));
    }
    *running_pixels = running_pixels.saturating_add((w as u64).saturating_mul(h as u64));
    if *running_pixels > MAX_AGGREGATE_INPUT_PIXELS {
        return Err(format!(
            "aggregate input image area exceeds {MAX_AGGREGATE_INPUT_PIXELS} pixels"
        ));
    }
    Ok((raw, (w, h)))
}

fn json_rejection_error(err: JsonRejection) -> Response {
    api_error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        err.body_text(),
    )
}

fn hub_error_response(err: HubError) -> Response {
    match err {
        HubError::ModelNotFound(msg) => api_error_with_code(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            Some("model_not_found"),
            msg,
        ),
        HubError::JobNotFound(msg) => api_error_with_code(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            Some("job_not_found"),
            msg,
        ),
        HubError::InvalidRequest(msg) => {
            api_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        HubError::Overloaded(msg) => api_error_with_code(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("server_overloaded"),
            msg,
        ),
        HubError::Cancelled(msg) => api_error_with_code(
            StatusCode::CONFLICT,
            "invalid_request_error",
            Some("request_cancelled"),
            msg,
        ),
        HubError::Internal(msg) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg),
    }
}

fn api_error(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Response {
    api_error_with_code(status, kind, None, message)
}

fn api_error_with_code(
    status: StatusCode,
    kind: &'static str,
    code: Option<&'static str>,
    message: impl Into<String>,
) -> Response {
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
