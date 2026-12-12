use std::convert::Infallible;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::rejection::JsonRejection;
use axum::extract::{Path, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use ion_engine::media::mesh::{DEFAULT_MESH_FACES, DEFAULT_MESH_TEXTURE_SIZE, MAX_MESH_VIEWS};
use ion_engine::media::{MAX_IMAGE_INPUTS, MAX_VIDEO_REFERENCES};
use ion_engine::{ImageRequest, MeshRequest, VideoRequest};
use ion_model::ModelKind;
use tokio::sync::{broadcast, mpsc};

use super::attachments::{
    decode_attachments, decode_image_inputs, decode_mesh_inputs, decode_video_inputs,
};
use super::handlers;
use super::hub::{HubError, ServerHub, is_terminal_status};
use super::reasoning::ReasoningFormat;
use super::sse::sse_response;
use super::telemetry::TelemetrySnapshot;
use super::types::{
    ChatCompletionRequest, CompletionRequest, ErrorDetail, ErrorEnvelope,
    ImageGenerationApiRequest, JobAcceptedResponse, MeshGenerationApiRequest, ModelListResponse,
    ModelObject, SelectModelRequest, VideoGenerationApiRequest,
};
use super::worker::ServerStatusSnapshot;

static NEXT_MEDIA_SEED: LazyLock<AtomicU64> = LazyLock::new(|| {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos() as u64);
    AtomicU64::new(timestamp ^ u64::from(std::process::id()))
});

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
    match hub.select_model(&req.model, &req.runtime).await {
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
    Extension(default_format): Extension<ReasoningFormat>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let Json(mut req) = match payload {
        Ok(j) => j,
        Err(err) => return text_json_rejection_error(err),
    };
    let (worker, model_id, residency_guard) =
        match hub.acquire_text_worker(req.model.as_deref()).await {
            Ok(triple) => triple,
            Err(err) => return hub_error_response(err),
        };
    req.model = Some(model_id);
    handlers::chat_completions(worker, req, residency_guard, default_format).await
}

pub async fn completions(
    State(hub): State<ServerHub>,
    payload: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let Json(mut req) = match payload {
        Ok(j) => j,
        Err(err) => return text_json_rejection_error(err),
    };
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
    let manifest = match hub.resolve_model_id(req.model.as_deref(), ModelKind::Image) {
        Ok(m) => m,
        Err(err) => return hub_error_response(err),
    };
    if manifest.kind != ModelKind::Image {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "model `{}` is {:?}, not an image model",
                manifest.id, manifest.kind
            ),
        );
    }
    if require_input_image && req.input_images.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "/v1/images/edits requires at least one base64 entry in `input_images`",
        );
    }
    if !req.input_images.is_empty()
        && !manifest.has_capability(ion_model::ModelCapability::ImageEdit)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("model `{}` does not support image_edit", manifest.id),
        );
    }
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
        seed: req.seed.unwrap_or_else(next_media_seed),
        lora: req.lora.or_else(|| d.lora.clone()),
        lora_strength: req.lora_strength.unwrap_or(1.0),
    };
    if let Err(e) = image_req.validate(&manifest) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            e.to_string(),
        );
    }
    let attachment_manifest = manifest.clone();
    let guidance_scale = image_req.guidance_scale;
    image_req.input_images = match decode_attachments(move || {
        decode_image_inputs(&attachment_manifest, guidance_scale, &req.input_images)
    })
    .await
    {
        Ok(images) => images,
        Err(err) => return hub_error_response(err),
    };
    if let Err(e) = image_req.validate(&manifest) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            e.to_string(),
        );
    }

    let (job_id, done_rx) = match hub.submit_image_job(manifest, image_req) {
        Ok(pair) => pair,
        Err(err) => return hub_error_response(err),
    };

    if req.async_job.unwrap_or(false) {
        return job_accepted(job_id);
    }

    match done_rx.await {
        Ok(Ok(resp)) => tokio::task::spawn_blocking(move || Json(resp).into_response())
            .await
            .unwrap_or_else(|err| hub_error_response(HubError::Internal(err.to_string()))),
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
    let manifest = match hub.resolve_model_id(req.model.as_deref(), ModelKind::Video) {
        Ok(m) => m,
        Err(err) => return hub_error_response(err),
    };
    if manifest.kind != ModelKind::Video {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "model `{}` is {:?}, not a video model",
                manifest.id, manifest.kind
            ),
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
        seed: req.seed.unwrap_or_else(next_media_seed),
        generate_audio: req.audio.or(d.audio).unwrap_or(true),
        lora: req.lora.or_else(|| d.lora.clone()),
        lora_strength: req.lora_strength.unwrap_or(1.0),
    };
    if let Err(e) = video_req.validate(&manifest) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            e.to_string(),
        );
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

    let video_req = match decode_attachments(move || {
        decode_video_inputs(
            &mut video_req,
            req.first_frame_b64.as_deref(),
            req.last_frame_b64.as_deref(),
            &req.reference_images_b64,
        )?;
        Ok::<_, String>(video_req)
    })
    .await
    {
        Ok(request) => request,
        Err(err) => return hub_error_response(err),
    };
    if let Err(e) = video_req.validate(&manifest) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            e.to_string(),
        );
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
    let manifest = match hub.resolve_model_id(req.model.as_deref(), ModelKind::Mesh) {
        Ok(m) => m,
        Err(err) => return hub_error_response(err),
    };
    if manifest.kind != ModelKind::Mesh {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "model `{}` is {:?}, not a mesh model",
                manifest.id, manifest.kind
            ),
        );
    }
    if req.input_images.len() > MAX_MESH_VIEWS {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("at most {MAX_MESH_VIEWS} input views are supported"),
        );
    }
    let wait = !req.async_job.unwrap_or(true);
    let input_images = req.input_images;
    let input_images = match decode_attachments(move || decode_mesh_inputs(&input_images)).await
    {
        Ok(images) => images,
        Err(err) => return hub_error_response(err),
    };
    let mesh_req = MeshRequest {
        prompt: req.prompt,
        input_images,
        seed: req.seed.unwrap_or_else(next_media_seed),
        texture_size: req.texture_size.unwrap_or(DEFAULT_MESH_TEXTURE_SIZE),
        target_faces: req.target_faces.unwrap_or(DEFAULT_MESH_FACES),
        sampler: req.sampler,
    };
    if let Err(e) = mesh_req.validate(&manifest) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            e.to_string(),
        );
    }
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
    sse_response(stream_rx)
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
        art.bytes,
    )
        .into_response()
}

fn json_rejection_error(err: JsonRejection) -> Response {
    api_error(err.status(), "invalid_request_error", err.body_text())
}

fn text_json_rejection_error(err: JsonRejection) -> Response {
    if matches!(err, JsonRejection::JsonDataError(_)) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            err.body_text(),
        );
    }
    json_rejection_error(err)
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
        HubError::Internal(msg) => {
            api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg)
        }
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

fn next_media_seed() -> u64 {
    let mut seed = NEXT_MEDIA_SEED.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    seed = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    seed = (seed ^ (seed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    seed ^ (seed >> 31)
}
