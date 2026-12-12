mod attachments;
mod chat_response;
mod handlers;
mod hub;
mod media_handlers;
mod reasoning;
pub use reasoning::{ReasoningEffort, ReasoningFormat};
mod metrics;
mod sse;
mod telemetry;
mod tool_calls;
mod tool_prompt;
mod types;
mod worker;

use std::net::SocketAddr;

use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::{Extension, Router};

use crate::RuntimeArgs;
use hub::ServerHub;
pub use worker::ServerStatusSnapshot;

const MAX_MEDIA_BODY_BYTES: usize = 64 * 1024 * 1024;

pub fn run_server(
    specs: &[String],
    initial_model: Option<&str>,
    ordinal: usize,
    runtime_args: RuntimeArgs,
    listen: SocketAddr,
    lazy: bool,
    reasoning_format: ReasoningFormat,
) -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let hub = ServerHub::start(specs, initial_model, ordinal, runtime_args, lazy).await?;
        let models = hub.descriptors();
        println!("models discovered  {}", models.len());
        for m in &models {
            let marker = if m.active { "*" } else { " " };
            println!("  [{marker}] {:36} ({:?})", m.id, m.kind);
        }

        let app = Router::new()
            .route("/v1/models", get(media_handlers::list_models))
            .route("/v1/models/select", post(media_handlers::select_model))
            .route("/v1/models/unload", post(media_handlers::unload_model))
            .route("/v1/status", get(media_handlers::status))
            .route("/v1/telemetry", get(media_handlers::telemetry))
            .route(
                "/v1/chat/completions",
                post(media_handlers::chat_completions).layer(Extension(reasoning_format)),
            )
            .route("/v1/completions", post(media_handlers::completions))
            .route(
                "/v1/images/generations",
                post(media_handlers::image_generations),
            )
            .route("/v1/images/edits", post(media_handlers::image_edits))
            .route(
                "/v1/videos/generations",
                post(media_handlers::video_generations),
            )
            .route(
                "/v1/meshes/generations",
                post(media_handlers::mesh_generations),
            )
            .route("/v1/jobs/{id}", get(media_handlers::get_job))
            .route("/v1/jobs/{id}/events", get(media_handlers::job_events))
            .route("/v1/jobs/{id}/cancel", post(media_handlers::cancel_job))
            .route("/v1/artifacts/{id}", get(media_handlers::get_artifact))
            .route("/metrics", get(media_handlers::metrics))
            .layer(DefaultBodyLimit::max(MAX_MEDIA_BODY_BYTES))
            .with_state(hub);

        let listener = tokio::net::TcpListener::bind(listen).await?;
        let bound = listener.local_addr()?;
        println!("listen             http://{bound}");
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}
