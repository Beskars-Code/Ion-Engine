//! OpenAI-compatible HTTP/SSE server for `ion serve`.

mod handlers;
mod reasoning;
pub use reasoning::ReasoningEffort;
mod metrics;
mod types;
mod worker;

use std::net::SocketAddr;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};

use crate::RuntimeArgs;
pub use worker::ServerStatusSnapshot;
use worker::WorkerHandle;

pub fn run_server(
    spec: &str,
    ordinal: usize,
    runtime_args: RuntimeArgs,
    listen: SocketAddr,
) -> anyhow::Result<()> {
    let worker = WorkerHandle::spawn(spec.to_owned(), ordinal, runtime_args)?;
    // Allow room for UTF-8 text, JSON escaping and message structure before token validation.
    let body_limit = DefaultBodyLimit::max(
        worker
            .max_context
            .saturating_mul(32)
            .clamp(2 * 1024 * 1024, 32 * 1024 * 1024),
    );

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let app = Router::new()
            .route("/v1/models", get(handlers::list_models))
            .route("/v1/status", get(handlers::status))
            .route(
                "/v1/chat/completions",
                post(handlers::chat_completions).route_layer(body_limit),
            )
            .route(
                "/v1/completions",
                post(handlers::completions).route_layer(body_limit),
            )
            .route("/metrics", get(handlers::metrics))
            .with_state(worker);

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
