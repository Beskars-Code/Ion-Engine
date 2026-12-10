use std::net::SocketAddr;

use crate::RuntimeArgs;
use crate::server;

/// Exposes `/v1/models`, `/v1/models/select`, `/v1/status`, `/v1/chat/completions`,
/// `/v1/completions`, `/v1/images/generations`, `/v1/images/edits`,
/// `/v1/videos/generations`, `/v1/jobs/{id}`, `/v1/artifacts/{id}`, and `/metrics`.
pub fn serve(
    specs: &[String],
    initial_model: Option<&str>,
    ordinal: usize,
    runtime: RuntimeArgs,
    listen: SocketAddr,
    lazy: bool,
) -> anyhow::Result<()> {
    server::run_server(specs, initial_model, ordinal, runtime, listen, lazy)
}
