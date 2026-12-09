use std::net::SocketAddr;

use crate::RuntimeArgs;
use crate::server;

/// Exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and
/// `/metrics` on `listen`.
pub fn serve(
    spec: &str,
    ordinal: usize,
    runtime: RuntimeArgs,
    listen: SocketAddr,
) -> anyhow::Result<()> {
    server::run_server(spec, ordinal, runtime, listen)
}
