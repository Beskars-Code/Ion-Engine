use std::net::SocketAddr;

use crate::RuntimeArgs;
use crate::server;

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
