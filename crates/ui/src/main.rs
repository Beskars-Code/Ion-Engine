//! Standalone Zed GPUI desktop app for Ion-Engine (`ion-ui`).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod charts;
mod client;
mod draft;
mod launcher;
mod markdown;
mod media;
mod mesh_view;
mod monitor;
mod telemetry;
mod text_input;
mod theme;
mod ui;
mod viz;
mod workflow;

use std::sync::{Arc, Mutex};

use clap::Parser;
use gpui::{
    App, AppContext, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size,
};

use crate::app::IonStudioApp;
use crate::client::StudioClient;
use crate::launcher::ManagedServer;

/// The smallest window in which the sidebar, the composer and its model menu all fit.
const MIN_WIDTH: f32 = 900.0;
const MIN_HEIGHT: f32 = 620.0;

#[derive(Parser)]
#[command(name = "ion-ui", version, about = "Zed GPUI desktop studio for Ion-Engine")]
struct UiCli {
    /// Base URL of a running or auto-started `ion serve` instance.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,
    /// Optional models root directory used when auto-starting a local lazy `ion serve`.
    #[arg(long)]
    models_dir: Option<String>,
    /// Optional initial model id to preload when auto-starting (omitted = lazy 0-VRAM start).
    #[arg(long)]
    active: Option<String>,
    /// Connect only to an existing server at `--url`; never spawn a local server.
    #[arg(long)]
    no_autostart: bool,
}

fn main() -> anyhow::Result<()> {
    let args = UiCli::parse();
    let client = StudioClient::new(&args.url)?;
    let (managed, startup_error) = ManagedServer::ensure(
        &args.url,
        args.models_dir.as_deref(),
        args.active.as_deref(),
        args.no_autostart,
    );
    let autostarted = managed.is_some();
    let managed_slot = Arc::new(Mutex::new(managed));
    let managed_on_quit = Arc::clone(&managed_slot);

    Application::new().run(move |cx: &mut App| {
        text_input::register_keybindings(cx);
        app::register_keybindings(cx);

        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        cx.on_app_quit(move |_| {
            if let Ok(mut guard) = managed_on_quit.lock()
                && let Some(mut srv) = guard.take()
            {
                srv.shutdown();
            }
            async {}
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(1400.0), px(880.0)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(MIN_WIDTH), px(MIN_HEIGHT))),
            titlebar: Some(TitlebarOptions {
                title: Some("Ion Studio".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let studio_client = client.clone();
        let initial_err = startup_error.clone();
        cx.open_window(options, move |window, cx| {
            cx.new(|cx| IonStudioApp::new(studio_client, autostarted, initial_err, window, cx))
        })
        .expect("open Ion Studio GPUI window");
        cx.activate(true);
    });

    if let Ok(mut guard) = managed_slot.lock()
        && let Some(mut srv) = guard.take()
    {
        srv.shutdown();
    }
    Ok(())
}
