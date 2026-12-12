mod app;
mod ui;

use std::io::{self, Write};
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;

use crate::client::{ChatRequestOptions, ChatTurnMessage, IonClient};
use crate::report::size;
use app::{BackgroundEvent, ChatApp, ChatConfig};

pub struct ChatCliArgs {
    pub url: String,
    pub prompt: Option<String>,
    pub system: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub reasoning_effort: Option<crate::ReasoningEffort>,
}

pub fn run_chat(args: ChatCliArgs) -> anyhow::Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let client = IonClient::new(&args.url)?;
        let initial_status = client.status().await?;

        if let Some(prompt) = args.prompt {
            return run_oneshot(
                &client,
                IonClient::resident_chat_model(&initial_status),
                &args.system,
                prompt,
                args.max_tokens,
                args.temperature,
                args.reasoning_effort,
            )
            .await;
        }

        run_interactive(
            client,
            initial_status,
            ChatConfig {
                system: args.system,
                max_tokens: args.max_tokens,
                temperature: args.temperature,
                reasoning_effort: args.reasoning_effort,
            },
        )
        .await
    })
}

async fn run_oneshot(
    client: &IonClient,
    model: &str,
    system: &Option<String>,
    prompt: String,
    max_tokens: u32,
    temperature: f32,
    reasoning_effort: Option<crate::ReasoningEffort>,
) -> anyhow::Result<()> {
    let mut messages = Vec::new();
    if let Some(sys) = system
        && !sys.is_empty()
    {
        messages.push(ChatTurnMessage {
            role: "system".to_owned(),
            content: sys.clone(),
        });
    }
    messages.push(ChatTurnMessage {
        role: "user".to_owned(),
        content: prompt,
    });
    let opts = ChatRequestOptions {
        model: model.to_owned(),
        messages,
        max_tokens,
        temperature,
        reasoning_effort,
        top_p: 0.95,
        top_k: if temperature <= 0.0 { 1 } else { 40 },
    };

    if model.is_empty() {
        eprintln!("Loading text model...");
    }
    let mut stdout = io::stdout();
    let (_, stats) = client
        .stream_chat(&opts, |piece| {
            let _ = write!(stdout, "{piece}");
            let _ = stdout.flush();
        })
        .await?;
    println!();

    let status = client.status().await?;
    let decode_str = if stats.decode_tok_s() > 0.0 {
        format!("{:.1} decode tok/s", stats.decode_tok_s())
    } else {
        format!("{:.1} e2e tok/s", stats.e2e_tok_s())
    };
    let cached_str = match stats.cached_prompt_tokens {
        Some(n) => format!("{n} cached"),
        None => "n/a cached".to_owned(),
    };
    eprintln!(
        "[ion telemetry] model={} | TTFT {:.1} ms | {decode_str} | {} in ({cached_str}) / {} out | KV {}/{} free | VRAM {}",
        status.model_id,
        stats.ttft_ms,
        stats.prompt_tokens,
        stats.completion_tokens,
        status.free_kv_blocks,
        status.total_kv_blocks,
        size(status.vram_used_bytes),
    );
    Ok(())
}

struct TerminalGuard {
    raw_mode: bool,
    alt_screen: bool,
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if self.alt_screen {
            let _ = execute!(io::stdout(), LeaveAlternateScreen);
        }
        if self.raw_mode {
            let _ = disable_raw_mode();
        }
    }
}

async fn run_interactive(
    client: IonClient,
    initial_status: crate::server::ServerStatusSnapshot,
    cfg: ChatConfig,
) -> anyhow::Result<()> {
    let mut guard = TerminalGuard {
        raw_mode: false,
        alt_screen: false,
    };
    enable_raw_mode()?;
    guard.raw_mode = true;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    guard.alt_screen = true;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut app = ChatApp::new(client.clone(), initial_status, cfg);
    let (bg_tx, mut bg_rx) = mpsc::unbounded_channel::<BackgroundEvent>();

    let poll_client = client;
    let poll_tx = bg_tx.clone();
    let poll_handle = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(500));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            let res = poll_client
                .status()
                .await
                .map(Box::new)
                .map_err(|e| e.to_string());
            if poll_tx.send(BackgroundEvent::Status(res)).is_err() {
                break;
            }
        }
    });

    let mut redraw = true;
    while !app.should_quit {
        while let Ok(ev) = bg_rx.try_recv() {
            app.on_background_event(ev);
            redraw = true;
        }

        if redraw {
            terminal.draw(|frame| ui::render(frame, &mut app))?;
            redraw = false;
        }

        if event::poll(Duration::from_millis(33))? {
            match event::read()? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    handle_key(&mut app, key.code, key.modifiers, &bg_tx);
                    redraw = true;
                }
                Event::Resize(..) => redraw = true,
                _ => {}
            }
        }
    }

    poll_handle.abort();
    app.cancel_active();
    Ok(())
}

fn handle_key(
    app: &mut ChatApp,
    code: KeyCode,
    modifiers: KeyModifiers,
    bg_tx: &mpsc::UnboundedSender<BackgroundEvent>,
) {
    if modifiers.contains(KeyModifiers::CONTROL) {
        match code {
            KeyCode::Char('c') | KeyCode::Char('d') => {
                app.should_quit = true;
                return;
            }
            KeyCode::Char('u') => {
                app.input.clear();
                app.cursor = 0;
                return;
            }
            _ => {}
        }
    }

    match code {
        KeyCode::Esc => app.cancel_active(),
        KeyCode::Enter => app.submit(bg_tx),
        KeyCode::Backspace => app.backspace(),
        KeyCode::Delete => app.delete_char(),
        KeyCode::Left => app.move_left(),
        KeyCode::Right => app.move_right(),
        KeyCode::Home => app.move_home(),
        KeyCode::End => app.move_end(),
        KeyCode::Up => app.history_prev(),
        KeyCode::Down => app.history_next(),
        KeyCode::PageUp => app.scroll_up(8),
        KeyCode::PageDown => app.scroll_down(8),
        KeyCode::Char(c) => app.insert_char(c),
        _ => {}
    }
}
