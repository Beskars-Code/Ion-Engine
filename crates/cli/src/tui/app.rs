//! Interactive `ion chat` state, turn history, live telemetry snapshots, and slash commands.

use std::time::Instant;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::client::bench_suite::{format_bench_report, run_server_bench_suite};
use crate::client::{
    ChatRequestOptions, ChatStreamEvent, ChatTurnMessage, ChatTurnStats, IonClient,
};
use crate::server::ServerStatusSnapshot;

#[derive(Clone, Debug)]
pub struct DisplayTurn {
    pub role: TurnRole,
    pub content: String,
    pub stats_footer: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnRole {
    User,
    Assistant,
    SystemNote,
}

pub enum BackgroundEvent {
    Chat {
        turn_id: u64,
        event: ChatStreamEvent,
    },
    Status(Result<Box<ServerStatusSnapshot>, String>),
    BenchDone {
        run_id: u64,
        result: Result<String, String>,
    },
}

pub struct ChatConfig {
    pub system: Option<String>,
    pub max_tokens: u32,
    pub reasoning_effort: Option<crate::ReasoningEffort>,
    pub temperature: f32,
}

pub struct ChatApp {
    pub client: IonClient,
    pub status: ServerStatusSnapshot,
    pub connected: bool,
    pub last_error: Option<String>,
    pub system_prompt: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub reasoning_effort: Option<crate::ReasoningEffort>,

    pub turns: Vec<DisplayTurn>,
    pub api_history: Vec<ChatTurnMessage>,
    pub input: String,
    pub cursor: usize,
    pub input_history: Vec<String>,
    pub history_idx: Option<usize>,
    pub scroll_from_bottom: u16,

    pub streaming: bool,
    pub bench_running: bool,
    pub active_turn_id: u64,
    pub stream_started: Option<Instant>,
    pub stream_first_token: Option<Instant>,
    pub stream_chunks: u32,
    pub pre_turn_saved_tokens: u64,
    pub last_turn_ttft_ms: Option<f64>,
    pub last_turn_tok_s: Option<f64>,
    pub active_task: Option<JoinHandle<()>>,
    pub should_quit: bool,
}

impl ChatApp {
    pub fn new(client: IonClient, initial_status: ServerStatusSnapshot, cfg: ChatConfig) -> Self {
        Self {
            client,
            status: initial_status,
            connected: true,
            last_error: None,
            system_prompt: cfg.system,
            max_tokens: cfg.max_tokens.max(1),
            temperature: cfg.temperature.max(0.0),
            reasoning_effort: cfg.reasoning_effort,
            turns: Vec::new(),
            api_history: Vec::new(),
            input: String::new(),
            cursor: 0,
            input_history: Vec::new(),
            history_idx: None,
            scroll_from_bottom: 0,
            streaming: false,
            bench_running: false,
            active_turn_id: 0,
            stream_started: None,
            stream_first_token: None,
            stream_chunks: 0,
            pre_turn_saved_tokens: 0,
            last_turn_ttft_ms: None,
            last_turn_tok_s: None,
            active_task: None,
            should_quit: false,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.streaming || self.bench_running
    }

    /// Live rolling decode throughput while streaming, falling back to last completed turn or server status.
    pub fn live_decode_tok_s(&self) -> f64 {
        if self.streaming
            && let Some(first) = self.stream_first_token
            && self.stream_chunks > 1
        {
            let secs = first.elapsed().as_secs_f64();
            if secs > 0.05 {
                return f64::from(self.stream_chunks - 1) / secs;
            }
        }
        self.last_turn_tok_s
            .unwrap_or(self.status.last_decode_tok_s)
    }

    /// Live TTFT while waiting/streaming, falling back to last completed turn or server status.
    pub fn live_ttft_ms(&self) -> f64 {
        if self.streaming
            && let Some(start) = self.stream_started
        {
            return match self.stream_first_token {
                Some(first) => first.duration_since(start).as_secs_f64() * 1e3,
                None => start.elapsed().as_secs_f64() * 1e3,
            };
        }
        self.last_turn_ttft_ms.unwrap_or(self.status.last_ttft_ms)
    }

    pub fn insert_char(&mut self, c: char) {
        self.input.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.history_idx = None;
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = prev_char_boundary(&self.input, self.cursor);
        self.input.drain(prev..self.cursor);
        self.cursor = prev;
    }

    pub fn delete_char(&mut self) {
        if self.cursor >= self.input.len() {
            return;
        }
        let next = next_char_boundary(&self.input, self.cursor);
        self.input.drain(self.cursor..next);
    }

    pub fn move_left(&mut self) {
        self.cursor = prev_char_boundary(&self.input, self.cursor);
    }

    pub fn move_right(&mut self) {
        self.cursor = next_char_boundary(&self.input, self.cursor);
    }

    pub fn move_home(&mut self) {
        self.cursor = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor = self.input.len();
    }

    pub fn history_prev(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        let next = match self.history_idx {
            None => self.input_history.len() - 1,
            Some(i) => i.saturating_sub(1),
        };
        self.history_idx = Some(next);
        self.input = self.input_history[next].clone();
        self.cursor = self.input.len();
    }

    pub fn history_next(&mut self) {
        let Some(i) = self.history_idx else {
            return;
        };
        if i + 1 >= self.input_history.len() {
            self.history_idx = None;
            self.input.clear();
            self.cursor = 0;
        } else {
            let next = i + 1;
            self.history_idx = Some(next);
            self.input = self.input_history[next].clone();
            self.cursor = self.input.len();
        }
    }

    pub fn scroll_up(&mut self, lines: u16) {
        self.scroll_from_bottom = self.scroll_from_bottom.saturating_add(lines);
    }

    pub fn scroll_down(&mut self, lines: u16) {
        self.scroll_from_bottom = self.scroll_from_bottom.saturating_sub(lines);
    }

    pub fn cancel_active(&mut self) {
        if let Some(handle) = self.active_task.take() {
            handle.abort();
        }
        // Advance turn generation so any already-queued Delta/Done/Error/BenchDone
        // from the aborted task is ignored cleanly (R2).
        self.active_turn_id = self.active_turn_id.wrapping_add(1);
        if self.streaming {
            self.streaming = false;
            if let Some(last) = self.turns.last_mut()
                && last.role == TurnRole::Assistant
            {
                last.stats_footer = Some("cancelled".to_owned());
                if !last.content.is_empty() {
                    self.api_history.push(ChatTurnMessage {
                        role: "assistant".to_owned(),
                        content: last.content.clone(),
                    });
                }
            }
        }
        if self.bench_running {
            self.bench_running = false;
            self.turns.push(DisplayTurn {
                role: TurnRole::SystemNote,
                content: "Benchmark cancelled.".to_owned(),
                stats_footer: None,
            });
        }
    }

    pub fn submit(&mut self, bg_tx: &mpsc::UnboundedSender<BackgroundEvent>) {
        if self.is_busy() {
            return;
        }
        let raw = self.input.trim().to_owned();
        if raw.is_empty() {
            return;
        }
        self.input.clear();
        self.cursor = 0;
        self.history_idx = None;
        self.scroll_from_bottom = 0;
        self.last_error = None;
        self.input_history.push(raw.clone());

        if let Some(cmd) = raw.strip_prefix('/') {
            self.handle_slash_command(cmd.trim(), bg_tx);
            return;
        }

        self.turns.push(DisplayTurn {
            role: TurnRole::User,
            content: raw.clone(),
            stats_footer: None,
        });
        self.api_history.push(ChatTurnMessage {
            role: "user".to_owned(),
            content: raw,
        });
        self.turns.push(DisplayTurn {
            role: TurnRole::Assistant,
            content: String::new(),
            stats_footer: None,
        });

        let mut messages = Vec::with_capacity(self.api_history.len() + 1);
        if let Some(sys) = &self.system_prompt
            && !sys.is_empty()
        {
            messages.push(ChatTurnMessage {
                role: "system".to_owned(),
                content: sys.clone(),
            });
        }
        messages.extend(self.api_history.iter().cloned());

        let opts = ChatRequestOptions {
            model: self.status.model_id.clone(),
            messages,
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            reasoning_effort: self.reasoning_effort,
            top_p: 0.95,
            top_k: if self.temperature <= 0.0 { 1 } else { 40 },
        };

        self.streaming = true;
        self.active_turn_id = self.active_turn_id.wrapping_add(1);
        let turn_id = self.active_turn_id;
        self.stream_started = Some(Instant::now());
        self.stream_first_token = None;
        self.stream_chunks = 0;
        self.pre_turn_saved_tokens = self.status.prefix_cache_tokens_saved_total;

        let client = self.client.clone();
        let out_tx = bg_tx.clone();
        // Route streaming deltas and EVERY terminal result (including early connect/write/header
        // errors) through one FIFO task tagged with `turn_id` so cancelled turns ignore late
        // events and interactive chat can never wedge busy (R2).
        let handle = tokio::spawn(async move {
            let delta_tx = out_tx.clone();
            match client
                .stream_chat(&opts, |piece| {
                    let _ = delta_tx.send(BackgroundEvent::Chat {
                        turn_id,
                        event: ChatStreamEvent::Delta(piece.to_owned()),
                    });
                })
                .await
            {
                Ok((_, stats)) => {
                    let _ = out_tx.send(BackgroundEvent::Chat {
                        turn_id,
                        event: ChatStreamEvent::Done(stats),
                    });
                }
                Err(err) => {
                    let _ = out_tx.send(BackgroundEvent::Chat {
                        turn_id,
                        event: ChatStreamEvent::Error(err.to_string()),
                    });
                }
            }
            if let Ok(snap) = client.status().await {
                let _ = out_tx.send(BackgroundEvent::Status(Ok(Box::new(snap))));
            }
        });
        self.active_task = Some(handle);
    }

    fn handle_slash_command(&mut self, cmd: &str, bg_tx: &mpsc::UnboundedSender<BackgroundEvent>) {
        let mut parts = cmd.splitn(2, char::is_whitespace);
        let name = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();

        match name {
            "quit" | "exit" => {
                self.should_quit = true;
            }
            "reset" | "clear" => {
                self.turns.clear();
                self.api_history.clear();
                self.turns.push(DisplayTurn {
                    role: TurnRole::SystemNote,
                    content: "Conversation cleared.".to_owned(),
                    stats_footer: None,
                });
            }
            "system" => {
                if arg.is_empty() {
                    self.system_prompt = None;
                    self.push_note("System prompt cleared.");
                } else {
                    self.system_prompt = Some(arg.to_owned());
                    self.push_note(&format!("System prompt set ({} chars).", arg.len()));
                }
            }
            "temp" => match arg.parse::<f32>() {
                Ok(v) if v >= 0.0 && v.is_finite() => {
                    self.temperature = v;
                    self.push_note(&format!("Temperature set to {v:.2}."));
                }
                _ => self.push_note("Usage: /temp <float >= 0>"),
            },
            "max-tokens" => match arg.parse::<u32>() {
                Ok(v) if v > 0 => {
                    self.max_tokens = v;
                    self.push_note(&format!("Max tokens set to {v}."));
                }
                _ => self.push_note("Usage: /max-tokens <positive integer>"),
            },
            "bench" => {
                self.bench_running = true;
                self.active_turn_id = self.active_turn_id.wrapping_add(1);
                let run_id = self.active_turn_id;
                self.push_note("Running autonomous benchmark suite against ion serve...");
                let client = self.client.clone();
                let out_tx = bg_tx.clone();
                let handle = tokio::spawn(async move {
                    let result = run_server_bench_suite(&client, 64, 4)
                        .await
                        .map(|rep| format_bench_report(&rep))
                        .map_err(|e| e.to_string());
                    let _ = out_tx.send(BackgroundEvent::BenchDone { run_id, result });
                    if let Ok(snap) = client.status().await {
                        let _ = out_tx.send(BackgroundEvent::Status(Ok(Box::new(snap))));
                    }
                });
                self.active_task = Some(handle);
            }
            "help" => {
                self.push_note(
                    "Commands: /bench, /reset, /system <text>, /temp <val>, /max-tokens <n>, /quit",
                );
            }
            _ => {
                self.push_note(&format!(
                    "Unknown command `/{name}`. Try /bench, /reset, /system, /temp, /max-tokens, /quit."
                ));
            }
        }
    }

    fn push_note(&mut self, text: &str) {
        self.turns.push(DisplayTurn {
            role: TurnRole::SystemNote,
            content: text.to_owned(),
            stats_footer: None,
        });
    }

    pub fn on_background_event(&mut self, ev: BackgroundEvent) {
        match ev {
            BackgroundEvent::Status(Ok(snap)) => {
                self.status = *snap;
                self.connected = true;
            }
            BackgroundEvent::Status(Err(msg)) => {
                self.connected = false;
                self.last_error = Some(msg);
            }
            BackgroundEvent::Chat { turn_id, event } => {
                if turn_id != self.active_turn_id || !self.streaming {
                    return;
                }
                match event {
                    ChatStreamEvent::Delta(piece) => {
                        if self.stream_first_token.is_none() {
                            self.stream_first_token = Some(Instant::now());
                        }
                        self.stream_chunks += 1;
                        if let Some(last) = self.turns.last_mut()
                            && last.role == TurnRole::Assistant
                        {
                            last.content.push_str(&piece);
                        }
                    }
                    ChatStreamEvent::Done(stats) => {
                        self.finish_stream(stats);
                    }
                    ChatStreamEvent::Error(msg) => {
                        self.streaming = false;
                        self.active_task = None;
                        self.last_error = Some(msg.clone());
                        if let Some(last) = self.turns.last_mut()
                            && last.role == TurnRole::Assistant
                        {
                            last.stats_footer = Some(format!("error: {msg}"));
                        }
                    }
                }
            }
            BackgroundEvent::BenchDone { run_id, result } => {
                if run_id != self.active_turn_id || !self.bench_running {
                    return;
                }
                self.bench_running = false;
                self.active_task = None;
                match result {
                    Ok(table) => self.push_note(&table),
                    Err(err) => {
                        self.last_error = Some(err.clone());
                        self.push_note(&format!("Benchmark failed: {err}"));
                    }
                }
            }
        }
    }

    fn finish_stream(&mut self, stats: ChatTurnStats) {
        self.streaming = false;
        self.active_task = None;
        let tps = stats.decode_tok_s();
        let rate_str = if tps > 0.0 {
            format!("{tps:.1} tok/s")
        } else {
            format!("{:.1} e2e tok/s", stats.e2e_tok_s())
        };
        self.last_turn_ttft_ms = Some(stats.ttft_ms);
        self.last_turn_tok_s = Some(if tps > 0.0 { tps } else { stats.e2e_tok_s() });
        let saved_suffix = match stats.cached_prompt_tokens {
            Some(n) if n > 0 => format!("  ·  +{n} prefix cached"),
            _ => String::new(),
        };
        let trunc_suffix = if stats.finish_reason == "length" {
            "  ·  max_tokens"
        } else {
            ""
        };
        let footer = format!(
            "{:.1} ms TTFT  ·  {rate_str}  ·  {} in / {} out{saved_suffix}{trunc_suffix}",
            stats.ttft_ms, stats.prompt_tokens, stats.completion_tokens
        );
        if let Some(last) = self.turns.last_mut()
            && last.role == TurnRole::Assistant
        {
            last.stats_footer = Some(footer);
            self.api_history.push(ChatTurnMessage {
                role: "assistant".to_owned(),
                content: last.content.clone(),
            });
        }
    }
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    if idx == 0 {
        return 0;
    }
    let mut i = idx.min(s.len()) - 1;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx + 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}
