//! Lightweight HTTP/1.1 + SSE client shared by `ion chat` and autonomous `ion bench`.

pub mod bench_suite;

use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

use crate::server::ServerStatusSnapshot;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatTurnMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug)]
pub struct ChatRequestOptions {
    pub model: String,
    pub messages: Vec<ChatTurnMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub reasoning_effort: Option<crate::ReasoningEffort>,
    pub top_p: f32,
    pub top_k: u32,
}

#[derive(Clone, Debug, Default)]
pub struct ChatTurnStats {
    pub ttft_ms: f64,
    pub decode_secs: f64,
    pub total_secs: f64,
    pub first_token_at: Option<Instant>,
    pub finished_at: Option<Instant>,
    pub prompt_tokens: u32,
    /// Explicitly reported `usage.prompt_tokens_details.cached_tokens`, or `None` when omitted (R5).
    pub cached_prompt_tokens: Option<u32>,
    pub completion_tokens: u32,
    pub finish_reason: String,
}

impl ChatTurnStats {
    /// Post-first-token decode throughput (`(completion_tokens - 1) / decode_secs`).
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_secs > 0.0 && self.completion_tokens > 1 {
            f64::from(self.completion_tokens - 1) / self.decode_secs
        } else {
            0.0
        }
    }

    /// End-to-end request throughput including prefill (`completion_tokens / total_secs`).
    pub fn e2e_tok_s(&self) -> f64 {
        if self.total_secs > 0.0 && self.completion_tokens > 0 {
            f64::from(self.completion_tokens) / self.total_secs
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug)]
pub enum ChatStreamEvent {
    Delta(String),
    Done(ChatTurnStats),
    Error(String),
}

#[derive(Clone, Debug)]
pub struct IonClient {
    base_url: String,
    host_header: String,
    connect_addr: String,
}

impl IonClient {
    pub fn new(url: &str) -> anyhow::Result<Self> {
        let trimmed = url.trim().trim_end_matches('/');
        let rest = trimmed
            .strip_prefix("http://")
            .ok_or_else(|| anyhow!("only http:// URLs are supported (got `{url}`)"))?;
        let authority = rest.split('/').next().unwrap_or(rest);
        if authority.is_empty() {
            bail!("missing host in URL `{url}`");
        }
        let connect_addr = if authority.contains(':') {
            authority.to_owned()
        } else {
            format!("{authority}:80")
        };
        Ok(Self {
            base_url: format!("http://{authority}"),
            host_header: authority.to_owned(),
            connect_addr,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn connect(&self) -> anyhow::Result<TcpStream> {
        let fut = TcpStream::connect(&self.connect_addr);
        tokio::time::timeout(Duration::from_secs(5), fut)
            .await
            .map_err(|_| anyhow!("timed out connecting to ion serve at {}", self.base_url))?
            .with_context(|| {
                format!(
                    "cannot reach ion serve at {}. Start a server first: ion serve <model>",
                    self.base_url
                )
            })
    }

    pub async fn status(&self) -> anyhow::Result<ServerStatusSnapshot> {
        let body = self.get_json_body("/v1/status").await?;
        serde_json::from_str(&body).context("failed to parse /v1/status response")
    }

    async fn get_json_body(&self, path: &str) -> anyhow::Result<String> {
        let mut stream = self.connect().await?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
            self.host_header
        );
        stream.write_all(req.as_bytes()).await?;
        stream.flush().await?;

        let mut reader = BufReader::new(stream);
        let (status, chunked, content_len) = read_http_headers(&mut reader).await?;
        let body = read_http_body(&mut reader, chunked, content_len).await?;
        if !(200..300).contains(&status) {
            bail!("HTTP {status} from {path}: {}", body.trim());
        }
        Ok(body)
    }

    /// Streams `POST /v1/chat/completions` (`stream: true`), invoking `on_delta` for
    /// incremental UTF-8 text chunks and returning verified per-turn timing and usage.
    ///
    /// Buffers raw bytes through complete SSE events before UTF-8 decoding (R3),
    /// requires explicit `finish_reason`, final `usage`, and `[DONE]` (R1), and
    /// returns every transport/protocol error via `Err` so callers have one single
    /// terminal completion path (R2).
    pub async fn stream_chat<F>(
        &self,
        opts: &ChatRequestOptions,
        mut on_delta: F,
    ) -> anyhow::Result<(String, ChatTurnStats)>
    where
        F: FnMut(&str),
    {
        // Measure end-to-end timing from before TCP connect so single-turn,
        // multi-turn, and concurrent burst share one identical timing window (R4).
        let started = Instant::now();
        let mut stream = self.connect().await?;
        let mut payload = serde_json::json!({
            "model": opts.model,
            "messages": opts.messages,
            "max_tokens": opts.max_tokens,
            "temperature": opts.temperature,
            "top_p": opts.top_p,
            "top_k": opts.top_k,
            "stream": true,
        });
        if let Some(effort) = opts.reasoning_effort {
            payload["reasoning_effort"] = serde_json::json!(effort);
            // The generation prompt has already opened <think>. Store streamed
            // reasoning separately so the next turn renders its history once.
            if effort != crate::ReasoningEffort::Off {
                for (index, message) in opts.messages.iter().enumerate() {
                    if message.role == "assistant" {
                        let (reasoning, content) = message
                            .content
                            .split_once("</think>")
                            .unwrap_or((&message.content, ""));
                        payload["messages"][index]["reasoning_content"] = reasoning.into();
                        payload["messages"][index]["content"] = content.into();
                    }
                }
            }
        }
        let payload = payload.to_string();

        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: {}\r\n\
             Content-Type: application/json\r\n\
             Accept: text/event-stream\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {}",
            self.host_header,
            payload.len(),
            payload
        );
        stream.write_all(req.as_bytes()).await?;
        stream.flush().await?;

        let mut reader = BufReader::new(stream);
        let (status, chunked, content_len) = read_http_headers(&mut reader).await?;
        if !(200..300).contains(&status) {
            let err_body = read_http_body(&mut reader, chunked, content_len)
                .await
                .unwrap_or_default();
            let msg = extract_api_error(&err_body).unwrap_or_else(|| {
                if err_body.trim().is_empty() {
                    format!("HTTP {status}")
                } else {
                    format!("HTTP {status}: {}", err_body.trim())
                }
            });
            bail!("{msg}");
        }

        let mut state = SseParseState::default();
        let mut sse_bytes: Vec<u8> = Vec::new();

        // Drain complete HTTP transport framing even after `[DONE]` so truncated
        // chunked terminators, non-CRLF chunk lines, or short `Content-Length` bodies
        // are always rejected per RFC 9112 §7.1 (R1).
        if chunked {
            while let Some(chunk) = read_next_http_chunk(&mut reader).await? {
                sse_bytes.extend_from_slice(&chunk);
                state.drain_lines(&mut sse_bytes, false, &mut on_delta)?;
            }
        } else {
            let mut raw = [0u8; 4096];
            let mut total_read = 0usize;
            loop {
                if let Some(limit) = content_len
                    && total_read >= limit
                {
                    break;
                }
                let max_read = content_len.map_or(raw.len(), |l| (l - total_read).min(raw.len()));
                let n = reader.read(&mut raw[..max_read]).await?;
                if n == 0 {
                    if let Some(limit) = content_len
                        && total_read < limit
                    {
                        bail!("SSE response truncated ({total_read}/{limit} bytes)");
                    }
                    break;
                }
                total_read += n;
                sse_bytes.extend_from_slice(&raw[..n]);
                state.drain_lines(&mut sse_bytes, false, &mut on_delta)?;
            }
        }

        // Flush any final bare-CR EOL at EOF per WHATWG SSE, while rejecting any
        // non-empty event frame that lacked a terminating blank line (R3).
        state.drain_lines(&mut sse_bytes, true, &mut on_delta)?;
        if !sse_bytes.is_empty() || !state.pending_event.is_empty() {
            bail!("SSE stream ended with an unterminated event frame");
        }
        if !state.saw_done {
            bail!("SSE stream ended prematurely before [DONE]");
        }
        let Some(finish_reason) = state.finish_reason else {
            bail!("SSE stream ended before finish_reason");
        };
        let Some((prompt_tokens, cached_prompt_tokens, completion_tokens)) = state.usage else {
            bail!("SSE stream ended without final usage counts");
        };

        let finished = Instant::now();
        let total_secs = finished.duration_since(started).as_secs_f64();
        let ttft_secs = state
            .first_token_at
            .map(|t| t.duration_since(started).as_secs_f64())
            .unwrap_or(total_secs);
        let decode_secs = state
            .first_token_at
            .map(|t| finished.duration_since(t).as_secs_f64())
            .unwrap_or(0.0);
        let stats = ChatTurnStats {
            ttft_ms: ttft_secs * 1e3,
            decode_secs,
            total_secs,
            first_token_at: state.first_token_at,
            finished_at: Some(finished),
            prompt_tokens,
            cached_prompt_tokens,
            completion_tokens,
            finish_reason,
        };
        Ok((state.full_text, stats))
    }
}

#[derive(Default)]
struct SseParseState {
    full_text: String,
    first_token_at: Option<Instant>,
    usage: Option<(u32, Option<u32>, u32)>,
    finish_reason: Option<String>,
    saw_done: bool,
    pending_event: Vec<u8>,
}

impl SseParseState {
    /// Parses complete WHATWG SSE lines (`\r\n`, `\n`, or bare `\r`) from `buf` and
    /// dispatches an event frame only on an empty separator line (R3).
    fn drain_lines<F>(
        &mut self,
        buf: &mut Vec<u8>,
        eof: bool,
        on_delta: &mut F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(&str),
    {
        while let Some(pos) = buf.iter().position(|&b| b == b'\n' || b == b'\r') {
            let eol_len = if buf[pos] == b'\r' {
                if pos + 1 == buf.len() {
                    if !eof {
                        // Hold a trailing `\r` across reads in case `\n` follows next.
                        break;
                    }
                    1
                } else if buf[pos + 1] == b'\n' {
                    2
                } else {
                    1
                }
            } else {
                1
            };
            if pos == 0 {
                buf.drain(..eol_len);
                if !self.pending_event.is_empty() {
                    let frame = std::mem::take(&mut self.pending_event);
                    self.process_frame(&frame, on_delta)?;
                }
            } else {
                if !self.pending_event.is_empty() {
                    self.pending_event.push(b'\n');
                }
                self.pending_event.extend_from_slice(&buf[..pos]);
                buf.drain(..pos + eol_len);
            }
        }
        Ok(())
    }

    fn process_frame<F>(&mut self, frame_bytes: &[u8], on_delta: &mut F) -> anyhow::Result<()>
    where
        F: FnMut(&str),
    {
        if self.saw_done {
            return Ok(());
        }
        let frame =
            std::str::from_utf8(frame_bytes).context("invalid UTF-8 inside SSE event frame")?;
        let mut data_lines = Vec::new();
        for raw_line in frame.lines() {
            let line = raw_line.trim_end_matches('\r');
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
            }
        }
        if data_lines.is_empty() {
            return Ok(());
        }
        let data = data_lines.join("\n");
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if trimmed == "[DONE]" {
            self.saw_done = true;
            return Ok(());
        }
        let val: Value =
            serde_json::from_str(trimmed).context("malformed JSON payload in SSE event")?;
        if let Some(err_msg) = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
        {
            bail!("{err_msg}");
        }
        if let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        {
            if let Some(piece) = choice
                .get("delta")
                .and_then(|d| d.get("content"))
                .and_then(Value::as_str)
                && !piece.is_empty()
            {
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(Instant::now());
                }
                self.full_text.push_str(piece);
                on_delta(piece);
            }
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(reason.to_owned());
            }
        }
        // Only accept `usage` on or after the finish event so provisional pre-finish
        // counts cannot satisfy final-usage validation (R1). Preserve absent cache
        // telemetry as `None` instead of fabricating `0` (R5).
        if self.finish_reason.is_some()
            && let Some(usage) = val.get("usage")
            && !usage.is_null()
        {
            let pt = usage
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("SSE usage missing prompt_tokens"))?
                as u32;
            let ct = usage
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("SSE usage missing completion_tokens"))?
                as u32;
            let cached = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .map(|v| v as u32);
            self.usage = Some((pt, cached, ct));
        }
        Ok(())
    }
}

/// Reads one RFC 9112 §7.1 HTTP/1.1 chunk, requiring strict CRLF framing on
/// chunk-size lines, chunk payloads, and trailing headers. Returns `Ok(None)`
/// only after the `0\r\n` terminator and closing empty `\r\n` line (R1).
async fn read_next_http_chunk(
    reader: &mut BufReader<TcpStream>,
) -> anyhow::Result<Option<Vec<u8>>> {
    let mut size_line = String::new();
    if reader.read_line(&mut size_line).await? == 0 {
        bail!("chunked HTTP stream closed before terminator");
    }
    let Some(no_crlf) = size_line.strip_suffix("\r\n") else {
        bail!("malformed HTTP chunk-size line (missing CRLF)");
    };
    let size_hex = no_crlf.split(';').next().unwrap_or("").trim();
    if size_hex.is_empty() {
        bail!("empty HTTP chunk-size line");
    }
    let chunk_len = usize::from_str_radix(size_hex, 16)
        .with_context(|| format!("invalid HTTP chunk size `{size_hex}`"))?;
    if chunk_len == 0 {
        loop {
            let mut trailer = String::new();
            if reader.read_line(&mut trailer).await? == 0 {
                bail!("chunked HTTP stream closed before trailer terminator");
            }
            if !trailer.ends_with("\r\n") {
                bail!("malformed HTTP chunk trailer line (missing CRLF)");
            }
            if trailer == "\r\n" {
                return Ok(None);
            }
        }
    }
    let mut chunk = vec![0u8; chunk_len];
    reader
        .read_exact(&mut chunk)
        .await
        .context("truncated HTTP chunk payload")?;
    let mut crlf = [0u8; 2];
    reader
        .read_exact(&mut crlf)
        .await
        .context("truncated CRLF after HTTP chunk")?;
    if crlf != *b"\r\n" {
        bail!("malformed HTTP chunk delimiter (expected CRLF)");
    }
    Ok(Some(chunk))
}

async fn read_http_headers(
    reader: &mut BufReader<TcpStream>,
) -> anyhow::Result<(u16, bool, Option<usize>)> {
    let mut status_line = String::new();
    if reader.read_line(&mut status_line).await? == 0 {
        bail!("connection closed before HTTP status line");
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("malformed HTTP status line: `{}`", status_line.trim()))?;
    let mut chunked = false;
    let mut content_len = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).await? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_ascii_lowercase();
            if key == "transfer-encoding" && val.contains("chunked") {
                chunked = true;
            } else if key == "content-length" {
                content_len = val.parse().ok();
            }
        }
    }
    Ok((status, chunked, content_len))
}

async fn read_http_body(
    reader: &mut BufReader<TcpStream>,
    chunked: bool,
    content_len: Option<usize>,
) -> anyhow::Result<String> {
    let mut bytes = Vec::new();
    if chunked {
        while let Some(chunk) = read_next_http_chunk(reader).await? {
            bytes.extend_from_slice(&chunk);
        }
    } else if let Some(len) = content_len {
        bytes.resize(len, 0);
        reader.read_exact(&mut bytes).await?;
    } else {
        reader.read_to_end(&mut bytes).await?;
    }
    String::from_utf8(bytes).context("HTTP response body was not valid UTF-8")
}

fn extract_api_error(body: &str) -> Option<String> {
    let val: Value = serde_json::from_str(body).ok()?;
    val.get("error")?
        .get("message")?
        .as_str()
        .map(str::to_owned)
}
