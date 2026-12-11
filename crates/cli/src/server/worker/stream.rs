use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use ion_engine::SequenceId;
use tokio::runtime::Handle;
use tokio::sync::{OwnedSemaphorePermit, mpsc};

use super::engine::WorkerState;
use super::{StreamDelta, StreamEvent};
use crate::server::metrics::ServerMetrics;
use crate::server::telemetry::RequestRecord;

const MAX_PENDING_CLIENT_EVENTS: usize = 512;

pub(super) struct LiveJob {
    pub(super) prompt_tokens: Vec<u32>,
    pub(super) cached_prompt_tokens: u32,
    max_new_tokens: u32,
    stop_strings: Vec<String>,
    tool_tokens: Vec<u32>,
    event_tx: mpsc::Sender<StreamEvent>,
    pending_out: VecDeque<StreamEvent>,
    pending_utf8: Vec<u8>,
    holdback: String,
    pub(super) generated: u32,
    pub(super) started_at: Instant,
    first_token_at: Option<Instant>,
    finish_reason: Option<&'static str>,
    disconnected: bool,
    permit: OwnedSemaphorePermit,
}

impl LiveJob {
    pub(super) fn new(
        started_at: Instant,
        prompt_tokens: Vec<u32>,
        max_new_tokens: u32,
        stop_strings: Vec<String>,
        tool_tokens: Vec<u32>,
        event_tx: mpsc::Sender<StreamEvent>,
        permit: OwnedSemaphorePermit,
    ) -> Self {
        Self {
            prompt_tokens,
            cached_prompt_tokens: 0,
            max_new_tokens,
            stop_strings,
            tool_tokens,
            event_tx,
            pending_out: VecDeque::new(),
            pending_utf8: Vec::new(),
            holdback: String::new(),
            generated: 0,
            started_at,
            first_token_at: None,
            finish_reason: None,
            disconnected: false,
            permit,
        }
    }

    pub(super) fn is_disconnected(&self) -> bool {
        self.disconnected || self.event_tx.is_closed()
    }

    pub(super) fn send_terminal(&mut self, ev: StreamEvent) {
        self.send_event(ev, true);
    }

    fn send_event(&mut self, ev: StreamEvent, terminal: bool) {
        self.flush_pending();
        if self.is_disconnected() {
            self.disconnected = true;
            return;
        }
        if !self.pending_out.is_empty() {
            if terminal || self.pending_out.len() < MAX_PENDING_CLIENT_EVENTS {
                self.pending_out.push_back(ev);
            } else {
                self.disconnected = true;
                self.pending_out.clear();
            }
            return;
        }
        match self.event_tx.try_send(ev) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(item)) => self.pending_out.push_back(item),
            Err(mpsc::error::TrySendError::Closed(_)) => self.disconnected = true,
        }
    }

    pub(super) fn flush_pending(&mut self) {
        while let Some(front) = self.pending_out.pop_front() {
            match self.event_tx.try_send(front) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(item)) => {
                    self.pending_out.push_front(item);
                    break;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    self.disconnected = true;
                    self.pending_out.clear();
                    break;
                }
            }
        }
    }

    fn finish_text(&mut self) -> String {
        if !self.pending_utf8.is_empty() {
            self.holdback
                .push_str(&String::from_utf8_lossy(&self.pending_utf8));
            self.pending_utf8.clear();
        }
        if let Some(pos) = find_earliest_stop(&self.holdback, &self.stop_strings) {
            self.finish_reason = Some("stop");
            self.holdback.truncate(pos);
        }
        std::mem::take(&mut self.holdback)
    }

    pub(super) fn finish(
        mut self,
        state: &WorkerState,
        metrics: &ServerMetrics,
        io_runtime: &Handle,
    ) {
        let final_text = self.finish_text();
        if !final_text.is_empty() {
            self.send_terminal(StreamEvent::Delta(StreamDelta::Text(final_text)));
        }
        let now = Instant::now();
        let first_at = self.first_token_at.unwrap_or(now);
        let ttft_secs = first_at
            .saturating_duration_since(self.started_at)
            .as_secs_f64();
        let decode_secs = now.saturating_duration_since(first_at).as_secs_f64();
        let prompt_len = self.prompt_tokens.len() as u32;
        let cached_prompt_tokens = self.cached_prompt_tokens;
        let generated = self.generated;
        state.recorder.record(
            &state.model_id,
            RequestRecord::text_ok(
                self.started_at,
                u64::from(prompt_len),
                u64::from(generated),
                ttft_secs,
                decode_secs,
            ),
        );
        self.send_terminal(StreamEvent::Finished {
            prompt_tokens: prompt_len,
            cached_prompt_tokens,
            completion_tokens: generated,
            finish_reason: self.finish_reason.unwrap_or("length"),
        });
        self.drain(io_runtime);
        metrics.request_finished(
            u64::from(prompt_len),
            u64::from(generated),
            ttft_secs,
            decode_secs,
        );
    }

    pub(super) fn drain(mut self, io_runtime: &Handle) {
        self.flush_pending();
        if !self.pending_out.is_empty() && !self.is_disconnected() {
            drain_events(io_runtime, self.event_tx, self.pending_out, self.permit);
        }
    }
}

pub(super) fn send_single_event(
    io_runtime: &Handle,
    tx: mpsc::Sender<StreamEvent>,
    event: StreamEvent,
    permit: OwnedSemaphorePermit,
) {
    if let Err(mpsc::error::TrySendError::Full(event)) = tx.try_send(event) {
        drain_events(io_runtime, tx, VecDeque::from([event]), permit);
    }
}

fn drain_events(
    io_runtime: &Handle,
    tx: mpsc::Sender<StreamEvent>,
    events: VecDeque<StreamEvent>,
    permit: OwnedSemaphorePermit,
) {
    io_runtime.spawn(async move {
        let _permit = permit;
        for event in events {
            if tx.send(event).await.is_err() {
                break;
            }
        }
    });
}

pub(super) fn dispatch_emitted_tokens(
    state: &WorkerState,
    live_jobs: &mut HashMap<SequenceId, LiveJob>,
    emitted_all: &[(SequenceId, Vec<u32>)],
) -> Vec<SequenceId> {
    let mut to_close = Vec::new();
    for (id, emitted) in emitted_all {
        let Some(job) = live_jobs.get_mut(id) else {
            continue;
        };
        if job.is_disconnected() {
            to_close.push(*id);
            continue;
        }
        if job.first_token_at.is_none() {
            job.first_token_at = Some(Instant::now());
        }
        let previous_count = job.generated;
        let remaining = (job.max_new_tokens - job.generated) as usize;
        let allowed = &emitted[..emitted.len().min(remaining)];
        let eos = allowed
            .iter()
            .position(|tok| state.eos_tokens.contains(tok));
        let tokens = &allowed[..eos.unwrap_or(allowed.len())];
        let limit = eos.map_or_else(
            || (tokens.len() == remaining).then_some("length"),
            |_| Some("stop"),
        );
        if job.stop_strings.is_empty() {
            job.generated += tokens.len() as u32;
            job.finish_reason = limit;
            let flush = limit.is_some();
            if !tokens.is_empty() || flush {
                job.send_event(
                    StreamEvent::Delta(StreamDelta::Tokens {
                        ids: tokens.to_vec(),
                        flush,
                    }),
                    flush,
                );
            }
        } else {
            let text = decode_until_stop(state, job, tokens, limit);
            if !text.is_empty() {
                job.send_event(
                    StreamEvent::Delta(StreamDelta::Text(text)),
                    job.finish_reason.is_some(),
                );
            }
        }
        state
            .recorder
            .tokens_decoded(u64::from(job.generated - previous_count));
        if job.is_disconnected() || job.finish_reason.is_some() {
            to_close.push(*id);
        }
    }
    to_close
}

fn decode_until_stop(
    state: &WorkerState,
    job: &mut LiveJob,
    tokens: &[u32],
    limit: Option<&'static str>,
) -> String {
    let mut text = String::new();
    for &token in tokens {
        job.generated += 1;
        let piece = state.tokenizer.decode_stream_step(
            &mut job.pending_utf8,
            token,
            !state.preserve_special_tokens.contains(&token) && !job.tool_tokens.contains(&token),
        );
        match push_with_stop_holdback(&mut job.holdback, &piece, &job.stop_strings) {
            HoldbackAction::Emit(out) => text.push_str(&out),
            HoldbackAction::Stopped(before_stop) => {
                text.push_str(&before_stop);
                job.holdback.clear();
                job.pending_utf8.clear();
                job.finish_reason = Some("stop");
                return text;
            }
        }
    }
    job.finish_reason = limit;
    if limit.is_some() {
        text.push_str(&job.finish_text());
    }
    text
}

enum HoldbackAction {
    Emit(String),
    Stopped(String),
}

fn push_with_stop_holdback(
    holdback: &mut String,
    piece: &str,
    stop_strings: &[String],
) -> HoldbackAction {
    holdback.push_str(piece);
    if stop_strings.is_empty() {
        return HoldbackAction::Emit(std::mem::take(holdback));
    }
    if let Some(pos) = find_earliest_stop(holdback, stop_strings) {
        return HoldbackAction::Stopped(holdback[..pos].to_owned());
    }
    let keep_from = safe_flush_boundary(holdback, stop_strings);
    if keep_from == 0 {
        return HoldbackAction::Emit(String::new());
    }
    let emit = holdback[..keep_from].to_owned();
    holdback.drain(..keep_from);
    HoldbackAction::Emit(emit)
}

fn find_earliest_stop(text: &str, stop_strings: &[String]) -> Option<usize> {
    stop_strings
        .iter()
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}

fn safe_flush_boundary(text: &str, stop_strings: &[String]) -> usize {
    let max_stop = stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_stop <= 1 {
        return text.len();
    }
    let scan_start = text.len().saturating_sub(max_stop - 1);
    for (idx, _) in text.char_indices() {
        if idx < scan_start {
            continue;
        }
        let suffix = &text[idx..];
        if stop_strings
            .iter()
            .any(|stop| stop.len() > suffix.len() && stop.starts_with(suffix))
        {
            return idx;
        }
    }
    text.len()
}
