//! Prometheus text-format metrics for `GET /metrics`.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// Decode throughput after the first token, or 0 when there is nothing to time.
pub fn decode_tok_s(generated_tokens: u64, decode_secs: f64) -> f64 {
    if decode_secs > 0.0 && generated_tokens > 1 {
        (generated_tokens - 1) as f64 / decode_secs
    } else {
        0.0
    }
}

pub struct ServerMetrics {
    requests_total: AtomicU64,
    active_requests: AtomicU64,
    active_batch_size: AtomicU64,
    prefill_tokens_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    prefix_cache_hits_total: AtomicU64,
    prefix_cache_tokens_saved_total: AtomicU64,
    free_kv_blocks: AtomicU64,
    last_ttft_bits: AtomicU64,
    last_decode_tps_bits: AtomicU64,
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            active_batch_size: AtomicU64::new(0),
            prefill_tokens_total: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            generated_tokens_total: AtomicU64::new(0),
            prefix_cache_hits_total: AtomicU64::new(0),
            prefix_cache_tokens_saved_total: AtomicU64::new(0),
            free_kv_blocks: AtomicU64::new(0),
            last_ttft_bits: AtomicU64::new(0.0f64.to_bits()),
            last_decode_tps_bits: AtomicU64::new(0.0f64.to_bits()),
        }
    }

    pub fn request_started(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.active_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub fn request_finished(
        &self,
        prompt_tokens: u64,
        generated_tokens: u64,
        ttft_secs: f64,
        decode_secs: f64,
    ) {
        self.active_requests.fetch_sub(1, Ordering::Relaxed);
        self.prompt_tokens_total
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        self.generated_tokens_total
            .fetch_add(generated_tokens, Ordering::Relaxed);
        self.last_ttft_bits
            .store(ttft_secs.to_bits(), Ordering::Relaxed);
        self.last_decode_tps_bits.store(
            decode_tok_s(generated_tokens, decode_secs).to_bits(),
            Ordering::Relaxed,
        );
    }

    pub fn request_aborted(&self) {
        self.active_requests.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn record_prefill(&self, tokens: u64) {
        self.prefill_tokens_total
            .fetch_add(tokens, Ordering::Relaxed);
    }

    pub fn update_cache_metrics(
        &self,
        prefix_hits: u64,
        prefix_tokens_saved: u64,
        free_kv_blocks: u64,
        active_batch_size: u64,
    ) {
        self.prefix_cache_hits_total
            .store(prefix_hits, Ordering::Relaxed);
        self.prefix_cache_tokens_saved_total
            .store(prefix_tokens_saved, Ordering::Relaxed);
        self.free_kv_blocks.store(free_kv_blocks, Ordering::Relaxed);
        self.active_batch_size
            .store(active_batch_size, Ordering::Relaxed);
    }

    pub fn fill_status(&self, snap: &mut super::worker::ServerStatusSnapshot) {
        snap.requests_total = self.requests_total.load(Ordering::Relaxed);
        snap.active_requests = self.active_requests.load(Ordering::Relaxed);
        snap.active_batch_size = self.active_batch_size.load(Ordering::Relaxed);
        snap.prefill_tokens_total = self.prefill_tokens_total.load(Ordering::Relaxed);
        snap.prompt_tokens_total = self.prompt_tokens_total.load(Ordering::Relaxed);
        snap.generated_tokens_total = self.generated_tokens_total.load(Ordering::Relaxed);
        snap.prefix_cache_hits_total = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        snap.prefix_cache_tokens_saved_total =
            self.prefix_cache_tokens_saved_total.load(Ordering::Relaxed);
        snap.free_kv_blocks = self.free_kv_blocks.load(Ordering::Relaxed);
        snap.last_ttft_ms = f64::from_bits(self.last_ttft_bits.load(Ordering::Relaxed)) * 1e3;
        snap.last_decode_tok_s = f64::from_bits(self.last_decode_tps_bits.load(Ordering::Relaxed));
    }

    pub fn render_prometheus(&self) -> String {
        let mut out = String::new();
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let active = self.active_requests.load(Ordering::Relaxed);
        let batch = self.active_batch_size.load(Ordering::Relaxed);
        let prefill = self.prefill_tokens_total.load(Ordering::Relaxed);
        let prompt = self.prompt_tokens_total.load(Ordering::Relaxed);
        let generated = self.generated_tokens_total.load(Ordering::Relaxed);
        let prefix_hits = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        let prefix_saved = self.prefix_cache_tokens_saved_total.load(Ordering::Relaxed);
        let free_kv = self.free_kv_blocks.load(Ordering::Relaxed);
        let ttft = f64::from_bits(self.last_ttft_bits.load(Ordering::Relaxed));
        let tps = f64::from_bits(self.last_decode_tps_bits.load(Ordering::Relaxed));

        let _ = writeln!(
            out,
            "# HELP ion_requests_total Total inference requests received."
        );
        let _ = writeln!(out, "# TYPE ion_requests_total counter");
        let _ = writeln!(out, "ion_requests_total {reqs}");

        let _ = writeln!(
            out,
            "# HELP ion_active_requests Requests currently executing or queued."
        );
        let _ = writeln!(out, "# TYPE ion_active_requests gauge");
        let _ = writeln!(out, "ion_active_requests {active}");

        let _ = writeln!(
            out,
            "# HELP ion_active_batch_size Sequences currently admitted into the GPU batch."
        );
        let _ = writeln!(out, "# TYPE ion_active_batch_size gauge");
        let _ = writeln!(out, "ion_active_batch_size {batch}");

        let _ = writeln!(
            out,
            "# HELP ion_prefill_tokens_total Uncached prompt tokens processed, including in-flight requests."
        );
        let _ = writeln!(out, "# TYPE ion_prefill_tokens_total counter");
        let _ = writeln!(out, "ion_prefill_tokens_total {prefill}");

        let _ = writeln!(
            out,
            "# HELP ion_prompt_tokens_total Total prompt tokens processed."
        );
        let _ = writeln!(out, "# TYPE ion_prompt_tokens_total counter");
        let _ = writeln!(out, "ion_prompt_tokens_total {prompt}");

        let _ = writeln!(
            out,
            "# HELP ion_generated_tokens_total Total tokens generated."
        );
        let _ = writeln!(out, "# TYPE ion_generated_tokens_total counter");
        let _ = writeln!(out, "ion_generated_tokens_total {generated}");

        let _ = writeln!(
            out,
            "# HELP ion_prefix_cache_hits_total Total hybrid prefix cache hits."
        );
        let _ = writeln!(out, "# TYPE ion_prefix_cache_hits_total counter");
        let _ = writeln!(out, "ion_prefix_cache_hits_total {prefix_hits}");

        let _ = writeln!(
            out,
            "# HELP ion_prefix_cache_tokens_saved_total Prompt tokens skipped via hybrid prefix cache."
        );
        let _ = writeln!(out, "# TYPE ion_prefix_cache_tokens_saved_total counter");
        let _ = writeln!(out, "ion_prefix_cache_tokens_saved_total {prefix_saved}");

        let _ = writeln!(
            out,
            "# HELP ion_free_kv_blocks Free 64-token KV cache pages available."
        );
        let _ = writeln!(out, "# TYPE ion_free_kv_blocks gauge");
        let _ = writeln!(out, "ion_free_kv_blocks {free_kv}");

        let _ = writeln!(
            out,
            "# HELP ion_last_ttft_seconds Last request time to first token in seconds."
        );
        let _ = writeln!(out, "# TYPE ion_last_ttft_seconds gauge");
        let _ = writeln!(out, "ion_last_ttft_seconds {ttft:.6}");

        let _ = writeln!(
            out,
            "# HELP ion_last_decode_tokens_per_second Last request decode throughput."
        );
        let _ = writeln!(out, "# TYPE ion_last_decode_tokens_per_second gauge");
        let _ = writeln!(out, "ion_last_decode_tokens_per_second {tps:.2}");
        out
    }
}
