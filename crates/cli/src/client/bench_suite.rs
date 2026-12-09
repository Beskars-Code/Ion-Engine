//! Autonomous chat-loop benchmark suite against a running `ion serve` instance.
//!
//! Runs a realistic variety of chat workloads (cold short, repeated long system
//! prompt for hybrid prefix cache hit/speedup, multi-turn conversation, and
//! concurrent chat burst) while collecting exact per-case and server telemetry.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use tokio::task::JoinSet;

use super::{ChatRequestOptions, ChatTurnMessage, ChatTurnStats, IonClient};
use crate::report::size;
use crate::server::ServerStatusSnapshot;

static BENCH_RUN_NONCE: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
pub struct BenchCaseResult {
    pub name: String,
    pub concurrency: u32,
    pub prompt_tokens: u32,
    pub gen_tokens: u32,
    pub ttft_ms: f64,
    pub p95_ttft_ms: f64,
    /// Post-first-token decode rate (`(gen - 1) / decode_secs`, aggregate across streams).
    pub decode_tok_s: f64,
    /// End-to-end request throughput including prefill (`gen / wall_secs`, aggregate).
    pub e2e_tok_s: f64,
    pub cached_prompt_tokens: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct ServerBenchReport {
    pub before: ServerStatusSnapshot,
    pub after: ServerStatusSnapshot,
    pub cases: Vec<BenchCaseResult>,
    /// Verified cold-miss to warm-hit TTFT speedup (`None` unless request-scoped telemetry
    /// confirms cold `cached_prompt_tokens == 0` and warm `cached_prompt_tokens > 0`).
    pub prefix_speedup: Option<f64>,
}

/// Runs the autonomous `ion chat` benchmark suite against `client`.
pub async fn run_server_bench_suite(
    client: &IonClient,
    gen_tokens: u32,
    concurrency: u32,
) -> anyhow::Result<ServerBenchReport> {
    let before = client.status().await?;
    let model = before.model_id.clone();
    let max_ctx = before.max_context.max(128);
    let gen_short = gen_tokens.min((max_ctx / 4) as u32).clamp(16, 128);
    let burst_c = concurrency.max(1).min(before.max_batch.max(1) as u32);
    let mut cases = Vec::new();

    // 1. Cold short single-turn chat (baseline latency & decode throughput).
    let short_prompt = "Explain sparse attention in two concise sentences.";
    let (_, short_stats) = run_single_chat(
        client,
        &model,
        vec![ChatTurnMessage {
            role: "user".to_owned(),
            content: short_prompt.to_owned(),
        }],
        gen_short,
    )
    .await?;
    cases.push(single_case("cold-short", &short_stats));

    // 2 & 3. Repeated long system prompt (cold vs warm hybrid prefix cache hit & speedup, R5).
    // Stamp a unique per-run nonce at the front so repeated runs against a long-lived server
    // start cold, and send the exact same request twice so cold/warm work is identical.
    let chars_per_tok =
        (short_prompt.len() as f64 / short_stats.prompt_tokens.max(1) as f64).clamp(1.0, 4.0);
    let max_prefix_tok = max_ctx.saturating_sub(gen_short as usize + 192).max(96);
    let target_prefix_tok = (max_ctx / 2).min(max_prefix_tok).clamp(96, 512);
    let target_sys_chars = ((target_prefix_tok as f64) * chars_per_tok) as usize;
    let run_nonce = next_run_nonce();
    let long_system = build_long_system_prompt(target_sys_chars, run_nonce);
    let pair_messages = vec![
        ChatTurnMessage {
            role: "system".to_owned(),
            content: long_system,
        },
        ChatTurnMessage {
            role: "user".to_owned(),
            content: "Summarize the Gated DeltaNet recurrence and its memory complexity."
                .to_owned(),
        },
    ];

    let (_, cold_sys) = run_single_chat(client, &model, pair_messages.clone(), gen_short).await?;
    cases.push(single_case("prefix-cold", &cold_sys));

    let (_, warm_sys) = run_single_chat(client, &model, pair_messages, gen_short).await?;
    cases.push(single_case("prefix-warm", &warm_sys));

    // Publish TTFT speedup only when explicit request-scoped telemetry proves
    // cold `Some(0)` -> warm `Some(> 0)` (missing telemetry stays unverified, R5).
    let prefix_speedup = if cold_sys.cached_prompt_tokens == Some(0)
        && warm_sys.cached_prompt_tokens.is_some_and(|c| c > 0)
        && cold_sys.ttft_ms > 0.0
        && warm_sys.ttft_ms > 0.0
    {
        Some(cold_sys.ttft_ms / warm_sys.ttft_ms)
    } else {
        None
    };

    // 4. Autonomous 3-turn chat dialogue (reuses prior conversation turns cleanly).
    let turn_gen = gen_short.clamp(16, 48);
    let mut history = vec![ChatTurnMessage {
        role: "system".to_owned(),
        content: format!("[run {run_nonce:016x}] You are a concise systems engineering assistant."),
    }];
    let followups = [
        "List three bottlenecks in local LLM decode.",
        "How does paged KV caching address the memory bottleneck?",
        "When does speculative decoding help most on a single GPU?",
    ];
    let mut mt_ttfts = Vec::with_capacity(followups.len());
    let mut mt_decode_secs = 0.0;
    let mut mt_total_secs = 0.0;
    let mut mt_decode_tokens = 0u32;
    let mut mt_prompt_tok = 0u32;
    let mut mt_cached_tok = Some(0u32);
    let mut mt_gen_tok = 0u32;
    for q in followups {
        history.push(ChatTurnMessage {
            role: "user".to_owned(),
            content: q.to_owned(),
        });
        let (reply, st) = run_single_chat(client, &model, history.clone(), turn_gen).await?;
        history.push(ChatTurnMessage {
            role: "assistant".to_owned(),
            content: reply,
        });
        mt_ttfts.push(st.ttft_ms);
        mt_decode_secs += st.decode_secs;
        mt_total_secs += st.total_secs;
        mt_decode_tokens += st.completion_tokens.saturating_sub(1);
        mt_prompt_tok += st.prompt_tokens;
        mt_cached_tok = match (mt_cached_tok, st.cached_prompt_tokens) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };
        mt_gen_tok += st.completion_tokens;
    }
    let mt_mean_ttft = mt_ttfts.iter().sum::<f64>() / mt_ttfts.len().max(1) as f64;
    let mt_p95_ttft = percentile_95(&mut mt_ttfts);
    let mt_decode_tok_s = if mt_decode_secs > 0.0 && mt_decode_tokens > 0 {
        f64::from(mt_decode_tokens) / mt_decode_secs
    } else {
        0.0
    };
    let mt_e2e_tok_s = if mt_total_secs > 0.0 && mt_gen_tok > 0 {
        f64::from(mt_gen_tok) / mt_total_secs
    } else {
        0.0
    };
    cases.push(BenchCaseResult {
        name: "multi-turn-3x".to_owned(),
        concurrency: 1,
        prompt_tokens: mt_prompt_tok,
        gen_tokens: mt_gen_tok,
        ttft_ms: mt_mean_ttft,
        p95_ttft_ms: mt_p95_ttft,
        decode_tok_s: mt_decode_tok_s,
        e2e_tok_s: mt_e2e_tok_s,
        cached_prompt_tokens: mt_cached_tok,
    });

    // 5. Concurrent chat burst (exercises continuous batching up to `min(concurrency, max_batch)`).
    if burst_c > 1 {
        let burst_prompts = [
            "Explain CUDA Graph replay overhead reduction in one paragraph.",
            "Describe how continuous batching interleaves chunked prefill and decode.",
            "What is the roofline arithmetic intensity threshold for BF16 GEMV?",
            "How does an LRU tiered expert cache hide PCIe transfers?",
        ];
        let wall_start = Instant::now();
        let mut join_set = JoinSet::new();
        for idx in 0..burst_c {
            let c = client.clone();
            let m = model.clone();
            let prompt = format!(
                "[run {run_nonce:016x} slot {idx}] {}",
                burst_prompts[(idx as usize) % burst_prompts.len()]
            );
            join_set.spawn(async move {
                run_single_chat(
                    &c,
                    &m,
                    vec![ChatTurnMessage {
                        role: "user".to_owned(),
                        content: prompt,
                    }],
                    gen_short,
                )
                .await
            });
        }
        let mut ttfts = Vec::with_capacity(burst_c as usize);
        let mut total_prompt = 0u32;
        let mut total_cached = Some(0u32);
        let mut total_gen = 0u32;
        let mut total_decode_tokens = 0u32;
        let mut earliest_first: Option<Instant> = None;
        let mut latest_finish: Option<Instant> = None;
        while let Some(res) = join_set.join_next().await {
            let (_, st) = res??;
            ttfts.push(st.ttft_ms);
            total_prompt += st.prompt_tokens;
            total_cached = match (total_cached, st.cached_prompt_tokens) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
            total_gen += st.completion_tokens;
            total_decode_tokens += st.completion_tokens.saturating_sub(1);
            if let Some(ft) = st.first_token_at {
                earliest_first = Some(earliest_first.map_or(ft, |prev| prev.min(ft)));
            }
            if let Some(fin) = st.finished_at {
                latest_finish = Some(latest_finish.map_or(fin, |prev| prev.max(fin)));
            }
        }
        let wall_secs = wall_start.elapsed().as_secs_f64();
        let p95_ttft = percentile_95(&mut ttfts);
        let median_ttft = ttfts[ttfts.len() / 2];
        let burst_decode_secs = match (earliest_first, latest_finish) {
            (Some(start), Some(end)) => end.saturating_duration_since(start).as_secs_f64(),
            _ => 0.0,
        };
        let agg_decode_tok_s = if burst_decode_secs > 0.0 && total_decode_tokens > 0 {
            f64::from(total_decode_tokens) / burst_decode_secs
        } else {
            0.0
        };
        let agg_e2e_tok_s = if wall_secs > 0.0 && total_gen > 0 {
            f64::from(total_gen) / wall_secs
        } else {
            0.0
        };
        cases.push(BenchCaseResult {
            name: format!("concurrent-c{burst_c}"),
            concurrency: burst_c,
            prompt_tokens: total_prompt,
            gen_tokens: total_gen,
            ttft_ms: median_ttft,
            p95_ttft_ms: p95_ttft,
            decode_tok_s: agg_decode_tok_s,
            e2e_tok_s: agg_e2e_tok_s,
            cached_prompt_tokens: total_cached,
        });
    }

    let after = client.status().await?;
    Ok(ServerBenchReport {
        before,
        after,
        cases,
        prefix_speedup,
    })
}

pub enum PromptSuite {
    Representative(Option<crate::ReasoningEffort>),
    HumanEval { body_only: bool },
}

const REPRESENTATIVE_PROMPTS: [(&str, &str); 5] = [
    (
        "code",
        "Write a Python function that merges overlapping half-open integer intervals. Include two examples, one with touching intervals. Explain its running time.",
    ),
    (
        "explanation",
        "Explain why the ocean moderates coastal temperatures in summer and winter. Write two short paragraphs for a high school student.",
    ),
    (
        "arithmetic",
        "A bus has 35 passengers. At the first stop 9 leave and 14 board. At the second stop one quarter of the passengers leave and 6 board. How many passengers are on the bus? Show your arithmetic.",
    ),
    (
        "debugging",
        "A Python loop appends lambda: i for i in range(3). Why do the callbacks all return 2? Show two fixes and explain why they work.",
    ),
    (
        "design",
        "Design a fair way to allocate one shared telescope between four astronomy clubs. Cover how to handle clouds, cancellations and competing requests. Give a concrete example.",
    ),
];

/// Measures interactive generation on fresh conversations, one request at a time.
pub async fn run_prompt_suite(
    client: &IonClient,
    max_tokens: u32,
    suite: PromptSuite,
) -> anyhow::Result<ServerBenchReport> {
    let (prompts, reasoning_effort, temperature, top_k, top_p) = match suite {
        PromptSuite::Representative(effort) => (
            REPRESENTATIVE_PROMPTS
                .iter()
                .map(|&(name, prompt)| (name.to_owned(), prompt.to_owned()))
                .collect::<Vec<_>>(),
            effort,
            0.7,
            40,
            0.95,
        ),
        PromptSuite::HumanEval { body_only } => {
            #[derive(serde::Deserialize)]
            struct HumanEval {
                prompts: Vec<String>,
            }
            let instruction = if body_only {
                concat!(
                    "Complete the following Python function. Return only the implementation statements ",
                    "that belong inside its body, in one ```python code block. Start with the first ",
                    "statement after the supplied docstring. Omit the supplied imports, helpers, ",
                    "function signature, docstring, and explanations."
                )
            } else {
                concat!(
                    "Complete the following Python function. Output ONLY valid Python code ",
                    "(either the full function or its body) inside a ```python code block, with no explanations."
                )
            };
            let dataset: HumanEval =
                serde_json::from_str(include_str!("../../data/human-eval.json"))?;
            anyhow::ensure!(
                dataset.prompts.len() == 164,
                "expected 164 HumanEval prompts"
            );
            let prompts = dataset
                .prompts
                .into_iter()
                .enumerate()
                .map(|(id, prompt)| {
                    let message = format!("{instruction}\n\n```python\n{prompt}```");
                    (format!("HumanEval/{id}"), message)
                })
                .collect();
            (prompts, Some(crate::ReasoningEffort::Off), 0.0, 1, 1.0)
        }
    };
    let before = client.status().await?;
    let mut cases = Vec::with_capacity(prompts.len());
    for (name, prompt) in prompts {
        let request = ChatRequestOptions {
            model: before.model_id.clone(),
            messages: vec![ChatTurnMessage {
                role: "user".to_owned(),
                content: prompt,
            }],
            max_tokens,
            temperature,
            reasoning_effort,
            top_k,
            top_p,
        };
        let (_, stats) = client.stream_chat(&request, |_| {}).await?;
        println!(
            "{name:<16} {:>6} output tokens, finished by {}",
            stats.completion_tokens, stats.finish_reason
        );
        cases.push(single_case(&name, &stats));
    }
    Ok(ServerBenchReport {
        before,
        after: client.status().await?,
        cases,
        prefix_speedup: None,
    })
}

async fn run_single_chat(
    client: &IonClient,
    model: &str,
    messages: Vec<ChatTurnMessage>,
    max_tokens: u32,
) -> anyhow::Result<(String, ChatTurnStats)> {
    let opts = ChatRequestOptions {
        model: model.to_owned(),
        messages,
        max_tokens,
        temperature: 0.0,
        reasoning_effort: None,
        top_p: 1.0,
        top_k: 1,
    };
    client.stream_chat(&opts, |_| {}).await
}

fn single_case(name: &str, stats: &ChatTurnStats) -> BenchCaseResult {
    BenchCaseResult {
        name: name.to_owned(),
        concurrency: 1,
        prompt_tokens: stats.prompt_tokens,
        gen_tokens: stats.completion_tokens,
        ttft_ms: stats.ttft_ms,
        p95_ttft_ms: stats.ttft_ms,
        decode_tok_s: stats.decode_tok_s(),
        e2e_tok_s: stats.e2e_tok_s(),
        cached_prompt_tokens: stats.cached_prompt_tokens,
    }
}

fn percentile_95(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(f64::total_cmp);
    let idx = ((samples.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(samples.len() - 1);
    samples[idx]
}

fn next_run_nonce() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let seq = BENCH_RUN_NONCE.fetch_add(1, Ordering::Relaxed);
    nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn build_long_system_prompt(target_chars: usize, run_nonce: u64) -> String {
    let base_paragraphs = [
        "Ion-Engine is a local Rust and CUDA inference engine built from scratch for hybrid Gated DeltaNet and Qwen Sparse Attention MoE architectures.",
        "Every decoder layer combines HyperConnections residual mixing with either a fixed-state linear recurrence or a 64-token paged sparse attention layer.",
        "Paged KV blocks are shared copy-on-write across requests that match a verified token prefix while recurrent state snapshots checkpoint Gated DeltaNet tails.",
        "Tiered expert caching keeps hot routed experts resident in VRAM and streams cold experts over pinned PCIe host memory overlapped with shared expert compute.",
        "Speculative decoding verifies multiple candidate tokens in one forward pass and rolls back rejected Gated DeltaNet states on GPU without recomputing prefill.",
    ];
    let mut out = format!("Run nonce {run_nonce:016x}. System specification:\n");
    let mut idx = 0usize;
    while out.len() < target_chars {
        let p = base_paragraphs[idx % base_paragraphs.len()];
        out.push_str(&format!("[section {}] {p}\n", idx + 1));
        idx += 1;
    }
    if out.len() > target_chars {
        let mut cut = target_chars;
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        if let Some(ws) = out[..cut].rfind(char::is_whitespace) {
            out.truncate(ws);
        } else {
            out.truncate(cut);
        }
    }
    out
}

/// Renders a crisp terminal summary suitable for CLI `ion bench` and `/bench` in `ion chat`.
pub fn format_bench_report(report: &ServerBenchReport) -> String {
    let a = &report.after;
    let b = &report.before;
    let mut out = String::new();
    out.push_str(&format!(
        "model              {} ({}, {})\n",
        a.model_id, a.architecture, a.weight_format
    ));
    out.push_str(&format!(
        "device             {} ({}, max_ctx={}, max_batch={})\n",
        a.device_name, a.device_sm, a.max_context, a.max_batch
    ));
    out.push_str(&format!(
        "memory             {} VRAM, {} pinned host, {}/{} experts resident\n",
        size(a.vram_used_bytes),
        size(a.host_pinned_bytes),
        a.resident_experts,
        a.total_experts
    ));
    out.push('\n');
    out.push_str(&format!(
        "{:<16} {:>4} {:>7} {:>6} {:>10} {:>10} {:>11} {:>10} {:>12}\n",
        "workload",
        "c",
        "prompt",
        "gen",
        "TTFT ms",
        "p95 ms",
        "decode t/s",
        "e2e t/s",
        "cached tok"
    ));
    out.push_str(&format!("{}\n", "-".repeat(95)));
    for c in &report.cases {
        let saved = match c.cached_prompt_tokens {
            Some(n) if n > 0 => format!("+{n}"),
            Some(_) => "-".to_owned(),
            None => "n/a".to_owned(),
        };
        out.push_str(&format!(
            "{:<16} {:>4} {:>7} {:>6} {:>10.2} {:>10.2} {:>11.1} {:>10.1} {:>12}\n",
            c.name,
            c.concurrency,
            c.prompt_tokens,
            c.gen_tokens,
            c.ttft_ms,
            c.p95_ttft_ms,
            c.decode_tok_s,
            c.e2e_tok_s,
            saved
        ));
    }

    out.push('\n');
    out.push_str("telemetry summary\n");
    let hits_delta = a
        .prefix_cache_hits_total
        .saturating_sub(b.prefix_cache_hits_total);
    let saved_delta = a
        .prefix_cache_tokens_saved_total
        .saturating_sub(b.prefix_cache_tokens_saved_total);
    let speedup_str = match report.prefix_speedup {
        Some(s) => format!(", {s:.2}x verified TTFT speedup"),
        None => ", TTFT speedup n/a (unverified cold->warm hit)".to_owned(),
    };
    out.push_str(&format!(
        "  prefix cache     {hits_delta} hits, {saved_delta} tokens saved{speedup_str}\n"
    ));
    out.push_str(&format!(
        "  KV pool          {}/{} free 64-tok pages\n",
        a.free_kv_blocks, a.total_kv_blocks
    ));
    let exp_hits = a.expert_hits.saturating_sub(b.expert_hits);
    let exp_misses = a.expert_misses.saturating_sub(b.expert_misses);
    let exp_total = exp_hits + exp_misses;
    if exp_total > 0 {
        let exp_promos = a.expert_promotions.saturating_sub(b.expert_promotions);
        let exp_zc = a
            .expert_zero_copy_fallbacks
            .saturating_sub(b.expert_zero_copy_fallbacks);
        let exp_pcie = a.expert_pcie_bytes.saturating_sub(b.expert_pcie_bytes);
        let hit_pct = exp_hits as f64 / exp_total as f64 * 100.0;
        out.push_str(&format!(
            "  expert cache     {hit_pct:.1}% hit ({exp_hits}/{exp_total}), {exp_promos} promos, {exp_zc} zero-copy, {} modeled miss PCIe\n",
            size(exp_pcie)
        ));
    }
    let spec_steps = a.spec_steps.saturating_sub(b.spec_steps);
    if spec_steps > 0 {
        let drafted = a.spec_drafted_tokens.saturating_sub(b.spec_drafted_tokens);
        let accepted = a
            .spec_accepted_tokens
            .saturating_sub(b.spec_accepted_tokens);
        let emitted = a.spec_emitted_tokens.saturating_sub(b.spec_emitted_tokens);
        let accept_pct = if drafted > 0 {
            accepted as f64 / drafted as f64 * 100.0
        } else {
            0.0
        };
        out.push_str(&format!(
            "  speculative      {:.2} accepted/step ({:.2} tok/step, {accept_pct:.1}% accept, depth={})\n",
            accepted as f64 / spec_steps as f64,
            emitted as f64 / spec_steps as f64,
            a.speculation_depth
        ));
    }
    out
}
