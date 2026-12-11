use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use ion_engine::{
    GenerationRequest, HardwarePlanner, PlannerInput, PrefillChunk, Qwen4Runtime, SamplingParams,
    ScheduledBatch, SequenceId, strategy_for,
};
use ion_hal::{Context, DeviceProfile, host_memory_bytes};
use ion_model::Model;
use serde::Deserialize;

#[derive(Parser)]
#[command(
    about = "Capture target taps + final_norm on self-rollouts and corpus passages for DFlash2 distillation"
)]
struct Args {
    model: String,
    #[arg(long)]
    draft_model: PathBuf,
    #[arg(long)]
    corpus: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 224)]
    rollout_tokens: usize,
    #[arg(long, default_value_t = 64)]
    corpus_passages: usize,
    #[arg(long, default_value_t = 384)]
    max_corpus_tokens: usize,
}

#[derive(Deserialize)]
struct Passage {
    text: String,
}

const ROLLOUT_PROMPTS: &[&str] = &[
    // Systems, Rust, CUDA, C++, TypeScript, Python, SQL coding & debugging
    "Write a Rust lock-free ring buffer for single-producer single-consumer byte streaming with acquire/release atomics and explain memory ordering.",
    "Implement a CUDA kernel for warp-level segmented prefix sum with vectorized float4 loads and discuss shared-memory bank conflicts.",
    "Write a Python asyncio task pool with bounded concurrency, backpressure, cancellation propagation, and structured error reporting.",
    "Explain why a B-tree index in PostgreSQL can become bloated under heavy UPDATE workloads and show SQL queries to diagnose and reclaim space.",
    "Write a TypeScript recursive descent parser for a small arithmetic expression language with operator precedence, parentheses, and unary minus.",
    "Debug a C++20 coroutine memory leak where a promise object outlives the caller frame, and show the minimal RAII fix.",
    "Write a Rust iterator adapter that merges K sorted iterators using a BinaryHeap without cloning keys.",
    "Design a zero-copy binary wire framing protocol in Rust using bytes::BytesMut with length-prefixed frames and CRC32C checksums.",
    "Implement Tarjan's strongly connected components algorithm in Python cleanly without hitting default recursion limits.",
    "Write a SQL window-function query that computes 7-day rolling active users, session gaps, and week-over-week retention.",
    "Explain how Linux epoll edge-triggered mode differs from level-triggered mode and write a minimal non-blocking TCP echo loop in C.",
    "Implement an LRU cache with O(1) get and put in Go using a doubly linked list and map, plus safe concurrent access.",
    "Write a CUDA reduction kernel that computes mean and variance in a single pass using Welford's online algorithm across warps.",
    "Explain how Rust's Pin<P> guarantees address stability for self-referential futures and show an example where Unpin fails.",
    "Write a Python decorator that caches async function results with per-key singleflight deduplication and TTL expiration.",
    "Implement a compact roaring-style bitmap intersection in Rust using SIMD-friendly u64 words and popcount.",
    "Show how to profile L2 cache misses and DRAM bandwidth saturation on an NVIDIA GPU using Nsight Compute metrics.",
    "Write a clean bash and PowerShell script comparison for safely rotating log files while keeping open file descriptors valid.",
    "Implement a Myers diff algorithm in TypeScript that outputs minimal edit hunks for two arrays of lines.",
    "Write a Rust serde custom deserializer that accepts either a single string or a list of strings into Vec<String>.",
    "Explain how MVCC snapshot isolation prevents dirty reads while still permitting write skew, with a concrete bank-transfer example.",
    "Implement an adaptive radix tree node lookup in C++ with 4, 16, 48, and 256 child layouts.",
    "Write a Python script using sqlite3 in WAL mode that batches 50,000 inserts safely with retry on SQLITE_BUSY.",
    "Explain how IEEE-754 BF16, FP16, and E4M3 FP8 differ in exponent range, mantissa bits, and rounding behavior during GEMM accumulation.",
    // Math, algorithms, reasoning
    "Prove that there are infinitely many primes congruent to 3 modulo 4, and verify each logical step.",
    "Derive the closed-form solution for the linear recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2, a_1 = 5.",
    "A fair die is rolled repeatedly until two consecutive sixes appear. Compute the exact expected number of rolls using Markov states.",
    "Explain why Cholesky decomposition requires a symmetric positive definite matrix and show how diagonal damping stabilizes ill-conditioned Hessians.",
    "Solve step by step: find all real solutions to x^4 - 5x^2 + 4 = 0 and verify each root.",
    "Derive the Kullback-Leibler divergence between two univariate Gaussians N(mu1, sigma1^2) and N(mu2, sigma2^2).",
    "Compare amortized complexity of dynamic array resizing by factor 2 vs factor 1.5 and explain memory reuse implications.",
    "Explain the Walsh-Hadamard transform, why H_n / sqrt(n) is orthogonal, and how randomized sign flips spread activation outliers across channels.",
    "Given an undirected weighted graph with negative edges but no negative cycles, explain why Dijkstra fails and Bellman-Ford succeeds.",
    "Compute the determinant of a 4x4 Vandermonde matrix symbolically and show the pattern for general n.",
    "A factory has two machines: A produces 60% of items with 2% defect rate, B produces 40% with 5% defect rate. Find P(B | defective).",
    "Explain why speculative decoding with rejection sampling preserves the exact target token distribution.",
    // Architecture, design, explanations, structured output
    "Design a local-first distributed key-value store with CRDT last-writer-wins registers and Merkle-tree anti-entropy sync.",
    "Compare paged KV caches versus contiguous ring buffers for long-context transformer inference under memory pressure.",
    "Outline a clean REST API schema in JSON for a CI job runner supporting artifacts, streaming logs, cancellation, and retries.",
    "Explain the trade-offs between tensor parallelism, pipeline parallelism, and expert parallelism for serving sparse MoE models across 4 nodes.",
    "Write a concise engineering RFC for migrating a monolithic monolith job queue to partitioned event logs with dead-letter queues.",
    "Summarize the architectural differences between linear attention / DeltaNet recurrence and quadratic softmax attention at 512K context.",
    "Create a structured Markdown troubleshooting checklist for diagnosing GPU out-of-memory errors and PCIe transfer stalls.",
    "Explain how prefix caching interacts with recurrent state snapshots in hybrid attention-SSM models.",
    "Design a deterministic benchmark harness that measures TTFT, inter-token latency, p95 tail latency, and KV cache hit rate.",
    "Write a concise technical guide explaining zero-copy mmap model loading and OS page cache behavior on Windows and Linux.",
    "Explain why mixed-precision per-neuron quantization outperforms uniform quantization when router activation frequencies follow a power law.",
    "Compare TCP BBR and CUBIC congestion control algorithms under high-bandwidth, high-RTT links with shallow router buffers.",
    // Conversational assistant, planning, editing
    "I have 45 minutes to prepare a dinner for four using chicken thighs, lemons, garlic, rice, and broccoli. Give a practical timeline.",
    "Rewrite this stiff email into a clear, friendly message: 'Per our earlier correspondence, the deliverables remain pending review.'",
    "Give five concrete, non-obvious tips for reducing cold-start latency in a Rust CLI tool distributed as a single binary.",
    "Compare acoustic guitars with spruce tops versus cedar tops for fingerstyle playing, in plain everyday terms.",
    "Draft a concise changelog entry summarizing memory reductions, faster prefill, and improved quantization accuracy for a v0.4 release.",
    "Explain the difference between index funds, ETFs, and mutual funds in three short paragraphs for a beginner.",
    "Propose a 4-week progressive running plan for someone returning after a 3-month break who wants to run a comfortable 10K.",
    "Create a compact YAML configuration example for a multi-service local development stack with Postgres, Redis, and a Rust API.",
    // Multilingual (French, Spanish, German, Japanese, Chinese)
    "Explique clairement en francais la difference entre la concurrence et le parallelisme, avec deux exemples concrets en programmation.",
    "Redige une courte note technique en francais sur l'optimisation de la bande passante memoire sur GPU moderne.",
    "Explica en espanol como funciona una tabla hash con direccionamiento abierto y por que importa el factor de carga.",
    "Escribe una funcion en Python con comentarios en espanol que valide direcciones IPv4 e IPv6 sin expresiones regulares complejas.",
    "Erklaere auf Deutsch den Unterschied zwischen Stack- und Heap-Speicher in Systemprogrammiersprachen wie Rust und C++.",
    "Schreibe eine kurze Zusammenfassung auf Deutsch darueber, wie BPE-Tokenizer Text in Subword-Tokens zerlegen.",
    "日本語で、TransformerにおけるKVキャッシュの仕組みとメモリ削減手法について簡潔に説明してください。",
    "用中文简明解释什么是专家混合模型（MoE）以及路由器负载均衡的重要性。",
];

fn format_chat(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
}

fn main() -> Result<()> {
    let args = Args::parse();
    let draft_str = args
        .draft_model
        .to_str()
        .context("draft model path must be UTF-8")?;

    let model = Model::open(&args.model)?;
    let tokenizer = model.load_tokenizer()?;
    let config = model.architecture.config().clone();
    let eos_ids: Vec<u32> = [
        tokenizer.special_token_id("<|im_end|>"),
        tokenizer.special_token_id("<|endoftext|>"),
    ]
    .into_iter()
    .flatten()
    .collect();

    let max_seq_ctx = (args.max_corpus_tokens.max(args.rollout_tokens + 192) as u64).max(1024);
    let context = Context::new(0)?;
    let device = DeviceProfile::probe(&context, 0)?;

    // Phase 1: Generate diverse on-policy self-rollouts using Stage B v3 + DFlash2!
    let t0 = Instant::now();
    let mut sequences: Vec<Vec<u32>> = Vec::new();
    {
        let inventory = model.inventory();
        let plan = HardwarePlanner::default().plan(&PlannerInput {
            device: &device,
            model: &config,
            weights: &inventory,
            host_ram_bytes: host_memory_bytes().unwrap_or(0),
            max_batch: 1,
            context_tokens: max_seq_ctx,
            vram_budget_bytes: None,
            max_resident_experts: None,
            speculation_depth: None,
            dflash_checkpoint: Some(draft_str),
        })?;
        let mut rt = Qwen4Runtime::new(model, &plan, max_seq_ctx)?;
        rt.enable_dflash(&args.draft_model)?;
        let mut strat = strategy_for(&plan, rt);

        let mut total_gen = 0usize;
        for (i, prompt) in ROLLOUT_PROMPTS.iter().enumerate() {
            let formatted = format_chat(prompt);
            let prompt_ids = tokenizer.encode(&formatted);
            let id = SequenceId((i + 1) as u64);
            // 2/3 greedy, 1/3 sampled (temp=0.6) for broad yet sharp teacher coverage
            let sampling = if i % 3 == 2 {
                SamplingParams {
                    temperature: 0.6,
                    top_p: 0.95,
                    top_k: 40,
                    seed: Some(1000 + i as u64),
                }
            } else {
                SamplingParams::greedy()
            };
            strat.register_sequence(GenerationRequest {
                id,
                prompt: prompt_ids.clone(),
                max_new_tokens: args.rollout_tokens as u32,
                sampling,
                stop_tokens: eos_ids.clone(),
            })?;

            let mut full = prompt_ids.clone();
            let mut produced_total = 0usize;
            let first = strat.step(&ScheduledBatch {
                prefill: vec![PrefillChunk {
                    id,
                    tokens: 0..prompt_ids.len(),
                }],
                decode: Vec::new(),
            })?;
            let mut hit_eos = false;
            for (_, toks) in first.tokens {
                for tok in toks {
                    full.push(tok);
                    produced_total += 1;
                    if eos_ids.contains(&tok) {
                        hit_eos = true;
                        break;
                    }
                }
            }
            while !hit_eos && produced_total < args.rollout_tokens {
                let step = strat.step(&ScheduledBatch {
                    prefill: Vec::new(),
                    decode: vec![id],
                })?;
                let mut produced = 0usize;
                for (_, toks) in step.tokens {
                    for tok in toks {
                        full.push(tok);
                        produced_total += 1;
                        produced += 1;
                        if eos_ids.contains(&tok) || produced_total >= args.rollout_tokens {
                            hit_eos = true;
                            break;
                        }
                    }
                }
                if produced == 0 {
                    break;
                }
            }
            strat.release_sequence(id);
            total_gen += produced_total;
            if full.len() >= 32 {
                sequences.push(full);
            }
            if (i + 1) % 16 == 0 || i + 1 == ROLLOUT_PROMPTS.len() {
                let ss = strat.speculative_stats().unwrap_or_default();
                eprintln!(
                    "[rollout] {}/{} prompts ({} gen tokens, {:.1}s, mean_acc={:.2})",
                    i + 1,
                    ROLLOUT_PROMPTS.len(),
                    total_gen,
                    t0.elapsed().as_secs_f64(),
                    ss.mean_accepted_per_step()
                );
            }
        }
    }

    // Add diverse corpus passages for off-policy generalization coverage
    let model2 = Model::open(&args.model)?;
    let tok2 = model2.load_tokenizer()?;
    if let Some(corpus_path) = &args.corpus {
        let passages: Vec<Passage> = serde_json::from_str(&std::fs::read_to_string(corpus_path)?)?;
        let mut added = 0usize;
        for p in passages {
            if added >= args.corpus_passages {
                break;
            }
            let mut ids = tok2.encode(&p.text);
            if ids.len() < 48 {
                continue;
            }
            ids.truncate(args.max_corpus_tokens);
            sequences.push(ids);
            added += 1;
        }
        eprintln!(
            "[corpus] Added {added} passages from {}",
            corpus_path.display()
        );
    }
    ensure!(!sequences.is_empty(), "no sequences collected");

    // Phase 2: Capture exact Stage B v3 taps [L, 5*2048] BF16 + final_norm [L, 2048] BF16
    let t1 = Instant::now();
    let inventory2 = model2.inventory();
    let plan2 = HardwarePlanner::default().plan(&PlannerInput {
        device: &device,
        model: &config,
        weights: &inventory2,
        host_ram_bytes: host_memory_bytes().unwrap_or(0),
        max_batch: 1,
        context_tokens: max_seq_ctx,
        vram_budget_bytes: None,
        max_resident_experts: None,
        speculation_depth: None,
        dflash_checkpoint: Some(draft_str),
    })?;
    let mut rt2 = Qwen4Runtime::new(model2, &plan2, max_seq_ctx)?;
    rt2.enable_dflash(&args.draft_model)?;

    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = BufWriter::new(File::create(&args.output)?);
    out.write_all(b"IONDF001")?;
    out.write_all(&(sequences.len() as u32).to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;

    let mut total_tokens = 0usize;
    for (si, seq) in sequences.iter().enumerate() {
        rt2.reset()?;
        let mut all_taps: Vec<u8> = Vec::with_capacity(seq.len() * 5 * 2048 * 2);
        let mut all_fn: Vec<u8> = Vec::with_capacity(seq.len() * 2048 * 2);
        rt2.forward_capture_dflash_taps(seq, |taps_raw, fn_raw| {
            all_taps.extend_from_slice(taps_raw);
            all_fn.extend_from_slice(fn_raw);
            Ok(())
        })?;
        ensure!(
            all_taps.len() == seq.len() * 5 * 2048 * 2,
            "tap byte count mismatch"
        );
        ensure!(
            all_fn.len() == seq.len() * 2048 * 2,
            "final_norm byte count mismatch"
        );
        out.write_all(&(seq.len() as u32).to_le_bytes())?;
        for &tok in seq {
            out.write_all(&tok.to_le_bytes())?;
        }
        out.write_all(&all_taps)?;
        out.write_all(&all_fn)?;
        total_tokens += seq.len();
        if (si + 1) % 20 == 0 || si + 1 == sequences.len() {
            eprintln!(
                "[capture] {}/{} sequences ({} tokens) in {:.1}s",
                si + 1,
                sequences.len(),
                total_tokens,
                t1.elapsed().as_secs_f64()
            );
        }
    }
    out.flush()?;
    let bytes = std::fs::metadata(&args.output)?.len();
    eprintln!(
        "[done] Saved {} ({} seqs, {} tokens, {:.2} MiB) in {:.1}s total",
        args.output.display(),
        sequences.len(),
        total_tokens,
        bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
