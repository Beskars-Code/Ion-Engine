use std::time::Instant;

use anyhow::ensure;
use ion_engine::{
    DecodeStrategy, GenerationRequest, PrefillChunk, SamplingParams, ScheduledBatch, SequenceId,
};

use crate::RuntimeArgs;
use crate::client::IonClient;
use crate::client::bench_suite::{
    PromptSuite, format_bench_report, run_prompt_suite, run_server_bench_suite,
};
use crate::report::{print_session, size};
use crate::session::Session;

pub fn bench_server(
    url: &str,
    gen_tokens: u32,
    concurrency: u32,
    suite: Option<PromptSuite>,
) -> anyhow::Result<()> {
    ensure!(gen_tokens > 0, "--gen-tokens must be at least 1");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let client = IonClient::new(url)?;
        println!("target             {}", client.base_url());
        if let Some(suite) = suite {
            match suite {
                PromptSuite::HumanEval { body_only } => {
                    println!("suite              HumanEval, 164 single-stream chats in task order, greedy, reasoning off, cap {gen_tokens}");
                    if body_only {
                        println!("output format      implementation body only");
                    }
                    println!("decode throughput  output tokens after the first divided by elapsed seconds after the first token");
                }
                PromptSuite::Representative(_) => {
                    println!("suite              five single-stream chats, temperature 0.7, top-k 40, top-p 0.95");
                }
            }
            let report = run_prompt_suite(&client, gen_tokens, suite).await?;
            print!("{}", format_bench_report(&report));
            let mut rates: Vec<_> = report.cases.iter().map(|case| case.decode_tok_s).collect();
            rates.sort_by(f64::total_cmp);
            let median = (rates[(rates.len() - 1) / 2] + rates[rates.len() / 2]) / 2.0;
            println!("median decode      {median:.1} output tok/s");
            return Ok(());
        }
        println!(
            "suite              autonomous chat loop (cold-short, prefix-cold, prefix-warm, multi-turn-3x, concurrent c<={concurrency})"
        );
        println!();
        let report = run_server_bench_suite(&client, gen_tokens, concurrency).await?;
        print!("{}", format_bench_report(&report));
        Ok(())
    })
}

pub fn bench(
    spec: &str,
    ordinal: usize,
    mut runtime_args: RuntimeArgs,
    prompt_tokens: u32,
    gen_tokens: u32,
    sampling: SamplingParams,
) -> anyhow::Result<()> {
    ensure!(prompt_tokens > 0, "--prompt-tokens must be at least 1");
    ensure!(gen_tokens > 0, "--gen-tokens must be at least 1");
    ensure!(
        sampling.temperature.is_finite() && sampling.temperature >= 0.0,
        "--temperature must be finite and at least 0"
    );
    ensure!(
        (0.0..=1.0).contains(&sampling.top_p),
        "--top-p must be between 0 and 1"
    );
    let batch_size = runtime_args.max_batch.max(1);
    let needed_ctx = u64::from(prompt_tokens) + u64::from(gen_tokens);
    runtime_args.context = runtime_args.context.max(needed_ctx);

    let session = Session::open_with_bandwidth(spec, ordinal, &runtime_args)?;
    let model_max_ctx = session.model.architecture.config().max_context;
    ensure!(
        needed_ctx <= model_max_ctx,
        "workload ({prompt_tokens} prompt + {gen_tokens} generated = {needed_ctx} tokens) \
         exceeds model max_context ({model_max_ctx})"
    );
    print_session(&session);
    let sampled = sampling.temperature > 0.0 && sampling.top_k != 1;
    let mode = if sampled {
        let seed = sampling
            .seed
            .map_or_else(|| "default".to_owned(), |seed| seed.to_string());
        format!(
            "temperature={}, top_p={}, top_k={}, seed={seed}",
            sampling.temperature, sampling.top_p, sampling.top_k
        )
    } else {
        "greedy".to_owned()
    };
    println!(
        "workload           {prompt_tokens} prompt tokens, {gen_tokens} generated, batch={batch_size} ({mode})"
    );

    let vocab = session.model.architecture.config().vocab_size.max(2);
    let peak_gb_s = session.device.measured_bandwidth_gb_s;
    let prompt: Vec<u32> = (0..prompt_tokens).map(|i| (i % (vocab - 1)) + 1).collect();

    let (autotune, tuned_report) = session.ensure_autotune();

    let speculation_depth = session.plan.speculation_depth;
    let (context, mut strategy) = session.into_strategy(runtime_args.context, &autotune)?;

    run_batch_once(
        strategy.as_mut(),
        &prompt[..prompt.len().min(32)],
        gen_tokens.min(8),
        batch_size,
        1000,
        &sampling,
    )?;

    let timing = run_batch_once(
        strategy.as_mut(),
        &prompt,
        gen_tokens,
        batch_size,
        2000,
        &sampling,
    )?;
    let expert_stats = strategy.expert_cache_stats();
    let spec_stats = strategy.speculative_stats();
    let decode_bytes_total = if let Some(ec) = expert_stats {
        timing.modeled_non_expert_bytes + ec.vram_expert_bytes
    } else {
        timing.modeled_non_expert_bytes + timing.modeled_expert_bytes
    };
    let bw_basis = if expert_stats.is_some() {
        "target dense + state + resident expert hits"
    } else {
        "target dense + avg top-k experts + per-step state"
    };
    let vram_alloc = strategy.vram_used_bytes() as u64;
    let pinned_alloc = strategy.host_pinned_bytes() as u64;
    let (free_vram, total_vram) = context.memory_info()?;
    let driver_used = (total_vram - free_vram) as u64;

    let decode_tokens_per_seq = timing.decode_tokens_per_seq;
    let total_decode_tokens = timing.total_decode_tokens;
    let agg_decode_tok_s = if timing.decode_secs > 0.0 && total_decode_tokens > 0 {
        f64::from(total_decode_tokens) / timing.decode_secs
    } else {
        0.0
    };
    let per_seq_tok_s = agg_decode_tok_s / f64::from(batch_size);
    let modeled_gb_s = if timing.decode_secs > 0.0 && decode_tokens_per_seq > 0 {
        decode_bytes_total as f64 / timing.decode_secs / 1e9
    } else {
        0.0
    };

    println!();
    println!("benchmark results");
    println!("  TTFT             {:.2} ms", timing.ttft_ms);
    if batch_size > 1 {
        println!(
            "  decode           {:.1} tok/s aggregate ({:.1} tok/s per seq, batch={batch_size}, {} steps in {:.2} ms)",
            agg_decode_tok_s,
            per_seq_tok_s,
            timing.decode_steps,
            timing.decode_secs * 1e3
        );
    } else {
        println!(
            "  decode           {:.1} tok/s ({decode_tokens_per_seq} tokens in {} steps, {:.2} ms)",
            agg_decode_tok_s,
            timing.decode_steps,
            timing.decode_secs * 1e3
        );
    }
    if let Some(peak) = peak_gb_s {
        let pct = modeled_gb_s / peak * 100.0;
        println!(
            "  modeled bw       {modeled_gb_s:.2} GB/s ({pct:.2}% of {peak:.0} GB/s measured peak; {bw_basis})"
        );
    } else {
        println!("  modeled bw       {modeled_gb_s:.2} GB/s ({bw_basis})");
    }
    println!(
        "  memory           {} allocated VRAM ({} driver total), {} pinned host",
        size(vram_alloc),
        size(driver_used),
        size(pinned_alloc)
    );
    if let Some(ss) = spec_stats
        && ss.steps > 0
    {
        println!(
            "  speculative      {:.2} accepted/step ({:.2} tok/step, {:.1}% accept, {}/{} drafts, {} steps, depth={})",
            ss.mean_accepted_per_step(),
            ss.mean_tokens_per_step(),
            ss.acceptance_rate() * 100.0,
            ss.accepted_tokens,
            ss.drafted_tokens,
            ss.steps,
            speculation_depth
        );
    } else if sampled && timing.decode_steps > 0 {
        let emitted_per_step = f64::from(total_decode_tokens) / f64::from(timing.decode_steps);
        println!("  speculative      {emitted_per_step:.2} tok/step (no drafts)");
    }
    if let Some(ec) = expert_stats {
        let decode_steps_u64 = u64::from(timing.decode_steps.max(1));
        let pcie_per_step = ec.pcie_bytes / decode_steps_u64;
        let pcie_gb_s = if timing.decode_secs > 0.0 {
            ec.pcie_bytes as f64 / timing.decode_secs / 1e9
        } else {
            0.0
        };
        println!(
            "  expert cache     {:.1}% hit rate ({}/{} hits, {} promos, {} zero-copy, {}/step modeled miss PCIe, {:.2} GB/s modeled PCIe)",
            ec.hit_rate() * 100.0,
            ec.hits,
            ec.hits + ec.misses,
            ec.promotions,
            ec.zero_copy_fallbacks,
            size(pcie_per_step),
            pcie_gb_s
        );
        if let Some(vram_peak) = peak_gb_s {
            const PCIE_PEAK_GB_S: f64 = 50.0;
            let vram_step = decode_bytes_total as f64 / decode_steps_u64 as f64;
            let pcie_step = pcie_per_step as f64;
            let t_vram_us = (vram_step / (vram_peak * 1e9)) * 1e6;
            let t_pcie_us = (pcie_step / (PCIE_PEAK_GB_S * 1e9)) * 1e6;
            let t_min_us = t_vram_us.max(t_pcie_us);
            let t_serial_us = t_vram_us + t_pcie_us;
            let actual_us = if timing.decode_steps > 0 {
                (timing.decode_secs / f64::from(timing.decode_steps)) * 1e6
            } else {
                0.0
            };
            println!(
                "  tiered bounds    t_min={t_min_us:.1} us, t_serial={t_serial_us:.1} us, measured={actual_us:.1} us (modeled VRAM + modeled miss-expert PCIe)"
            );
        }
    }
    if !tuned_report.is_empty() {
        println!();
        println!(
            "autotuned decode kernels (NVRTC: {})",
            ion_hal::nvrtc_available()
        );
        for (label, entry) in &tuned_report {
            println!(
                "  {:<12} [1x{}x{}] threads={} tile_n={} tile_k={} -> {:.1} us ({:.1} GB/s)",
                label,
                entry.problem.n,
                entry.problem.k,
                entry.config.block_threads,
                entry.config.tile_n,
                entry.config.tile_k,
                entry.median_us,
                entry.achieved_gb_s
            );
        }
    }
    Ok(())
}

struct RunTiming {
    ttft_ms: f64,
    decode_secs: f64,
    decode_steps: u32,
    decode_tokens_per_seq: u32,
    total_decode_tokens: u32,
    modeled_non_expert_bytes: u64,
    modeled_expert_bytes: u64,
}

fn run_batch_once(
    strategy: &mut dyn DecodeStrategy,
    prompt: &[u32],
    gen_tokens: u32,
    batch_size: u32,
    seq_base: u64,
    sampling: &SamplingParams,
) -> anyhow::Result<RunTiming> {
    let ids: Vec<SequenceId> = (0..batch_size)
        .map(|i| SequenceId(seq_base + u64::from(i)))
        .collect();
    for (idx, &id) in ids.iter().enumerate() {
        let mut seq_prompt = prompt.to_vec();
        if idx > 0 && !seq_prompt.is_empty() {
            seq_prompt[0] = (idx as u32 % 16) + 1;
        }
        strategy.register_sequence(GenerationRequest {
            id,
            prompt: seq_prompt,
            max_new_tokens: gen_tokens,
            sampling: sampling.clone(),
            stop_tokens: Vec::new(),
        })?;
    }

    let prefill_start = Instant::now();
    let prefill_chunks: Vec<PrefillChunk> = ids
        .iter()
        .map(|&id| PrefillChunk {
            id,
            tokens: 0..prompt.len(),
        })
        .collect();
    let first = strategy.step(&ScheduledBatch {
        prefill: prefill_chunks,
        decode: Vec::new(),
    })?;
    let ttft_ms = prefill_start.elapsed().as_secs_f64() * 1e3;

    let mut generated = vec![0u32; ids.len()];
    for (id, toks) in &first.tokens {
        if let Some(pos) = ids.iter().position(|x| x == id) {
            generated[pos] += toks.len() as u32;
        }
    }

    strategy.reset_expert_cache_stats();
    strategy.reset_speculative_stats();
    let dense_per_step = strategy.decode_step_dense_bytes();
    let modeled_expert_per_step = strategy.decode_step_modeled_expert_bytes();
    let mut modeled_non_expert_bytes = 0u64;
    let mut modeled_expert_bytes = 0u64;

    let decode_start = Instant::now();
    let mut decode_steps = 0u32;
    let mut total_decode_tokens = 0u32;
    loop {
        let active_positions: Vec<(usize, SequenceId)> = ids
            .iter()
            .enumerate()
            .filter_map(|(pos, &id)| (generated[pos] < gen_tokens).then_some((pos, id)))
            .collect();
        if active_positions.is_empty() {
            break;
        }
        let prev_drafted = strategy.speculative_stats().map_or(0, |s| s.drafted_tokens);
        let active: Vec<SequenceId> = active_positions.iter().map(|&(_, id)| id).collect();
        let step = strategy.step(&ScheduledBatch {
            prefill: Vec::new(),
            decode: active,
        })?;
        let drafted_this_step = strategy
            .speculative_stats()
            .map_or(0, |s| s.drafted_tokens.saturating_sub(prev_drafted))
            as u32;
        let verify_positions = if active_positions.len() == 1 {
            1 + drafted_this_step
        } else {
            1
        };
        modeled_non_expert_bytes += dense_per_step;
        for &(pos, _) in &active_positions {
            let base_seq_len = prompt.len() as u32 + generated[pos];
            for offset in 0..verify_positions {
                modeled_non_expert_bytes += strategy.decode_step_state_bytes(base_seq_len + offset);
            }
        }
        modeled_expert_bytes += modeled_expert_per_step;
        decode_steps += 1;
        for (id, toks) in &step.tokens {
            if let Some(pos) = ids.iter().position(|x| x == id) {
                let n = toks.len() as u32;
                generated[pos] += n;
                total_decode_tokens += n;
            }
        }
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();
    for id in ids {
        strategy.release_sequence(id);
    }
    Ok(RunTiming {
        ttft_ms,
        decode_secs,
        decode_steps,
        decode_tokens_per_seq: total_decode_tokens / batch_size.max(1),
        total_decode_tokens,
        modeled_non_expert_bytes,
        modeled_expert_bytes,
    })
}
