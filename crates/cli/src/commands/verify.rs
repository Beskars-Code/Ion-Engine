use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use anyhow::{Context as _, bail, ensure};
use ion_engine::{
    GenerationRequest, HardwarePlanner, PlannerInput, PrefillChunk, Qwen4Runtime, SamplingParams,
    ScheduledBatch, SequenceId, strategy_for,
};
use ion_hal::{Context, DeviceProfile, host_memory_bytes};
use ion_model::{Dtype, Model, SafetensorsFile};
use serde::Deserialize;

const MIN_COSINE_SIM: f32 = 0.999;

#[derive(Deserialize)]
struct ReferenceMeta {
    #[serde(default)]
    prompt_text: Option<String>,
    prompt_tokens: Vec<u32>,
    #[serde(default)]
    greedy_next_tokens: Vec<u32>,
}

/// Runs the model on the reference prompt, compares every dumped layer
/// activation and the final logits within `tolerance` and cosine similarity,
/// and checks greedy continuation tokens (see docs/architecture.md).
pub fn verify(
    spec: &str,
    ordinal: usize,
    reference: &Path,
    tolerance: f32,
    max_vram_experts: Option<u64>,
    speculate: Option<u32>,
) -> anyhow::Result<()> {
    ensure!(
        reference.is_dir(),
        "reference dump {} is not a directory",
        reference.display()
    );
    ensure!(
        tolerance.is_finite() && tolerance >= 0.0,
        "tolerance must be finite and non-negative (got {tolerance})"
    );
    let meta_path = reference.join("meta.json");
    let meta: ReferenceMeta = serde_json::from_slice(
        &fs::read(&meta_path).with_context(|| format!("reading {}", meta_path.display()))?,
    )
    .with_context(|| format!("parsing {}", meta_path.display()))?;
    ensure!(
        !meta.prompt_tokens.is_empty(),
        "reference meta.json has empty prompt_tokens"
    );

    let ref_tensors = SafetensorsFile::open(&reference.join("activations.safetensors"))?;
    ensure!(
        !ref_tensors.tensors().is_empty(),
        "reference activations.safetensors has no tensors"
    );
    let model = Model::open(spec)?;
    let config = model.architecture.config().clone();
    println!(
        "model              {} ({} layers, hidden {}, {} tensors mapped)",
        config.architecture,
        config.layers.len(),
        config.hidden_size,
        model.weights.len()
    );
    println!(
        "reference          {} ({} prompt tokens, tolerance {tolerance:.1e})",
        reference.display(),
        meta.prompt_tokens.len()
    );

    verify_tokenizer(&model, &meta)?;

    let context = Context::new(ordinal)?;
    let device = DeviceProfile::probe(&context, ordinal)?;
    let inventory = model.inventory();
    let needed_ctx = (meta.prompt_tokens.len() + meta.greedy_next_tokens.len() + 16) as u64;
    let plan = HardwarePlanner::default().plan(&PlannerInput {
        device: &device,
        model: &config,
        weights: &inventory,
        host_ram_bytes: host_memory_bytes().unwrap_or(0),
        max_batch: 1,
        context_tokens: needed_ctx,
        vram_budget_bytes: None,
        max_resident_experts: max_vram_experts,
        speculation_depth: Some(0),
        dflash_checkpoint: None,
    })?;
    println!(
        "placement          {} ({}/{} experts in VRAM, {} offloaded)",
        plan.weight_format.name(),
        plan.experts.resident_experts,
        plan.experts.total_experts,
        plan.experts.total_experts - plan.experts.resident_experts
    );
    let mut runtime = Qwen4Runtime::new(model, &plan, needed_ctx)?;

    let captured = runtime.forward_with_capture(&meta.prompt_tokens)?;
    let expected_names: BTreeSet<&str> = ref_tensors.tensors().keys().map(String::as_str).collect();
    let mut checked_names = BTreeSet::new();

    println!();
    println!(
        "{:<24} {:<14} {:>12} {:>12}  status",
        "tensor", "shape", "max_abs_err", "cos_sim"
    );
    for actual in &captured {
        checked_names.insert(actual.name.as_str());
        let stats = compare_tensor(actual, &ref_tensors)?;
        let ok = stats.max_err.is_finite()
            && stats.cos_sim.is_finite()
            && stats.max_err <= tolerance
            && stats.cos_sim >= MIN_COSINE_SIM;
        println!(
            "{:<24} {:<14} {:>12.3e} {:>12.6}  {}",
            actual.name,
            format!("{:?}", actual.shape),
            stats.max_err,
            stats.cos_sim,
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            bail!(
                "tensor `{}` exceeded tolerance {tolerance:.1e} \
                 (max_abs_err={:.3e}, cos_sim={:.6}, worst_idx={}, actual={}, ref={})",
                actual.name,
                stats.max_err,
                stats.cos_sim,
                stats.worst_idx,
                stats.worst_actual,
                stats.worst_ref,
            );
        }
    }

    let missing: Vec<&str> = expected_names.difference(&checked_names).copied().collect();
    ensure!(
        missing.is_empty(),
        "reference dump contains unchecked tensors not captured by runtime: {missing:?}"
    );

    if let Some(logits) = captured.iter().find(|t| t.name == "logits") {
        let (top1_agree, mean_kl) = logits_distribution_metrics(logits, &ref_tensors)?;
        println!(
            "logits quality     top-1 agreement {:.1}%, mean KL divergence {:.3e}",
            top1_agree * 100.0,
            mean_kl
        );
    }

    verify_greedy_continuation(&mut runtime, &meta)?;

    if let Some(depth) = speculate
        && depth > 0
    {
        drop(runtime);
        let spec_model = Model::open(spec)?;
        let spec_inv = spec_model.inventory();
        let spec_plan = HardwarePlanner::default().plan(&PlannerInput {
            device: &device,
            model: &config,
            weights: &spec_inv,
            host_ram_bytes: host_memory_bytes().unwrap_or(0),
            max_batch: 1,
            context_tokens: needed_ctx,
            vram_budget_bytes: None,
            max_resident_experts: max_vram_experts,
            speculation_depth: Some(depth),
            dflash_checkpoint: None,
        })?;
        let spec_rt = Qwen4Runtime::new(spec_model, &spec_plan, needed_ctx)?;
        let mut strat = strategy_for(&spec_plan, spec_rt);
        let expected_len = meta.greedy_next_tokens.len().max(8);
        let id = SequenceId(1);
        strat.register_sequence(GenerationRequest {
            id,
            prompt: meta.prompt_tokens.clone(),
            max_new_tokens: expected_len as u32,
            sampling: SamplingParams::greedy(),
            stop_tokens: Vec::new(),
        })?;
        let mut got = Vec::with_capacity(expected_len);
        let first = strat.step(&ScheduledBatch {
            prefill: vec![PrefillChunk {
                id,
                tokens: 0..meta.prompt_tokens.len(),
            }],
            decode: Vec::new(),
        })?;
        for (_, toks) in first.tokens {
            got.extend(toks);
        }
        while got.len() < expected_len {
            let step = strat.step(&ScheduledBatch {
                prefill: Vec::new(),
                decode: vec![id],
            })?;
            for (_, toks) in step.tokens {
                got.extend(toks);
            }
        }
        got.truncate(expected_len);
        if !meta.greedy_next_tokens.is_empty() {
            ensure!(
                got == meta.greedy_next_tokens,
                "speculative greedy mismatch!\n  expected: {:?}\n  got:      {:?}",
                meta.greedy_next_tokens,
                got
            );
        }
        let ss = strat.speculative_stats().unwrap_or_default();
        println!(
            "speculative greedy PASS ({} tokens exact match, depth={depth}, {:.2} accepted/step, {:.2} tok/step)",
            got.len(),
            ss.mean_accepted_per_step(),
            ss.mean_tokens_per_step()
        );
        strat.release_sequence(id);
    }

    println!("\nverification PASSED");
    Ok(())
}

/// Computes per-row top-1 argmax agreement and mean KL(ref || actual) across all rows of `logits`.
fn logits_distribution_metrics(
    actual: &ion_engine::CapturedTensor,
    reference: &SafetensorsFile,
) -> anyhow::Result<(f64, f64)> {
    let info = reference
        .tensors()
        .get(&actual.name)
        .context("missing logits in reference")?;
    let ref_bytes = reference.data(info);
    let ref_f32: Vec<f32> = match &info.dtype {
        Dtype::F32 => ref_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        Dtype::Bf16 => ion_engine::runtime::bf16_bytes_to_f32(ref_bytes),
        other => bail!("unsupported reference logits dtype {other:?}"),
    };
    let rows = actual.shape.first().copied().unwrap_or(1) as usize;
    let vocab = actual.shape.last().copied().unwrap_or(1) as usize;
    if rows == 0 || vocab == 0 {
        return Ok((1.0, 0.0));
    }

    let mut top1_hits = 0usize;
    let mut kl_sum = 0.0f64;
    for r in 0..rows {
        let a_row = &actual.data_f32[r * vocab..(r + 1) * vocab];
        let b_row = &ref_f32[r * vocab..(r + 1) * vocab];

        let argmax = |row: &[f32]| -> usize {
            row.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                })
                .0
        };
        if argmax(a_row) == argmax(b_row) {
            top1_hits += 1;
        }

        let log_softmax = |row: &[f32]| -> Vec<f64> {
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_e: f64 = row.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
            let lse = max_v + sum_e.ln();
            row.iter().map(|&v| (v as f64) - lse).collect()
        };
        let log_p = log_softmax(b_row);
        let log_q = log_softmax(a_row);
        let kl: f64 = log_p
            .iter()
            .zip(log_q.iter())
            .map(|(&lp, &lq)| {
                let p = lp.exp();
                if p > 0.0 { p * (lp - lq) } else { 0.0 }
            })
            .sum();
        kl_sum += kl.max(0.0);
    }
    Ok((top1_hits as f64 / rows as f64, kl_sum / rows as f64))
}

fn verify_tokenizer(model: &Model, meta: &ReferenceMeta) -> anyhow::Result<()> {
    let Some(prompt_text) = meta.prompt_text.as_deref() else {
        return Ok(());
    };
    let tok_path = model.dir.tokenizer_path();
    if !tok_path.is_file() {
        return Ok(());
    }
    let tokenizer = model.load_tokenizer()?;
    let encoded = tokenizer.encode(prompt_text);
    ensure!(
        encoded == meta.prompt_tokens,
        "tokenizer mismatch:\n  expected: {:?}\n  actual:   {:?}",
        meta.prompt_tokens,
        encoded
    );
    let roundtrip = tokenizer.decode(&encoded, false);
    ensure!(
        roundtrip == prompt_text,
        "tokenizer decode roundtrip mismatch: expected `{prompt_text}`, got `{roundtrip}`"
    );
    println!(
        "tokenizer          PASS ({} tokens, exact roundtrip)",
        encoded.len()
    );
    Ok(())
}

fn verify_greedy_continuation(
    runtime: &mut Qwen4Runtime,
    meta: &ReferenceMeta,
) -> anyhow::Result<()> {
    if meta.greedy_next_tokens.is_empty() {
        return Ok(());
    }
    let greedy = SamplingParams::greedy();
    let mut actual = Vec::with_capacity(meta.greedy_next_tokens.len());
    let mut tok = runtime.sample_next(&greedy)?;
    actual.push(tok);
    for _ in 1..meta.greedy_next_tokens.len() {
        tok = runtime.decode_one(tok, &greedy)?;
        actual.push(tok);
    }
    ensure!(
        actual == meta.greedy_next_tokens,
        "greedy continuation mismatch:\n  expected: {:?}\n  actual:   {:?}",
        meta.greedy_next_tokens,
        actual
    );
    println!(
        "greedy decode      PASS ({} tokens matched: {:?})",
        actual.len(),
        actual
    );
    Ok(())
}

struct CompareStats {
    max_err: f32,
    cos_sim: f32,
    worst_idx: usize,
    worst_actual: f32,
    worst_ref: f32,
}

fn compare_tensor(
    actual: &ion_engine::CapturedTensor,
    reference: &SafetensorsFile,
) -> anyhow::Result<CompareStats> {
    let info = reference.tensors().get(&actual.name).with_context(|| {
        format!(
            "missing `{}` in reference activations.safetensors",
            actual.name
        )
    })?;
    ensure!(
        info.shape == actual.shape,
        "shape mismatch on `{}`: reference {:?}, actual {:?}",
        actual.name,
        info.shape,
        actual.shape
    );
    let ref_bytes = reference.data(info);
    let ref_f32: Vec<f32> = match &info.dtype {
        Dtype::F32 => ref_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        Dtype::Bf16 => ion_engine::runtime::bf16_bytes_to_f32(ref_bytes),
        other => bail!(
            "unsupported reference dtype {:?} on `{}`",
            other,
            actual.name
        ),
    };
    ensure!(
        ref_f32.len() == actual.data_f32.len(),
        "element count mismatch on `{}`",
        actual.name
    );

    let mut max_err = 0.0f32;
    let mut worst_idx = 0usize;
    let mut worst_actual = 0.0f32;
    let mut worst_ref = 0.0f32;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (idx, (&a, &b)) in actual.data_f32.iter().zip(ref_f32.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            bail!(
                "non-finite value at index {idx} of `{}` (actual={a}, reference={b})",
                actual.name
            );
        }
        let err = (a - b).abs();
        if err > max_err {
            max_err = err;
            worst_idx = idx;
            worst_actual = a;
            worst_ref = b;
        }
        let af = f64::from(a);
        let bf = f64::from(b);
        dot += af * bf;
        norm_a += af * af;
        norm_b += bf * bf;
    }
    let denom = (norm_a * norm_b).sqrt();
    let cos_sim = if denom > 0.0 {
        (dot / denom) as f32
    } else if norm_a == 0.0 && norm_b == 0.0 {
        1.0
    } else {
        0.0
    };
    ensure!(
        cos_sim.is_finite(),
        "non-finite cosine similarity on `{}`",
        actual.name
    );
    Ok(CompareStats {
        max_err,
        cos_sim,
        worst_idx,
        worst_actual,
        worst_ref,
    })
}
