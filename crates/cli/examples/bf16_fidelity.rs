use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader};
use std::ops::Range;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use clap::{Parser, ValueEnum};
use ion_engine::{
    HardwarePlanner, KvPrecision, PlannerInput, Qwen4Runtime, RoutingPolicy, SamplingParams,
};
use ion_hal::{Context, DeviceProfile, host_memory_bytes};
use ion_model::Model;
use serde::{Deserialize, Serialize};

#[path = "bf16_fidelity/weights.rs"]
mod weights;

#[derive(Clone, Copy, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
enum Precision {
    DenseBf16Activations,
    RoutedBf16Activations,
    Bf16Hyperconnections,
    Fp8Kv,
    Bf16Kv,
    Bf16Head,
    Bf16DenseWeights,
    Bf16ExpertWeights,
}

impl Precision {
    fn set_activation_override(self, runtime: &mut Qwen4Runtime, bf16: bool) -> Result<()> {
        match self {
            Self::DenseBf16Activations => runtime.set_dense_verify_bf16_activations(bf16)?,
            Self::RoutedBf16Activations => runtime.set_routed_verify_bf16_activations(bf16)?,
            _ => {}
        }
        Ok(())
    }
}

#[derive(Parser)]
#[command(about = "Compare native Ion next-token choices with a fixed BF16 teacher")]
struct Args {
    model: String,
    input: String,
    #[arg(long, default_value_t = 32)]
    chunk_rows: usize,
    #[arg(long, default_value_t = 0.0)]
    router_threshold: f32,
    #[arg(long)]
    max_vram_experts: Option<u64>,
    #[arg(long)]
    context: Option<u64>,
    #[arg(long, conflicts_with = "decode_check")]
    decode: bool,
    #[arg(long)]
    decode_check: bool,
    #[arg(long, value_name = "DRAFT_MODEL", conflicts_with_all = ["decode", "decode_check", "chunk_rows"])]
    tree_verify: Option<String>,
    #[arg(long, value_enum)]
    precision: Option<Precision>,
    #[arg(long, value_name = "SAFETENSORS", requires = "precision")]
    bf16_weights: Vec<PathBuf>,
    #[arg(long, value_name = "START..END", value_parser = weights::parse_layers, requires = "bf16_weights")]
    expert_layers: Option<Range<usize>>,
    #[arg(long)]
    fail_fast: bool,
}

#[derive(Deserialize)]
struct Suite {
    slice: String,
    source: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    tokens: Vec<u32>,
    rows: Vec<TeacherRow>,
}

#[derive(Deserialize)]
struct TeacherRow {
    position: usize,
    ids: Vec<u32>,
    logprobs: Vec<f64>,
    leftover: f64,
}

#[derive(Clone, Default, Serialize)]
struct Scores {
    rows: usize,
    same_top1: usize,
    distribution_rows: usize,
    target_rows: usize,
    grouped_kl_total_nats: f64,
    candidate_nll_total_nats: f64,
    reference_nll_total_nats: f64,
}

impl Scores {
    fn add(&mut self, other: &Self) {
        self.rows += other.rows;
        self.same_top1 += other.same_top1;
        self.distribution_rows += other.distribution_rows;
        self.target_rows += other.target_rows;
        self.grouped_kl_total_nats += other.grouped_kl_total_nats;
        self.candidate_nll_total_nats += other.candidate_nll_total_nats;
        self.reference_nll_total_nats += other.reference_nll_total_nats;
    }

    fn report(&self) -> serde_json::Value {
        let (candidate_ppl, reference_ppl, ppl_ratio) = if self.target_rows > 0 {
            let native = self.candidate_nll_total_nats / self.target_rows as f64;
            let reference = self.reference_nll_total_nats / self.target_rows as f64;
            (
                Some(native.exp()),
                Some(reference.exp()),
                Some((native - reference).exp()),
            )
        } else {
            (None, None, None)
        };
        let grouped_kl = (self.distribution_rows > 0)
            .then(|| self.grouped_kl_total_nats / self.distribution_rows as f64);
        serde_json::json!({
            "top1_agreement": self.same_top1 as f64 / self.rows as f64,
            "mean_grouped_kl_nats": grouped_kl,
            "reference_ppl": reference_ppl,
            "candidate_ppl": candidate_ppl,
            "ppl_ratio": ppl_ratio,
            "totals": self,
        })
    }
}

fn score_row(
    logits: &[f32],
    teacher: &TeacherRow,
    target: u32,
    scores: &mut Scores,
) -> Result<u32> {
    let mut max = f32::NEG_INFINITY;
    let mut best = 0_u32;
    for (index, &logit) in logits.iter().enumerate() {
        ensure!(
            logit.is_finite(),
            "nonfinite native logit at vocab id {index}"
        );
        if logit > max {
            max = logit;
            best = index as u32;
        }
    }
    let max = f64::from(max);
    let normalizer = logits
        .iter()
        .map(|&x| (f64::from(x) - max).exp())
        .sum::<f64>();
    let log_z = max + normalizer.ln();
    let mut native_known_mass = 0.0;
    let mut grouped_kl = 0.0;
    for (&id, &teacher_lp) in teacher.ids.iter().zip(&teacher.logprobs) {
        let native_lp = f64::from(logits[id as usize]) - log_z;
        native_known_mass += native_lp.exp();
        grouped_kl += teacher_lp.exp() * (teacher_lp - native_lp);
        if id == target {
            scores.target_rows += 1;
            scores.candidate_nll_total_nats -= native_lp;
            scores.reference_nll_total_nats -= teacher_lp;
        }
    }
    if teacher.leftover > 0.0 {
        let native_leftover = (1.0 - native_known_mass).max(1e-300);
        grouped_kl += teacher.leftover * (teacher.leftover.ln() - native_leftover.ln());
    }
    scores.rows += 1;
    scores.distribution_rows += 1;
    scores.same_top1 += usize::from(teacher.ids[0] == best);
    scores.grouped_kl_total_nats += grouped_kl;
    Ok(best)
}

fn validate_case(case: &Case, vocab: u32) -> Result<()> {
    ensure!(!case.rows.is_empty(), "empty scored rows");
    for row in &case.rows {
        ensure!(
            row.position < case.tokens.len().saturating_sub(1),
            "row target out of bounds"
        );
        ensure!(
            !row.ids.is_empty() && row.ids.len() == row.logprobs.len(),
            "invalid teacher row"
        );
        ensure!(
            row.ids.iter().all(|&id| id < vocab),
            "teacher vocabulary differs"
        );
        ensure!(
            row.logprobs.iter().all(|x| x.is_finite()) && (0.0..=1.0).contains(&row.leftover),
            "invalid teacher probabilities"
        );
    }
    ensure!(
        case.rows
            .windows(2)
            .all(|pair| pair[0].position < pair[1].position),
        "out-of-order teacher rows"
    );
    Ok(())
}

fn run_case(
    runtime: &mut Qwen4Runtime,
    case: &Case,
    chunk_rows: usize,
    tree_verify: bool,
    precision: Option<Precision>,
) -> Result<(Scores, Vec<u32>)> {
    let vocab = runtime.vocab_size() as usize;
    let first = case.rows[0].position;
    runtime.reset()?;
    runtime.forward_tokens(&case.tokens[..first])?;
    if let Some(precision) = precision {
        precision.set_activation_override(runtime, true)?;
    }
    let mut position = first;
    let mut rows = case.rows.iter().peekable();
    let mut scores = Scores::default();
    let mut top_tokens = Vec::with_capacity(case.rows.len());
    while let Some(row) = rows.peek() {
        if row.position > position {
            if let Some(precision) = precision {
                precision.set_activation_override(runtime, false)?;
            }
            runtime.forward_tokens(&case.tokens[position..row.position])?;
            position = row.position;
            if let Some(precision) = precision {
                precision.set_activation_override(runtime, true)?;
            }
        }
        let end = if tree_verify {
            position
                + rows
                    .clone()
                    .take(chunk_rows)
                    .zip(position..)
                    .take_while(|(row, position)| row.position == *position)
                    .count()
        } else {
            (position + chunk_rows).min(case.tokens.len() - 1)
        };
        let tokens = &case.tokens[position..end];
        let logits = if tree_verify {
            runtime.forward_tree_with_capture(tokens)?
        } else {
            runtime
                .forward_with_capture(tokens)?
                .into_iter()
                .find(|tensor| tensor.name == "logits")
                .context("missing native logits")?
        };
        ensure!(
            logits.data_f32.len() == (end - position) * vocab,
            "unexpected native logits shape"
        );
        while let Some(row) = rows.next_if(|row| row.position < end) {
            let offset = (row.position - position) * vocab;
            top_tokens.push(score_row(
                &logits.data_f32[offset..offset + vocab],
                row,
                case.tokens[row.position + 1],
                &mut scores,
            )?);
        }
        position = end;
    }
    if let Some(precision) = precision {
        precision.set_activation_override(runtime, false)?;
    }
    Ok((scores, top_tokens))
}

fn decode_tokens(runtime: &mut Qwen4Runtime, case: &Case) -> Result<Vec<u32>> {
    runtime.reset()?;
    let start = case.rows[0].position;
    runtime.forward_tokens(&case.tokens[..start])?;
    let greedy = SamplingParams::greedy();
    let mut position = start;
    let mut top_tokens = Vec::with_capacity(case.rows.len());
    for row in &case.rows {
        while position < row.position {
            runtime.decode_one(case.tokens[position], &greedy)?;
            position += 1;
        }
        top_tokens.push(runtime.decode_one(case.tokens[position], &greedy)?);
        position += 1;
    }
    Ok(top_tokens)
}

fn decode_scores(case: &Case, top_tokens: &[u32]) -> Scores {
    let same_top1 = case
        .rows
        .iter()
        .zip(top_tokens)
        .filter(|(row, token)| row.ids[0] == **token)
        .count();
    Scores {
        rows: top_tokens.len(),
        same_top1,
        ..Scores::default()
    }
}

fn check_decode(
    runtime: &mut Qwen4Runtime,
    case: &Case,
    captured: &[u32],
) -> Result<serde_json::Value> {
    let decoded = decode_tokens(runtime, case)?;
    let agrees_with_capture = captured
        .iter()
        .zip(&decoded)
        .filter(|(capture, decode)| capture == decode)
        .count();
    Ok(serde_json::json!({
        "case": case.id,
        "rows": case.rows.len(),
        "agrees_with_capture": agrees_with_capture,
        "agrees_with_bf16": decode_scores(case, &decoded).same_top1,
    }))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let tree_verify = args.tree_verify.is_some();
    let chunk_rows = if tree_verify { 8 } else { args.chunk_rows };
    let suite: Suite = serde_json::from_reader(BufReader::new(File::open(&args.input)?))?;
    let needed_ctx = suite
        .cases
        .iter()
        .map(|case| case.tokens.len() as u64)
        .max()
        .context("empty suite")?;
    let plan_ctx = args.context.unwrap_or(needed_ctx.max(512));
    ensure!(
        (1..=64).contains(&args.chunk_rows) && (0.0..=1.0).contains(&args.router_threshold),
        "invalid chunk size or threshold"
    );
    ensure!(plan_ctx >= needed_ctx, "plan context below longest case");

    let model = weights::apply_override(
        Model::open(&args.model)?,
        args.precision,
        &args.bf16_weights,
        args.expert_layers.clone(),
    )?;
    let config = model.architecture.config().clone();
    match args.precision {
        Some(Precision::DenseBf16Activations) => ensure!(
            tree_verify && config.dense_fp4_residual_m8,
            "dense BF16 activation override requires tree verify and a dense residual FP4 checkpoint"
        ),
        Some(Precision::RoutedBf16Activations) => ensure!(
            tree_verify && config.w3_routed_residual_verify() == Some(true),
            "routed BF16 activation override requires tree verify and a routed residual FP4 checkpoint"
        ),
        _ => {}
    }
    for case in &suite.cases {
        validate_case(case, config.vocab_size).with_context(|| case.id.clone())?;
    }
    let inventory = model.inventory();
    let context = Context::new(0)?;
    let device = DeviceProfile::probe(&context, 0)?;
    let input = PlannerInput {
        device: &device,
        model: &config,
        weights: &inventory,
        host_ram_bytes: host_memory_bytes().unwrap_or(0),
        max_batch: 1,
        context_tokens: plan_ctx,
        vram_budget_bytes: None,
        max_resident_experts: args.max_vram_experts,
        speculation_depth: Some(if tree_verify { 7 } else { 0 }),
        dflash_checkpoint: args.tree_verify.as_deref(),
    };
    let kv_precision = match args.precision {
        Some(Precision::Fp8Kv) => Some(KvPrecision::Fp8),
        Some(Precision::Bf16Kv) => Some(KvPrecision::Bf16),
        _ => None,
    };
    let plan = HardwarePlanner::default().plan_with_precision(
        &input,
        kv_precision,
        matches!(args.precision, Some(Precision::Bf16Hyperconnections)),
    )?;
    eprintln!(
        "Loading {} at context {} with {}/{} experts in VRAM",
        args.model, plan_ctx, plan.experts.resident_experts, plan.experts.total_experts
    );
    let mut runtime = Qwen4Runtime::new(model, &plan, plan_ctx)?;
    if args.router_threshold > 0.0 {
        runtime.set_routing_policy(RoutingPolicy::AdaptiveThreshold {
            min_experts: 4,
            threshold: args.router_threshold,
        });
    }

    let mut total = Scores::default();
    let mut groups: BTreeMap<String, Scores> = BTreeMap::new();
    let mut reports = Vec::new();
    let mut decode_check = None;
    let planned_rows: usize = suite.cases.iter().map(|case| case.rows.len()).sum();
    let allowed_misses = planned_rows / 100;
    let start = Instant::now();
    for case in &suite.cases {
        let (scores, top_tokens) = if args.decode {
            let tokens = decode_tokens(&mut runtime, case).with_context(|| case.id.clone())?;
            (decode_scores(case, &tokens), tokens)
        } else {
            run_case(&mut runtime, case, chunk_rows, tree_verify, args.precision)
                .with_context(|| case.id.clone())?
        };
        eprintln!(
            "{}: {}/{} top-1 agreements, {} input IDs",
            case.id,
            scores.same_top1,
            scores.rows,
            case.tokens.len()
        );
        total.add(&scores);
        let category = case.id.split('-').next().context("missing category")?;
        groups.entry(category.to_owned()).or_default().add(&scores);
        reports.push(serde_json::json!({"id": case.id, "tokens": case.tokens.len(), "scores": scores.report()}));
        if args.decode_check && decode_check.is_none() {
            decode_check = Some(check_decode(&mut runtime, case, &top_tokens)?);
        }
        if args.fail_fast && total.rows - total.same_top1 > allowed_misses {
            break;
        }
    }
    let groups: BTreeMap<_, _> = groups
        .into_iter()
        .map(|(name, scores)| (name, scores.report()))
        .collect();
    let result = serde_json::json!({
        "model": args.model,
        "slice": suite.slice,
        "source": suite.source,
        "mode": if tree_verify { "native teacher-forced 16-row tree verify with logit capture" } else if args.decode { "native teacher-forced single-token decode, undrafted" } else { "native teacher-forced forward with logit capture, undrafted" },
        "plan_context": plan_ctx,
        "chunk_rows": chunk_rows,
        "tree_draft_model": args.tree_verify,
        "router_threshold": args.router_threshold,
        "resident_experts": plan.experts.resident_experts,
        "kv_precision": format!("{:?}", plan.kv_precision),
        "precision_override": args.precision,
        "bf16_weights": args.bf16_weights,
        "expert_layers": args.expert_layers,
        "elapsed_seconds": start.elapsed().as_secs_f64(),
        "decode_check": decode_check,
        "gate_99": {
            "planned_positions": planned_rows,
            "evaluated_positions": total.rows,
            "allowed_misses": allowed_misses,
            "best_possible_agreement": 1.0 - (total.rows - total.same_top1) as f64 / planned_rows as f64,
            "passed": total.rows == planned_rows && total.rows - total.same_top1 <= allowed_misses,
        },
        "overall": total.report(),
        "by_category": groups,
        "cases": reports,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &result)?;
    println!();
    Ok(())
}
