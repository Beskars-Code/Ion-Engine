use std::collections::{BTreeMap, btree_map::Entry};
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use clap::Parser;
use ion_engine::{EngineError, HardwarePlanner, PlannerInput, Qwen4Runtime};
use ion_hal::{Context, DeviceProfile, host_memory_bytes};
use ion_model::{FfnSpec, Model};
use serde::Deserialize;

#[derive(Parser)]
#[command(about = "Capture per-layer MoE calibration inputs and routing traces")]
struct Args {
    model: String,
    corpus: PathBuf,
    output: PathBuf,
    #[arg(long, default_value_t = 16384)]
    max_tokens: usize,
    #[arg(long, default_value_t = 512)]
    max_passage_tokens: usize,
    #[arg(
        long,
        conflicts_with = "lm_head_rms",
        help = "Write per-projection BF16 inputs to an output directory"
    )]
    dense: bool,
    #[arg(
        long,
        help = "Optional output path to save `[hidden]` FP32 `final_norm` channel RMS for `lm_head` quantization"
    )]
    lm_head_rms: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Passage {
    domain: String,
    text: String,
}

fn capture_dense(runtime: &mut Qwen4Runtime, chunks: &[Vec<u32>], output: &Path) -> Result<()> {
    std::fs::create_dir(output)?;
    let started = Instant::now();
    let mut files = BTreeMap::new();
    let mut total_tokens = 0;
    for (index, ids) in chunks.iter().enumerate() {
        runtime.reset()?;
        let mut io_error = None;
        let result = runtime.forward_capture_dense_inputs(ids, |name, raw| {
            let write = (|| -> std::io::Result<()> {
                let file = match files.entry(name.to_owned()) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        entry.insert(File::create_new(output.join(format!("{name}.bin")))?)
                    }
                };
                file.write_all(raw)
            })();
            write.map_err(|error| {
                io_error = Some(error);
                EngineError::Cancelled
            })
        });
        if let Some(error) = io_error {
            return Err(error.into());
        }
        result?;
        total_tokens += ids.len();
        if (index + 1) % 10 == 0 || index + 1 == chunks.len() {
            eprintln!(
                "Captured {}/{} dense passages in {:.1}s",
                index + 1,
                chunks.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    drop(files);
    std::fs::write(output.join("tokens.txt"), total_tokens.to_string())?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let passages: Vec<Passage> = serde_json::from_str(&std::fs::read_to_string(&args.corpus)?)?;
    ensure!(!passages.is_empty(), "empty corpus");

    let model = Model::open(&args.model)?;
    let tokenizer = model.load_tokenizer()?;
    let config = model.architecture.config().clone();
    let num_layers = config.layers.len();
    let hidden = config.hidden_size as usize;
    let FfnSpec::Moe { active_experts, .. } = config.layers[0].ffn;
    let topk = active_experts as usize;

    let mut chunks: Vec<Vec<u32>> = Vec::new();
    let mut total_tokens = 0usize;
    let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
    for p in &passages {
        if total_tokens >= args.max_tokens {
            break;
        }
        let mut ids = tokenizer.encode(&p.text);
        if ids.len() < 16 {
            continue;
        }
        let remain = args.max_tokens - total_tokens;
        let take = ids.len().min(args.max_passage_tokens).min(remain);
        ids.truncate(take);
        total_tokens += ids.len();
        let dom = p.domain.split('_').next().unwrap_or(&p.domain).to_owned();
        *domain_counts.entry(dom).or_default() += ids.len();
        chunks.push(ids);
    }
    ensure!(total_tokens >= 256, "too few tokens tokenized");
    eprintln!(
        "Tokenized {} passages into {} total calibration tokens: {:?}",
        chunks.len(),
        total_tokens,
        domain_counts
    );

    let plan_ctx = (args.max_passage_tokens as u64).max(512);
    let inventory = model.inventory();
    let context = Context::new(0)?;
    let device = DeviceProfile::probe(&context, 0)?;
    let plan = HardwarePlanner::default().plan(&PlannerInput {
        device: &device,
        model: &config,
        weights: &inventory,
        host_ram_bytes: host_memory_bytes().unwrap_or(0),
        max_batch: 1,
        context_tokens: plan_ctx,
        vram_budget_bytes: None,
        max_resident_experts: None,
        speculation_depth: Some(0),
        dflash_checkpoint: None,
    })?;
    let mut runtime = Qwen4Runtime::new(model, &plan, plan_ctx)?;
    if args.dense {
        return capture_dense(&mut runtime, &chunks, &args.output);
    }

    let x_layer_bytes = (total_tokens * hidden * 2) as u64;
    let ids_layer_bytes = (total_tokens * topk * 4) as u64;
    let w_layer_bytes = (total_tokens * topk * 4) as u64;
    let layer_stride = x_layer_bytes + ids_layer_bytes + w_layer_bytes;
    let header_bytes = 32u64;
    let total_file_bytes = header_bytes + layer_stride * num_layers as u64;

    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&args.output)
        .with_context(|| format!("create {}", args.output.display()))?;
    file.set_len(total_file_bytes)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(b"IONCAL01")?;
    file.write_all(&(num_layers as u32).to_le_bytes())?;
    file.write_all(&(total_tokens as u32).to_le_bytes())?;
    file.write_all(&(hidden as u32).to_le_bytes())?;
    file.write_all(&(topk as u32).to_le_bytes())?;
    file.write_all(&0u32.to_le_bytes())?;
    file.write_all(&0u32.to_le_bytes())?;

    let t0 = Instant::now();
    let mut cursor = 0usize;
    let mut fn_sq_sum = vec![0.0f64; hidden];
    let mut fn_tokens = 0usize;
    for (ci, ids) in chunks.iter().enumerate() {
        runtime.reset()?;
        let base_tok = cursor;
        let mut chunk_tok_off = vec![0usize; num_layers];
        let mut io_err: Option<std::io::Error> = None;
        runtime.forward_capture_moe_inputs(ids, |layer_idx, x_raw, ids_raw, w_raw| {
            if io_err.is_some() {
                return Ok(());
            }
            if layer_idx == num_layers {
                let sub_tok = x_raw.len() / (hidden * 2);
                fn_tokens += sub_tok;
                for row in x_raw.chunks_exact(hidden * 2) {
                    for (j, pair) in row.chunks_exact(2).enumerate() {
                        let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
                        let v = f64::from(f32::from_bits(bits));
                        fn_sq_sum[j] += v * v;
                    }
                }
                return Ok(());
            }
            let sub_tok = x_raw.len() / (hidden * 2);
            let tok_pos = base_tok + chunk_tok_off[layer_idx];
            chunk_tok_off[layer_idx] += sub_tok;
            let layer_base = header_bytes + layer_idx as u64 * layer_stride;
            let res = (|| -> std::io::Result<()> {
                file.seek(SeekFrom::Start(layer_base + (tok_pos * hidden * 2) as u64))?;
                file.write_all(x_raw)?;
                file.seek(SeekFrom::Start(
                    layer_base + x_layer_bytes + (tok_pos * topk * 4) as u64,
                ))?;
                file.write_all(ids_raw)?;
                file.seek(SeekFrom::Start(
                    layer_base + x_layer_bytes + ids_layer_bytes + (tok_pos * topk * 4) as u64,
                ))?;
                file.write_all(w_raw)?;
                Ok(())
            })();
            if let Err(e) = res {
                io_err = Some(e);
            }
            Ok(())
        })?;
        if let Some(e) = io_err {
            return Err(e.into());
        }
        cursor += ids.len();
        if (ci + 1) % 10 == 0 || ci + 1 == chunks.len() {
            eprintln!(
                "Captured {}/{} passages ({}/{} tokens) in {:.1}s",
                ci + 1,
                chunks.len(),
                cursor,
                total_tokens,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    file.flush()?;
    if let Some(rms_path) = &args.lm_head_rms {
        let denom = (fn_tokens.max(1)) as f64;
        let mut out_bytes = Vec::with_capacity(hidden * 4);
        for &s in &fn_sq_sum {
            let rms = (s / denom).sqrt() as f32;
            out_bytes.extend_from_slice(&rms.to_le_bytes());
        }
        std::fs::write(rms_path, &out_bytes)
            .with_context(|| format!("write {}", rms_path.display()))?;
        eprintln!(
            "Saved {} ({} tokens final_norm RMS)",
            rms_path.display(),
            fn_tokens
        );
    }
    eprintln!(
        "Saved {} ({:.2} GiB) in {:.1}s",
        args.output.display(),
        total_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
