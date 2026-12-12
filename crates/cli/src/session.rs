use anyhow::Context as _;
use ion_engine::{
    AcceptancePolicy, DecodeStrategy, ExecutionPlan, HardwarePlanner, PlannerInput, Qwen4Runtime,
    RoutingPolicy, strategy_for, strategy_for_with_draft,
};
use ion_hal::{Context, DeviceProfile, Stream, host_memory_bytes};
use ion_kernels::autotune::{
    AutotuneCache, AutotuneEntry, ProblemKey, tune_bf16_gemv, tune_w3_compact_down,
};
use ion_model::{FfnSpec, Model, ModelConfig, ModelDir};

use crate::RuntimeArgs;

const BANDWIDTH_PROBE_BYTES: usize = 512 << 20;

pub struct Session {
    pub model: Model,
    pub device: DeviceProfile,
    pub plan: ExecutionPlan,
    pub context: Context,
    draft: Option<DraftCheckpoint>,
    routing_policy: RoutingPolicy,
    acceptance_policy: AcceptancePolicy,
    ple_preloaded: bool,
}

enum DraftCheckpoint {
    DFlash2 {
        dir: ModelDir,
        stochastic_proposals: bool,
    },
    Auxiliary(String),
}

impl DraftCheckpoint {
    fn resolve(spec: &str, stochastic_proposals: bool) -> anyhow::Result<Self> {
        let dir = ModelDir::resolve(spec)?;
        let config = dir.read_config()?;
        let is_dflash = config["architectures"].as_array().is_some_and(|names| {
            names
                .iter()
                .any(|name| name.as_str() == Some("DFlash2DraftModel"))
        });
        Ok(if is_dflash {
            Self::DFlash2 {
                dir,
                stochastic_proposals,
            }
        } else {
            anyhow::ensure!(
                !stochastic_proposals,
                "--dflash-stochastic-proposals requires a DFlash2 draft checkpoint"
            );
            Self::Auxiliary(spec.to_owned())
        })
    }
}

fn discover_sibling_dflash(spec: &str, config: &ModelConfig) -> Option<String> {
    if config.hidden_size != 2048
        || config.vocab_size != 248320
        || config.layers.len() != 40
        || config.hyper_branches != 4
    {
        return None;
    }
    let dir = ModelDir::resolve(spec).ok()?;
    let parent = dir.root().parent()?;
    let mut candidates: Vec<(bool, String, std::path::PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(parent).ok()?.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.starts_with("draft-") || !lower.contains("dflash") {
            continue;
        }
        let Ok(d_dir) = ModelDir::resolve(&path.to_string_lossy()) else {
            continue;
        };
        let Ok(cfg) = d_dir.read_config() else {
            continue;
        };
        let is_dflash = cfg["architectures"].as_array().is_some_and(|names| {
            names
                .iter()
                .any(|n| n.as_str() == Some("DFlash2DraftModel"))
        });
        if is_dflash {
            candidates.push((lower.contains("nvfp4"), lower, path));
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    candidates
        .into_iter()
        .next()
        .map(|(_, _, p)| p.to_string_lossy().into_owned())
}

impl Session {
    pub fn dflash_checkpoint(&self) -> Option<&std::path::Path> {
        match &self.draft {
            Some(DraftCheckpoint::DFlash2 { dir, .. }) => Some(dir.root()),
            _ => None,
        }
    }

    pub fn open(spec: &str, ordinal: usize, runtime: &RuntimeArgs) -> anyhow::Result<Self> {
        Self::open_inner(spec, ordinal, runtime, false)
    }

    pub fn open_with_bandwidth(
        spec: &str,
        ordinal: usize,
        runtime: &RuntimeArgs,
    ) -> anyhow::Result<Self> {
        Self::open_inner(spec, ordinal, runtime, true)
    }

    fn open_draft(
        &self,
        spec: &str,
        context_tokens: u64,
        max_batch: u32,
    ) -> anyhow::Result<Qwen4Runtime> {
        let draft_model =
            Model::open(spec).with_context(|| format!("opening draft model `{spec}`"))?;
        let inventory = draft_model.inventory();
        let draft_plan = HardwarePlanner::default().plan(&PlannerInput {
            device: &self.device,
            model: draft_model.architecture.config(),
            weights: &inventory,
            host_ram_bytes: host_memory_bytes().unwrap_or(0),
            max_batch: max_batch.max(1),
            context_tokens,
            vram_budget_bytes: None,
            max_resident_experts: None,
            speculation_depth: Some(0),
            dflash_checkpoint: None,
        })?;
        Ok(Qwen4Runtime::new(draft_model, &draft_plan, context_tokens)?)
    }

    pub fn into_strategy(
        self,
        context_tokens: u64,
        autotune: &AutotuneCache,
    ) -> anyhow::Result<(Context, Box<dyn DecodeStrategy>)> {
        let max_batch = self.plan.graph_buckets.last().copied().unwrap_or(1);
        let auxiliary = match &self.draft {
            Some(DraftCheckpoint::Auxiliary(spec)) if self.plan.speculation_depth > 0 => {
                Some(self.open_draft(spec, context_tokens, max_batch)?)
            }
            _ => None,
        };
        let mut runtime = Qwen4Runtime::new(self.model, &self.plan, context_tokens)?;
        runtime.configure_autotune(&self.device, autotune);
        runtime.set_routing_policy(self.routing_policy);
        runtime.set_acceptance_policy(self.acceptance_policy);
        runtime.set_ple_preloaded(self.ple_preloaded);
        let strategy = if let Some(draft) = auxiliary {
            strategy_for_with_draft(&self.plan, runtime, Some(draft))
        } else {
            if let Some(DraftCheckpoint::DFlash2 {
                dir,
                stochastic_proposals,
            }) = self.draft
            {
                runtime.enable_dflash_with_sampling(dir.root(), stochastic_proposals)?;
            }
            strategy_for(&self.plan, runtime)
        };
        Ok((self.context, strategy))
    }

    pub fn ensure_autotune(&self) -> (AutotuneCache, Vec<(&'static str, AutotuneEntry)>) {
        let mut cache = AutotuneCache::load_or_new(&self.device);
        let Ok(tune_stream) = Stream::new() else {
            return (cache, Vec::new());
        };
        let cfg = self.model.architecture.config();
        let h = cfg.hidden_size;
        let bh = cfg.hyper_branches.saturating_mul(h);
        let r = cfg.hyper_rank;
        let vocab = cfg.vocab_size.max(2);
        let shared_inter = cfg.layers.first().map_or(0, |l| match l.ffn {
            FfnSpec::Moe {
                shared_intermediate,
                ..
            } => shared_intermediate,
        });
        let format = self.plan.weight_format.name();

        let mut shapes: Vec<(&'static str, u32, u32)> = vec![
            ("lm_head", vocab, h),
            ("dense_4h_h", h * 4, h),
            ("dense_2h_h", h * 2, h),
            ("dense_h_2h", h, h * 2),
        ];
        if r > 0 && bh > 0 {
            shapes.push(("hc_down", r, bh));
            shapes.push(("hc_up", bh, r));
        }
        if shared_inter > 0 {
            shapes.push(("shared_gu", shared_inter * 2, h));
            shapes.push(("shared_down", h, shared_inter));
        }

        let mut report = Vec::new();
        let before = cache.entries.len();
        for (label, n, k) in shapes {
            let key = ProblemKey {
                m: 1,
                n,
                k,
                format: format.to_owned(),
            };
            if let Ok(entry) = tune_bf16_gemv(&self.device, &tune_stream, &mut cache, key) {
                report.push((label, entry));
            }
        }
        let tune_w3 = self.plan.speculation_depth > 0
            && cfg
                .iq_experts
                .iter()
                .flatten()
                .filter_map(|layer| layer.packed())
                .any(|layer| layer.w3_residual_verify && layer.down.is_neuron_split_v3());
        let w3_changed = tune_w3 && tune_w3_compact_down(&tune_stream, &mut cache).unwrap_or(false);
        if cache.entries.len() != before || w3_changed {
            let _ = cache.save();
        }
        (cache, report)
    }

    fn open_inner(
        spec: &str,
        ordinal: usize,
        runtime: &RuntimeArgs,
        measure_bandwidth: bool,
    ) -> anyhow::Result<Self> {
        let model = Model::open(spec).with_context(|| format!("opening model `{spec}`"))?;
        if runtime.preload_ple {
            let start = std::time::Instant::now();
            let mut bytes = 0_u64;
            for (name, _) in model.weights.iter() {
                if model.architecture.classify_tensor(name) == ion_model::WeightClass::Ple {
                    let (_, data) = model.weights.tensor(name).expect("indexed tensor");
                    for page in data.chunks(4096) {
                        std::hint::black_box(page[0]);
                    }
                    if let Some(last) = data.last() {
                        std::hint::black_box(*last);
                    }
                    bytes += data.len() as u64;
                }
            }
            if bytes > 0 {
                eprintln!(
                    "PLE preloaded      {:.2} GiB in {:.2} s",
                    bytes as f64 / 1073741824.0,
                    start.elapsed().as_secs_f64()
                );
            }
        }
        let context = Context::new(ordinal)?;
        let device = if measure_bandwidth {
            DeviceProfile::probe_with_bandwidth(&context, ordinal, BANDWIDTH_PROBE_BYTES)?
        } else {
            DeviceProfile::probe(&context, ordinal)?
        };
        let inventory = model.inventory();
        let explicit_draft = runtime
            .draft_model
            .as_deref()
            .filter(|_| runtime.speculate != Some(0));
        let auto_draft = if explicit_draft.is_none() && runtime.speculate != Some(0) {
            discover_sibling_dflash(spec, model.architecture.config())
        } else {
            None
        };
        let effective_draft = explicit_draft.or(auto_draft.as_deref());
        let draft = match explicit_draft {
            Some(dspec) => Some(
                DraftCheckpoint::resolve(dspec, runtime.dflash_stochastic_proposals)
                    .context("resolving draft model")?,
            ),
            None => auto_draft.as_deref().and_then(|dspec| {
                DraftCheckpoint::resolve(dspec, runtime.dflash_stochastic_proposals).ok()
            }),
        };
        let plan = HardwarePlanner::default().plan(&PlannerInput {
            device: &device,
            model: model.architecture.config(),
            weights: &inventory,
            host_ram_bytes: host_memory_bytes().unwrap_or(0),
            max_batch: runtime.max_batch,
            context_tokens: runtime.context,
            vram_budget_bytes: runtime.vram_budget_mib.map(|m| m.saturating_mul(1 << 20)),
            max_resident_experts: runtime.max_vram_experts,
            speculation_depth: runtime.speculate,
            dflash_checkpoint: effective_draft
                .filter(|_| matches!(draft, Some(DraftCheckpoint::DFlash2 { .. }))),
        })?;
        let routing_policy = if runtime.router_threshold > 0.0 {
            anyhow::ensure!(
                runtime.router_threshold.is_finite() && runtime.router_threshold < 1.0,
                "--router-threshold must be in [0.0, 1.0)"
            );
            RoutingPolicy::AdaptiveThreshold {
                threshold: runtime.router_threshold,
                min_experts: 4,
            }
        } else {
            RoutingPolicy::ExactTopK
        };
        let acceptance_policy = if runtime.spec_accept_threshold > 0.0 {
            anyhow::ensure!(
                runtime.spec_accept_threshold.is_finite() && runtime.spec_accept_threshold <= 1.0,
                "--spec-accept-threshold must be in [0.0, 1.0]"
            );
            AcceptancePolicy::TypicalRatio {
                ratio: runtime.spec_accept_threshold,
            }
        } else {
            AcceptancePolicy::Exact
        };
        Ok(Self {
            model,
            device,
            plan,
            context,
            draft,
            routing_policy,
            acceptance_policy,
            ple_preloaded: runtime.preload_ple,
        })
    }
}
