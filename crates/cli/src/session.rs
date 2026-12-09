//! Shared setup for commands that run a model: resolve and map the
//! checkpoint, probe the GPU, and plan the model onto it.

use anyhow::Context as _;
use ion_engine::{
    AcceptancePolicy, DecodeStrategy, ExecutionPlan, HardwarePlanner, PlannerInput, Qwen4Runtime,
    RoutingPolicy, strategy_for, strategy_for_with_draft,
};
use ion_hal::{Context, DeviceProfile, Stream, host_memory_bytes};
use ion_kernels::autotune::{AutotuneCache, AutotuneEntry, ProblemKey, tune_bf16_gemv};
use ion_model::{FfnSpec, Model, ModelDir};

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

impl Session {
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

    /// Opens an optional auxiliary smaller draft checkpoint on the active CUDA
    /// context for speculative decoding (M5).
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

    /// Loads or populates per-GPU NVRTC BF16 GEMV autotune winners for every key
    /// decode shape in the model (shared by `ion bench` and `ion serve`).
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
        if cache.entries.len() != before {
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
                    // PLE rows are selected by hash. Touching only the first byte of
                    // each page keeps those random reads off the initial decode path.
                    for page in data.chunks(4096) {
                        std::hint::black_box(page[0]);
                    }
                    if let Some(last) = data.last() {
                        std::hint::black_box(*last);
                    }
                    bytes += data.len() as u64;
                }
            }
            eprintln!(
                "PLE preloaded      {:.2} GiB in {:.2} s",
                bytes as f64 / 1073741824.0,
                start.elapsed().as_secs_f64()
            );
        }
        let context = Context::new(ordinal)?;
        let device = if measure_bandwidth {
            DeviceProfile::probe_with_bandwidth(&context, ordinal, BANDWIDTH_PROBE_BYTES)?
        } else {
            DeviceProfile::probe(&context, ordinal)?
        };
        let inventory = model.inventory();
        let draft = runtime
            .draft_model
            .as_deref()
            .filter(|_| runtime.speculate != Some(0))
            .map(|spec| DraftCheckpoint::resolve(spec, runtime.dflash_stochastic_proposals))
            .transpose()
            .context("resolving draft model")?;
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
            dflash_checkpoint: runtime
                .draft_model
                .as_deref()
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
        })
    }
}
