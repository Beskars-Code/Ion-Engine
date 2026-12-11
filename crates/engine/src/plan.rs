//! Maps a probed GPU and a checkpoint to a concrete execution plan.
//!
//! Discrete GPUs are capacity-bound: dense weights and as many routed experts
//! as fit go to VRAM, the rest of the experts to pinned host RAM, and the PLE
//! table stays memory-mapped on the host. Unified-memory machines are
//! bandwidth-bound: everything lives in the one coherent pool.

use ion_hal::{DeviceProfile, MemoryKind};
use ion_kernels::linear::{WeightFormat, backend_for};
use ion_model::arch::RoutedLayerFormat;
use ion_model::{ModelConfig, WeightClass, WeightInventory};

use crate::error::{EngineError, Result};
use crate::runtime::EXPERT_SLOT_ALIGNMENT;
use crate::runtime::state::{KvResidency, StateMemoryLayout, config_supports_compressed_indexer};

const GIB: u64 = 1 << 30;
/// Maximum speculative draft tokens per step (`MAX_VERIFY_TOKENS - 1`), shared
/// across planning, rollback ring sizing, and drafting (F1 + F12).
pub const MAX_SPECULATION_DEPTH: u32 = 63;

pub struct PlannerInput<'a> {
    pub device: &'a DeviceProfile,
    pub model: &'a ModelConfig,
    pub weights: &'a WeightInventory,
    pub host_ram_bytes: u64,
    pub max_batch: u32,
    /// Context length to reserve KV pages for, per sequence.
    pub context_tokens: u64,
    /// Optional cap on usable VRAM (e.g. leaving headroom on Windows WDDM).
    pub vram_budget_bytes: Option<u64>,
    /// Optional cap on routed experts placed in VRAM (the remainder offload to pinned host RAM).
    pub max_resident_experts: Option<u64>,
    /// Optional explicit speculative draft depth (`Some(0)` forces standard decode;
    /// `None` auto-enables MTP speculation on unified-memory machines when MTP weights exist).
    pub speculation_depth: Option<u32>,
    /// Local directory or cached hub ID of the DFlash2 draft checkpoint.
    pub dflash_checkpoint: Option<&'a str>,
}

/// Where a class of weights is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    Vram,
    PinnedHost,
    /// Memory-mapped from the checkpoint file; rows are gathered on demand.
    HostMmap,
    Unified,
    NotLoaded,
}

#[derive(Clone, Debug)]
pub struct Placement {
    pub class: WeightClass,
    pub pool: Pool,
    pub bytes: u64,
}

/// How routed experts split between VRAM and host RAM.
#[derive(Clone, Debug)]
pub struct ExpertTiering {
    pub total_experts: u64,
    pub resident_experts: u64,
    pub resident_bytes: u64,
    pub offloaded_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    Bf16,
    Fp8,
    Nvfp4,
}

impl KvPrecision {
    pub fn bytes_per_element(self) -> f64 {
        match self {
            Self::Bf16 => 2.0,
            Self::Fp8 => 1.0,
            // 4-bit values plus one FP8 scale per 16.
            Self::Nvfp4 => 0.5625,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExecutionPlan {
    pub weight_format: WeightFormat,
    /// Store selected NVFP4 target projections in the 16-row DFlash verification layout.
    pub(crate) tile_nvfp4: bool,
    /// Quantize BF16 `[256, 8192]` / `[8192, 256]` HyperConnections weights to FP8 Block-128
    /// at load time, halving HyperConn bandwidth (671 -> 335 MB/step) and freeing ~324 MiB VRAM.
    pub(crate) fp8_hyperconn: bool,
    /// Exact VRAM bytes saved in `WeightClass::Dense` by `fp8_hyperconn`.
    pub(crate) fp8_hc_saved_bytes: u64,
    pub iq_decode_activations: Option<&'static str>,
    pub split_fp8_routed_layers: usize,
    pub placements: Vec<Placement>,
    pub experts: ExpertTiering,
    pub kv_precision: KvPrecision,
    pub kv_residency: KvResidency,
    pub kv_cache_bytes: u64,
    pub kv_host_pinned_bytes: u64,
    pub compressed_indexer: bool,
    pub recurrent_state_bytes: u64,
    /// Batch sizes with a captured CUDA Graph; other sizes pad up.
    pub graph_buckets: Vec<u32>,
    /// Draft tokens per step; 0 runs standard decode.
    pub speculation_depth: u32,
    pub dflash_bytes: u64,
    pub dflash_pinned_bytes: u64,
    pub vram_bytes_planned: u64,
}

impl ExecutionPlan {
    pub fn weight_description(&self) -> String {
        let base = self.weight_format.name();
        let mut description = match self.iq_decode_activations {
            Some("W3A16") => format!("{base} + W3 E2M1 routed experts (BF16 activations)"),
            Some("W3A4r") => format!(
                "{base} + W3 E2M1 routed experts (residual FP4 verification when supported)"
            ),
            Some("W2/W3A16") => {
                format!("{base} + mixed W2/W3 E2M1 routed experts (BF16 activations)")
            }
            Some("W2/W3A4r") => format!(
                "{base} + mixed W2/W3 E2M1 routed experts (residual FP4 verification when supported)"
            ),
            Some(activation) => {
                format!("{base} + mixed IQ routed experts ({activation} decode activations)")
            }
            None => base.to_owned(),
        };
        if self.split_fp8_routed_layers > 0 {
            description.push_str(&format!(
                " + split FP8 routed experts in {} layers",
                self.split_fp8_routed_layers
            ));
        }
        description
    }
}

pub struct HardwarePlanner {
    /// VRAM held back for activations, cuBLASLt workspace, and the driver.
    pub activation_reserve_bytes: u64,
}

impl Default for HardwarePlanner {
    fn default() -> Self {
        Self {
            activation_reserve_bytes: 3 * GIB / 2,
        }
    }
}

impl HardwarePlanner {
    pub fn plan(&self, input: &PlannerInput) -> Result<ExecutionPlan> {
        let device = input.device;
        let format = input.model.checkpoint_format;
        if !backend_for(format).supports(device) {
            return Err(EngineError::UnsupportedFormat {
                format: format.name(),
                sm: device.sm.to_string(),
            });
        }

        let kv_precision = if format == WeightFormat::Nvfp4 && device.sm.has_fp4_tensor_cores() {
            KvPrecision::Nvfp4
        } else if format == WeightFormat::Fp8Block128 && device.sm.has_fp8_tensor_cores() {
            KvPrecision::Fp8
        } else {
            KvPrecision::Bf16
        };
        let weights = input.weights;
        let routed = weights.bytes_of(WeightClass::RoutedExpert);
        let total_experts: u64 = input
            .model
            .layers
            .iter()
            .map(|layer| match layer.ffn {
                ion_model::FfnSpec::Moe { routed_experts, .. } => u64::from(routed_experts),
            })
            .sum();

        let mtp_bytes = weights.bytes_of(WeightClass::Mtp);
        let speculation_depth = if input.dflash_checkpoint.is_some() {
            input.speculation_depth.unwrap_or(7).min(7)
        } else {
            let auto_depth = if device.memory == MemoryKind::UnifiedCoherent && mtp_bytes > 0 {
                input.model.mtp_depth.min(4)
            } else {
                0
            };
            input
                .speculation_depth
                .unwrap_or(auto_depth)
                .min(MAX_SPECULATION_DEPTH)
        };
        let load_mtp = speculation_depth > 0 && input.dflash_checkpoint.is_none() && mtp_bytes > 0;
        let include_mtp_kv_pool = load_mtp && weights.has_official_mtp;
        let compressed_indexer =
            weights.has_official_qsa_indexer && config_supports_compressed_indexer(input.model);
        let state_mem = StateMemoryLayout::compute(
            input.model,
            input.max_batch as usize,
            input.context_tokens,
            kv_precision,
            speculation_depth,
            include_mtp_kv_pool,
            input.dflash_checkpoint.is_some(),
            compressed_indexer,
        );
        let unified_mem = device.memory == MemoryKind::UnifiedCoherent;
        let recurrent_state_bytes = state_mem.vram_recurrent_bytes(unified_mem);
        let host_snapshot_bytes = state_mem.host_snapshot_bytes(unified_mem);
        let (dflash_bytes, dflash_pinned_bytes) = if let Some(path) =
            input.dflash_checkpoint.filter(|_| speculation_depth > 0)
        {
            let context = input.context_tokens.min(input.model.max_context).max(1) as usize;
            let slots = state_mem.max_batch + state_mem.snapshot_count;
            let (device_bytes, pinned_bytes) = crate::runtime::dflash_memory(path, context, slots)?;
            let tap_tokens = state_mem.max_batch.max(512).min(context) as u64;
            let tap_bytes = tap_tokens * 5 * u64::from(input.model.hidden_size) * 2;
            (device_bytes + tap_bytes, pinned_bytes)
        } else {
            (0, 0)
        };

        let fp8_hyperconn = device.sm.has_fp8_tensor_cores()
            && format != WeightFormat::Bf16
            && weights.bf16_hyperconn_bytes > 0;
        let fp8_hc_tensors = weights.bf16_hyperconn_bytes / (256 * 8192 * 2);
        let fp8_hc_saved_bytes = if fp8_hyperconn {
            weights
                .bf16_hyperconn_bytes
                .saturating_div(2)
                .saturating_sub(fp8_hc_tensors * 512)
        } else {
            0
        };
        // `Fp8Blockwise` shares `DequantGemm` with `Nvfp4Gemv`, so no extra 32 MiB workspace is needed.
        let fp8_dequant_extra = if fp8_hyperconn
            && !matches!(format, WeightFormat::Fp8Block128 | WeightFormat::Nvfp4)
        {
            32 << 20
        } else {
            0
        };
        let dense_bytes_planned = weights
            .bytes_of(WeightClass::Dense)
            .saturating_sub(fp8_hc_saved_bytes);

        let dense_residual_bytes = if input.model.dense_fp4_residual_m8 {
            ion_kernels::linear::DENSE_RESIDUAL_WORKSPACE_BYTES as u64
        } else {
            0
        } + fp8_dequant_extra;
        let mut placements = Vec::new();
        let mut place = |class, pool| {
            let bytes = if class == WeightClass::Dense {
                dense_bytes_planned
            } else {
                weights.bytes_of(class)
            };
            placements.push(Placement { class, pool, bytes })
        };
        // Vision/unused weights are never loaded; MTP loads only when speculation is active.
        if !load_mtp {
            place(WeightClass::Mtp, Pool::NotLoaded);
        }
        place(WeightClass::Unused, Pool::NotLoaded);

        let plan = |mut placements: Vec<Placement>,
                    experts,
                    kv_residency: KvResidency,
                    kv_cache_bytes: u64,
                    kv_host_pinned_bytes: u64,
                    vram_bytes_planned: u64| {
            placements.sort_by_key(|placement| placement.class);
            ExecutionPlan {
                weight_format: format,
                tile_nvfp4: device.memory == MemoryKind::Discrete
                    && format == WeightFormat::Nvfp4
                    && input.model.architecture == "Qwen4Moe"
                    && input.dflash_checkpoint.is_some()
                    && speculation_depth == 7
                    && input.max_batch == 1,
                fp8_hyperconn,
                fp8_hc_saved_bytes,
                iq_decode_activations: input.model.iq_experts.as_ref().and_then(|layers| {
                    let packed = || layers.iter().filter_map(|f| f.packed());
                    let any_tc = packed().any(|l| l.is_w3());
                    let any_w2 = packed().any(|l| l.gate_up.is_w2() || l.down.is_w2());
                    let any_res = packed().any(|l| l.w3_residual_verify);
                    if any_tc {
                        Some(match (any_w2, any_res) {
                            (true, true) => "W2/W3A4r",
                            (true, false) => "W2/W3A16",
                            (false, true) => "W3A4r",
                            (false, false) => "W3A16",
                        })
                    } else if packed().any(|l| l.q8_decode) {
                        Some("Q8_1")
                    } else if packed().next().is_some() {
                        Some("BF16")
                    } else {
                        None
                    }
                }),
                split_fp8_routed_layers: input
                    .model
                    .iq_experts
                    .iter()
                    .flatten()
                    .filter(|format| matches!(format, RoutedLayerFormat::SplitFp8))
                    .count(),
                placements,
                experts,
                kv_precision,
                kv_residency,
                kv_cache_bytes,
                kv_host_pinned_bytes,
                compressed_indexer: state_mem.compressed_indexer,
                recurrent_state_bytes,
                graph_buckets: graph_buckets(input.max_batch),
                speculation_depth,
                dflash_bytes,
                dflash_pinned_bytes,
                vram_bytes_planned,
            }
        };

        match device.memory {
            MemoryKind::UnifiedCoherent => {
                for class in [
                    WeightClass::Embedding,
                    WeightClass::Dense,
                    WeightClass::RoutedExpert,
                    WeightClass::LmHead,
                    WeightClass::Ple,
                ] {
                    place(class, Pool::Unified);
                }
                if load_mtp {
                    place(WeightClass::Mtp, Pool::Unified);
                }
                let excluded_mtp = if load_mtp { 0 } else { mtp_bytes };
                let (kv_cache_bytes, kv_host_pinned_bytes) =
                    state_mem.kv_bytes_for(KvResidency::Unified);
                let needed = weights.total_bytes()
                    - excluded_mtp
                    - weights.bytes_of(WeightClass::Unused)
                    - fp8_hc_saved_bytes
                    + kv_cache_bytes
                    + recurrent_state_bytes
                    + dflash_bytes
                    + dflash_pinned_bytes
                    + dense_residual_bytes
                    + self.activation_reserve_bytes;
                fits("model in unified memory", needed, device.vram_bytes)?;
                let experts = ExpertTiering {
                    total_experts,
                    resident_experts: total_experts,
                    resident_bytes: routed,
                    offloaded_bytes: 0,
                };
                Ok(plan(
                    placements,
                    experts,
                    KvResidency::Unified,
                    kv_cache_bytes,
                    kv_host_pinned_bytes,
                    needed,
                ))
            }
            MemoryKind::Discrete => {
                place(WeightClass::Dense, Pool::Vram);
                place(WeightClass::LmHead, Pool::Vram);
                place(WeightClass::Embedding, Pool::PinnedHost);
                place(WeightClass::Ple, Pool::HostMmap);
                if load_mtp {
                    place(WeightClass::Mtp, Pool::Vram);
                }

                let avail_vram = input
                    .vram_budget_bytes
                    .map_or(device.vram_bytes, |cap| cap.min(device.vram_bytes));
                let reserve = if input.vram_budget_bytes.is_some() {
                    // Explicit budgets target tight consumer VRAM (e.g. RTX 5080 16 GiB):
                    // runtime scratch + cuBLASLt + dequant buffer need ~350 MiB, so 640 MiB
                    // preserves ~300 MiB safety margin while freeing ~896 MiB for extra experts.
                    self.activation_reserve_bytes
                        .min(640 << 20)
                        .min(avail_vram / 4)
                        .max(16 << 20)
                } else {
                    self.activation_reserve_bytes
                };
                let fixed_weights_and_state = dense_bytes_planned
                    + dense_residual_bytes
                    + weights.bytes_of(WeightClass::LmHead)
                    + if load_mtp { mtp_bytes } else { 0 }
                    + recurrent_state_bytes
                    + dflash_bytes;
                let fixed_base = fixed_weights_and_state + reserve;
                let (kv_all_vram, _) = state_mem.kv_bytes_for(KvResidency::Vram);
                let (kv_idx_vram, kv_data_host) =
                    state_mem.kv_bytes_for(KvResidency::PinnedHostWithVramIndexer);
                let cap = input
                    .max_resident_experts
                    .unwrap_or(total_experts)
                    .min(total_experts);
                let expert_fit_floor = fixed_base + kv_idx_vram + routed;
                let live_kv_ceiling = if input.vram_budget_bytes.is_some() {
                    avail_vram.saturating_sub(reserve)
                } else {
                    let live_free = device
                        .free_vram_bytes
                        .map_or(avail_vram, |free| free.min(avail_vram));
                    // Preserve `activation_reserve_bytes` (1.5 GiB) of live free VRAM for runtime
                    // scratch, rollback ring, CUDA graphs, cuBLASLt, and WDDM paging headroom.
                    live_free
                        .saturating_sub(self.activation_reserve_bytes)
                        .min(avail_vram.saturating_sub(reserve))
                };
                let pinned_residency = if cap == total_experts {
                    let kv_extra = live_kv_ceiling
                        .saturating_sub(fixed_weights_and_state + kv_idx_vram + routed);
                    state_mem.hybrid_kv_residency(kv_extra)
                } else {
                    KvResidency::PinnedHostWithVramIndexer
                };
                // Keep all indexer keys in VRAM and spend available headroom above the
                // routed experts on hot VRAM KV pages shared across all QSA layers.
                let host_base = weights.bytes_of(WeightClass::Embedding)
                    + dflash_pinned_bytes
                    + host_snapshot_bytes;
                let offload_needed_host = state_mem.kv_bytes_for(pinned_residency).1
                    + host_base
                    + if expert_fit_floor > avail_vram {
                        routed
                    } else {
                        0
                    };
                let all_vram_kv_fits = fixed_base + kv_all_vram + routed <= avail_vram
                    && fixed_weights_and_state + kv_all_vram + routed <= live_kv_ceiling;
                let kv_residency = if all_vram_kv_fits {
                    KvResidency::Vram
                } else if kv_data_host > 0
                    && fixed_base + kv_idx_vram <= avail_vram
                    && offload_needed_host <= input.host_ram_bytes
                {
                    pinned_residency
                } else {
                    KvResidency::Vram
                };
                let (kv_cache_bytes, kv_host_pinned_bytes) = state_mem.kv_bytes_for(kv_residency);
                let fixed = fixed_base + kv_cache_bytes;
                fits("dense weights and caches in VRAM", fixed, avail_vram)?;

                let budget = avail_vram - fixed;
                let (resident_experts, resident_bytes, resident_vram) =
                    if let Some(formats) = &input.model.iq_experts {
                        if cap == total_experts && routed <= budget {
                            (cap, routed, routed)
                        } else {
                            plan_tiered_routed(input.model, formats, cap, budget)?
                        }
                    } else {
                        let per_expert = routed.checked_div(total_experts).unwrap_or(0);
                        let count = budget.checked_div(per_expert).unwrap_or(0).min(cap);
                        (count, count * per_expert, count * per_expert)
                    };
                let offloaded_bytes = routed - resident_bytes;
                // Tiered mode pins authoritative host backing copies of all routed experts
                // so cold misses and evictions never re-read from disk (F12).
                let pinned = if offloaded_bytes > 0 {
                    routed + weights.bytes_of(WeightClass::Embedding)
                } else {
                    weights.bytes_of(WeightClass::Embedding)
                };
                fits(
                    "offloaded experts and pinned KV in host RAM",
                    pinned + kv_host_pinned_bytes + dflash_pinned_bytes + host_snapshot_bytes,
                    input.host_ram_bytes,
                )?;
                placements.push(Placement {
                    class: WeightClass::RoutedExpert,
                    pool: if offloaded_bytes == 0 {
                        Pool::Vram
                    } else {
                        Pool::PinnedHost
                    },
                    bytes: routed,
                });

                let experts = ExpertTiering {
                    total_experts,
                    resident_experts,
                    resident_bytes,
                    offloaded_bytes,
                };
                Ok(plan(
                    placements,
                    experts,
                    kv_residency,
                    kv_cache_bytes,
                    kv_host_pinned_bytes,
                    fixed + resident_vram,
                ))
            }
        }
    }
}

fn plan_tiered_routed(
    model: &ModelConfig,
    formats: &[RoutedLayerFormat],
    cap: u64,
    budget: u64,
) -> Result<(u64, u64, u64)> {
    let alignment = EXPERT_SLOT_ALIGNMENT as u64;
    let mut layers = Vec::with_capacity(formats.len());
    for (format, layer) in formats.iter().zip(&model.layers) {
        let ion_model::FfnSpec::Moe {
            routed_experts,
            expert_intermediate,
            ..
        } = layer.ffn;
        let regions = format.expert_region_bytes(model.hidden_size, expert_intermediate)?;
        let payload = regions.iter().sum::<u64>();
        let slot = regions
            .iter()
            .map(|size| size.div_ceil(alignment) * alignment)
            .sum::<u64>();
        layers.push((routed_experts, payload, slot));
    }

    let (mut count, mut bytes, mut vram) = (0, 0, 0);
    // Match the round-robin layer order used to size and warm VRAM slots.
    for expert in 0..layers.iter().map(|layer| layer.0).max().unwrap_or(0) {
        for &(experts, payload, slot) in &layers {
            if expert >= experts {
                continue;
            }
            if count == cap || slot > budget - vram {
                return Ok((count, bytes, vram));
            }
            count += 1;
            bytes += payload;
            vram += slot;
        }
    }
    Ok((count, bytes, vram))
}

fn fits(what: &'static str, needed: u64, available: u64) -> Result<()> {
    if needed > available {
        return Err(EngineError::DoesNotFit {
            what,
            needed,
            available,
        });
    }
    Ok(())
}

/// Shared snapshot slot count policy used by both [`HardwarePlanner`] and
/// [`crate::Qwen4Runtime`] so planned memory matches runtime allocation (F12).
pub fn snapshot_slot_count(per_seq_state_bytes: u64) -> usize {
    if per_seq_state_bytes <= (16 << 20) {
        8
    } else if per_seq_state_bytes <= (128 << 20) {
        2
    } else {
        1
    }
}

/// Picks an updated speculative draft depth from measured mean accepted draft
/// tokens per verification step (M5 adaptive policy for bandwidth-bound devices).
pub fn recommended_speculation_depth(mean_accepted_per_step: f64, max_depth: u32) -> u32 {
    if max_depth == 0 || !mean_accepted_per_step.is_finite() {
        return 0;
    }
    if mean_accepted_per_step < 0.25 {
        1
    } else {
        ((mean_accepted_per_step.ceil() as u32) + 1).clamp(1, max_depth)
    }
}

/// Powers of two up to `max_batch`, plus `max_batch` itself.
fn graph_buckets(max_batch: u32) -> Vec<u32> {
    let mut buckets: Vec<u32> = (0..)
        .map(|shift| 1u32 << shift)
        .take_while(|&size| size < max_batch)
        .collect();
    buckets.push(max_batch.max(1));
    buckets
}
