//! Native weight placement and GPU/pinned-host upload following an [`ExecutionPlan`]
//! across BF16, FP8 block-128, Blackwell NVFP4, and INT4 AWQ (M3), plus
//! [`TieredExpertCache`] construction when routed experts exceed VRAM capacity.

mod hyperconn;
mod layer;
mod linear;
mod mixers;
mod moe;
mod mtp;
pub(super) mod nvfp4_tile;
mod tensor;

use hyperconn::load_gated_mixer;

use ion_hal::{
    DevicePtr, DiscreteVramArena, MemoryBackend, Region, TieredHostOffload, UnifiedCoherentArena,
};

use ion_kernels::linear::{LinearWeights, WeightFormat};

use ion_model::arch::IqFormat;
use ion_model::{Dtype, Model, ModelConfig, WeightClass};

use layer::load_layer;

use linear::upload_linear;

use mtp::load_mtp_weights;

use tensor::upload_raw;

use crate::error::{EngineError, Result};
use crate::plan::{ExecutionPlan, Pool};

use super::expert_cache::{ColdExpert, LayerExpertTables, TieredExpertCache};

const ALIGN: usize = 256;

pub enum HyperConnWeights {
    Legacy {
        norm: DevicePtr,
        in_down: LinearWeights,
        in_up: LinearWeights,
        out_down: LinearWeights,
        out_up: LinearWeights,
    },
    /// Official HuggingFace `Qwen4MoeTextGatedResidual` (F18).
    GatedResidual {
        hc_norm: DevicePtr,
        in_down: LinearWeights,
        in_up: LinearWeights,
        block_inject: LinearWeights,
    },
}

pub enum FinalNormWeights {
    Legacy(DevicePtr),
    /// Official HuggingFace `hyper_connection_mixer` (`Qwen4MoeTextGatedResidual(use_combine=False)`).
    GatedMixer {
        hc_norm: DevicePtr,
        in_down: LinearWeights,
        in_up: LinearWeights,
    },
}

pub struct GdnWeights {
    pub in_proj_qkv: LinearWeights,
    pub in_proj_z: LinearWeights,
    pub in_proj_ab: LinearWeights,
    pub conv_w: DevicePtr,
    pub a_log: DevicePtr,
    pub dt_bias: DevicePtr,
    pub norm: DevicePtr,
    pub out_proj: LinearWeights,
}

pub struct QsaWeights {
    pub q_proj: LinearWeights,
    pub has_q_gate: bool,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub q_norm: DevicePtr,
    pub k_norm: DevicePtr,
    pub index_q_proj: LinearWeights,
    pub index_k_proj: LinearWeights,
    pub idx_q_norm: Option<DevicePtr>,
    pub idx_k_norm: Option<DevicePtr>,
    pub index_head_weights: DevicePtr,
    pub o_proj: LinearWeights,
}

pub enum MixerWeights {
    GatedDeltaNet(GdnWeights),
    SparseAttention(QsaWeights),
}

pub struct SharedExpertWeights {
    pub gate_up: LinearWeights,
    pub down: LinearWeights,
    pub gate: LinearWeights,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RoutedFormat {
    Linear(WeightFormat),
    Ggml(IqFormat),
    W3(IqFormat),
}

impl RoutedFormat {
    pub fn kernel_tag(self) -> u32 {
        match self {
            Self::Linear(format) => format.kernel_tag(),
            Self::Ggml(format) | Self::W3(format) => format as u32,
        }
    }
}

pub struct MoeWeights {
    pub router: LinearWeights,
    pub expert_format: RoutedFormat,
    pub up_format: Option<IqFormat>,
    pub down_format: RoutedFormat,
    pub iq_q8_decode: bool,
    pub gu_data_ptrs: DevicePtr,
    pub gu_scale_ptrs: Option<DevicePtr>,
    pub gu_meta_ptrs: Option<DevicePtr>,
    pub gu_tensor_scales: Option<DevicePtr>,
    pub down_data_ptrs: DevicePtr,
    pub down_scale_ptrs: Option<DevicePtr>,
    pub down_meta_ptrs: Option<DevicePtr>,
    pub down_tensor_scales: Option<DevicePtr>,
    pub gu_splits: Option<DevicePtr>,
    pub down_splits: Option<DevicePtr>,
    pub shared: Option<SharedExpertWeights>,
}

pub enum LayerPleWeights {
    LegacyProj(LinearWeights),
    /// Official HuggingFace `Qwen4MoeTextPLELayer` (F17).
    Official {
        key_proj: LinearWeights,
        value_proj: LinearWeights,
        norm_key: DevicePtr,
        norm_query: DevicePtr,
        norm_conv: DevicePtr,
        conv_w: DevicePtr,
        conv_kernel: u32,
        dilation: u32,
    },
}

pub struct LayerWeights {
    pub mixer_hc: HyperConnWeights,
    pub mixer: MixerWeights,
    pub ple: Option<LayerPleWeights>,
    pub ffn_hc: HyperConnWeights,
    pub moe: MoeWeights,
}

/// Official HuggingFace `mtp.{pre_fc_norm_*, fc_*, layers.0.*, hyper_connection_mixer.*}`.
pub struct OfficialMtpWeights {
    pub pre_fc_norm_embedding: DevicePtr,
    pub pre_fc_norm_hidden: DevicePtr,
    pub fc_embedding: LinearWeights,
    pub fc_hidden: LinearWeights,
    pub layer: LayerWeights,
    pub layer_spec: ion_model::LayerSpec,
    pub mixer: FinalNormWeights,
}

/// Native Qwen4 Multi-Token Prediction (MTP) head weights (M5 + F20).
pub enum MtpWeights {
    Legacy {
        embed_norm: DevicePtr,
        hidden_norm: DevicePtr,
        eh_proj: LinearWeights,
        head_norm: DevicePtr,
    },
    Official(Box<OfficialMtpWeights>),
}

/// GPU-resident PLE table in [`UnifiedCoherentArena`] for DGX Spark zero-copy
/// `ion_ple_gather_gpu` (M5).
pub struct UnifiedPleTable {
    pub table: DevicePtr,
    pub scale_inv: DevicePtr,
    pub is_fp8: bool,
    pub row_dim: u32,
    pub num_entries: u64,
    pub rows_per_token: u32,
}

enum WeightArenas {
    Discrete {
        vram: DiscreteVramArena,
        pinned: TieredHostOffload,
        tile_nvfp4: bool,
        fp8_hyperconn: bool,
    },
    Unified {
        arena: UnifiedCoherentArena,
        fp8_hyperconn: bool,
    },
}

impl WeightArenas {
    fn fp8_hyperconn(&self) -> bool {
        match self {
            Self::Discrete { fp8_hyperconn, .. } | Self::Unified { fp8_hyperconn, .. } => {
                *fp8_hyperconn
            }
        }
    }

    fn reserve(&mut self, pool: Pool, bytes: usize) -> Result<Region> {
        let len = bytes.max(ALIGN);
        match self {
            Self::Unified { arena, .. } => Ok(arena.reserve(len, ALIGN)?),
            Self::Discrete { vram, pinned, .. } => match pool {
                Pool::PinnedHost => Ok(pinned.reserve(len, ALIGN)?),
                _ => Ok(vram.reserve(len, ALIGN)?),
            },
        }
    }

    fn vram_used_bytes(&self) -> usize {
        match self {
            Self::Discrete { vram, .. } => vram.used_bytes(),
            Self::Unified { arena, .. } => arena.used_bytes(),
        }
    }

    fn pinned_used_bytes(&self) -> usize {
        match self {
            Self::Discrete { pinned, .. } => pinned.used_bytes(),
            Self::Unified { .. } => 0,
        }
    }
}

pub struct LoadedWeights {
    arenas: WeightArenas,
    pub embed_tokens: DevicePtr,
    pub layers: Vec<LayerWeights>,
    pub final_norm: FinalNormWeights,
    pub lm_head: LinearWeights,
    pub mtp: Option<MtpWeights>,
    pub unified_ple: Option<UnifiedPleTable>,
    pub dense_bytes_per_token: u64,
    pub routed_expert_bytes: u64,
}

impl LoadedWeights {
    pub fn load(model: &Model, plan: &ExecutionPlan) -> Result<(Self, Option<TieredExpertCache>)> {
        let config = model.architecture.config();
        let prefix = detect_model_prefix(model);
        let unified = plan.placements.iter().any(|p| p.pool == Pool::Unified);
        let tiered_experts = !unified && plan.experts.offloaded_bytes > 0;
        let mut arenas = allocate_arenas(model, plan, unified, tiered_experts)?;

        let embed_pool = pool_for(plan, WeightClass::Embedding);
        let dense_pool = pool_for(plan, WeightClass::Dense);
        let lm_head_pool = pool_for(plan, WeightClass::LmHead);

        let embed_tokens = upload_raw(
            model,
            &mut arenas,
            embed_pool,
            &format!("{prefix}embed_tokens.weight"),
            Dtype::Bf16,
            &[u64::from(config.vocab_size), u64::from(config.hidden_size)],
        )?;

        let mut layers = Vec::with_capacity(config.layers.len());
        let mut cold_experts_all: Vec<Vec<ColdExpert>> = Vec::with_capacity(config.layers.len());
        let mut layer_tables: Vec<LayerExpertTables> = Vec::with_capacity(config.layers.len());
        let mut slot_sizes = Vec::with_capacity(config.layers.len());

        for (idx, spec) in config.layers.iter().enumerate() {
            let (layer, cold_layer, table_opt, layer_slot_sizes) = load_layer(
                model,
                prefix,
                config,
                &mut arenas,
                idx,
                spec,
                dense_pool,
                tiered_experts,
            )?;
            layers.push(layer);
            if tiered_experts {
                cold_experts_all.push(cold_layer);
                if let Some(tbl) = table_opt {
                    layer_tables.push(tbl);
                }
                slot_sizes.push(layer_slot_sizes);
            }
        }

        let final_norm = load_final_norm(model, prefix, config, &mut arenas, dense_pool)?;
        let lm_head_name = resolve_lm_head_name(model, prefix);
        let lm_head = upload_linear(
            model,
            &mut arenas,
            lm_head_pool,
            &lm_head_name,
            config.vocab_size as usize,
            config.hidden_size as usize,
        )?
        .0;

        let mtp_pool = pool_for(plan, WeightClass::Mtp);
        let mtp = if mtp_pool != Pool::NotLoaded {
            load_mtp_weights(model, prefix, config, &mut arenas, mtp_pool)?
        } else {
            None
        };
        let unified_ple = if unified {
            load_unified_ple(model, prefix, config, &mut arenas)?
        } else {
            None
        };

        let expert_cache = if tiered_experts {
            Some(TieredExpertCache::new(
                plan.experts.resident_experts as usize,
                cold_experts_all,
                layer_tables,
                &slot_sizes,
            )?)
        } else {
            None
        };

        let inv = model.inventory();
        let dense_bytes_per_token = inv
            .bytes_of(WeightClass::Dense)
            .saturating_sub(plan.fp8_hc_saved_bytes)
            + inv.bytes_of(WeightClass::LmHead);
        let routed_expert_bytes = inv
            .bytes_of(WeightClass::RoutedExpert)
            .checked_div(plan.experts.total_experts)
            .unwrap_or(0);

        Ok((
            Self {
                arenas,
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                mtp,
                unified_ple,
                dense_bytes_per_token,
                routed_expert_bytes,
            },
            expert_cache,
        ))
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.arenas.vram_used_bytes()
    }

    pub fn pinned_used_bytes(&self) -> usize {
        self.arenas.pinned_used_bytes()
    }
}

pub fn detect_model_prefix(model: &Model) -> &'static str {
    for prefix in [
        "model.",
        "model.language_model.",
        "model.language_model.model.",
    ] {
        if model
            .weights
            .contains(&format!("{prefix}embed_tokens.weight"))
        {
            return prefix;
        }
    }
    "model."
}

pub fn resolve_ple_table_name(model: &Model, prefix: &str) -> String {
    for candidate in [
        format!("{prefix}engram.table.weight"),
        "model.engram.table.weight".to_owned(),
    ] {
        if model.weights.contains(&candidate) {
            return candidate;
        }
    }
    format!("{prefix}engram.table.weight")
}

fn resolve_lm_head_name(model: &Model, prefix: &str) -> String {
    for candidate in [
        "lm_head.weight".to_owned(),
        format!("{prefix}lm_head.weight"),
    ] {
        if model.weights.contains(&candidate)
            || model
                .weights
                .contains(&candidate.replace(".weight", ".weight_packed"))
            || model
                .weights
                .contains(&candidate.replace(".weight", ".qweight"))
        {
            return candidate;
        }
    }
    "lm_head.weight".to_owned()
}

fn allocate_arenas(
    model: &Model,
    plan: &ExecutionPlan,
    unified: bool,
    tiered_experts: bool,
) -> Result<WeightArenas> {
    let inv = model.inventory();
    // Generous per-tensor alignment slack + per-layer MoE device pointer/scale tables (up to 8 tables/layer).
    let ptr_table_bytes = (plan.experts.total_experts as usize * 64)
        + model.architecture.config().layers.len() * 8 * ALIGN;
    let slack = (model.weights.len() + 64) * ALIGN + ptr_table_bytes;

    let embed_bytes = inv.bytes_of(WeightClass::Embedding);
    let dense_bytes = inv
        .bytes_of(WeightClass::Dense)
        .saturating_sub(plan.fp8_hc_saved_bytes);
    let lm_head_bytes = inv.bytes_of(WeightClass::LmHead);
    let routed_total = inv.bytes_of(WeightClass::RoutedExpert);
    let mtp_bytes = if pool_for(plan, WeightClass::Mtp) != Pool::NotLoaded {
        inv.bytes_of(WeightClass::Mtp)
    } else {
        0
    };
    let ple_bytes = inv.bytes_of(WeightClass::Ple);

    if unified {
        let total =
            (embed_bytes + dense_bytes + routed_total + lm_head_bytes + mtp_bytes + ple_bytes)
                as usize
                + slack;
        return Ok(WeightArenas::Unified {
            arena: UnifiedCoherentArena::new(total.max(ALIGN))?,
            fp8_hyperconn: plan.fp8_hyperconn,
        });
    }

    if tiered_experts {
        // Authoritative backing copies of routed experts live in PinnedHost; VRAM slots
        // are allocated inside `TieredExpertCache`'s dedicated VRAM arena.
        let vram_bytes = (dense_bytes + lm_head_bytes + mtp_bytes) as usize + slack;
        let pinned_bytes = (embed_bytes + routed_total) as usize + slack;
        return Ok(WeightArenas::Discrete {
            vram: DiscreteVramArena::new(vram_bytes.max(ALIGN))?,
            pinned: TieredHostOffload::new(pinned_bytes.max(ALIGN))?,
            tile_nvfp4: plan.tile_nvfp4,
            fp8_hyperconn: plan.fp8_hyperconn,
        });
    }

    let vram_bytes = (dense_bytes + lm_head_bytes + routed_total + mtp_bytes) as usize + slack;
    let pinned_bytes = embed_bytes as usize + slack;
    Ok(WeightArenas::Discrete {
        vram: DiscreteVramArena::new(vram_bytes.max(ALIGN))?,
        pinned: TieredHostOffload::new(pinned_bytes.max(ALIGN))?,
        tile_nvfp4: plan.tile_nvfp4,
        fp8_hyperconn: plan.fp8_hyperconn,
    })
}

fn pool_for(plan: &ExecutionPlan, class: WeightClass) -> Pool {
    plan.placements
        .iter()
        .find(|p| p.class == class)
        .map_or(Pool::Vram, |p| p.pool)
}

fn find_first_tensor(model: &Model, candidates: &[String]) -> Option<String> {
    candidates
        .iter()
        .find(|name| {
            model.weights.contains(name)
                || model
                    .weights
                    .contains(&name.replace(".weight", ".weight_packed"))
                || model.weights.contains(&name.replace(".weight", ".qweight"))
        })
        .cloned()
}

fn load_final_norm(
    model: &Model,
    prefix: &str,
    config: &ModelConfig,
    arenas: &mut WeightArenas,
    pool: Pool,
) -> Result<FinalNormWeights> {
    let mixer_prefix = format!("{prefix}hyper_connection_mixer");
    if model
        .weights
        .contains(&format!("{mixer_prefix}.hc_norm.weight"))
    {
        return load_gated_mixer(
            model,
            arenas,
            pool,
            &mixer_prefix,
            config.hidden_size as usize,
            config.hyper_branches as usize,
            config.hyper_rank as usize,
        );
    }
    Ok(FinalNormWeights::Legacy(upload_raw(
        model,
        arenas,
        pool,
        &format!("{prefix}norm.weight"),
        Dtype::Bf16,
        &[u64::from(config.hidden_size)],
    )?))
}

fn load_unified_ple(
    model: &Model,
    prefix: &str,
    config: &ModelConfig,
    arenas: &mut WeightArenas,
) -> Result<Option<UnifiedPleTable>> {
    let Some(ple) = &config.ple else {
        return Ok(None);
    };
    let table_name = resolve_ple_table_name(model, prefix);
    if !model.weights.contains(&table_name) {
        return Ok(None);
    }
    let (info, bytes) = model
        .weights
        .tensor(&table_name)
        .ok_or_else(|| EngineError::MissingWeight(table_name.clone()))?;
    let is_fp8 = info.dtype == Dtype::F8E4M3;
    let region = arenas.reserve(Pool::Unified, bytes.len())?;
    region.write_from_host(bytes)?;
    let scale_name = format!("{table_name}_scale_inv");
    let scale_inv = if is_fp8 && let Some((_, sbytes)) = model.weights.tensor(&scale_name) {
        let sreg = arenas.reserve(Pool::Unified, sbytes.len())?;
        sreg.write_from_host(sbytes)?;
        sreg.device_ptr()
    } else {
        DevicePtr(0)
    };
    Ok(Some(UnifiedPleTable {
        table: region.device_ptr(),
        scale_inv,
        is_fp8,
        row_dim: ple.row_dim,
        num_entries: ple.rows,
        rows_per_token: ple.rows_per_token,
    }))
}

struct Nvfp4Parts<'a> {
    data: &'a [u8],
    scales: &'a [u8],
    tensor_scale: f32,
}
