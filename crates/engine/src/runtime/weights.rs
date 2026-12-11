//! Native weight placement and GPU/pinned-host upload following an [`ExecutionPlan`]
//! across BF16, FP8 block-128, Blackwell NVFP4, and INT4 AWQ (M3), plus
//! [`TieredExpertCache`] construction when routed experts exceed VRAM capacity.

use ion_hal::{
    DevicePtr, DiscreteVramArena, MemoryBackend, Region, TieredHostOffload, UnifiedCoherentArena,
};
use ion_kernels::linear::{LinearLayout, LinearWeights, WeightFormat};
use ion_model::arch::{
    IqFormat, IqProjections, NEURON_SPLIT_MAX_CHUNKS, fp8_scale_shape, neuron_split_bank_bytes,
};
use ion_model::{Dtype, FfnSpec, MixerSpec, Model, ModelConfig, WeightClass};

use super::expert_cache::{ColdExpert, LayerExpertTables, TieredExpertCache};
use super::ple::{bf16_to_f32, f32_to_bf16};
use crate::error::{EngineError, Result};
use crate::plan::{ExecutionPlan, Pool};

pub(super) mod nvfp4_tile;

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

fn load_gated_mixer(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    prefix: &str,
    h: usize,
    b: usize,
    r: usize,
) -> Result<FinalNormWeights> {
    let bh = b * h;
    Ok(FinalNormWeights::GatedMixer {
        hc_norm: upload_bf16_plus_one(
            model,
            arenas,
            pool,
            &format!("{prefix}.hc_norm.weight"),
            &[bh as u64],
        )?,
        in_down: upload_hyperconn_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.input_mix_weight_down.weight"),
            r,
            bh,
        )?,
        in_up: upload_hyperconn_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.input_mix_weight_up.weight"),
            bh,
            r,
        )?,
    })
}

fn load_mtp_weights(
    model: &Model,
    prefix: &str,
    config: &ModelConfig,
    arenas: &mut WeightArenas,
    pool: Pool,
) -> Result<Option<MtpWeights>> {
    let h = config.hidden_size as usize;
    let b = config.hyper_branches as usize;
    let r = config.hyper_rank as usize;
    // Official HuggingFace Qwen4 MTP layout (F20).
    let off_emb = find_first_tensor(
        model,
        &[
            "mtp.pre_fc_norm_embedding.weight".to_owned(),
            format!("{prefix}mtp.pre_fc_norm_embedding.weight"),
        ],
    );
    if let Some(emb_name) = off_emb {
        let mtp_prefix = emb_name
            .strip_suffix("pre_fc_norm_embedding.weight")
            .unwrap_or("mtp.");
        let pre_fc_norm_embedding =
            upload_bf16_plus_one(model, arenas, pool, &emb_name, &[h as u64])?;
        let pre_fc_norm_hidden = upload_bf16_plus_one(
            model,
            arenas,
            pool,
            &format!("{mtp_prefix}pre_fc_norm_hidden.weight"),
            &[(b * h) as u64],
        )?;
        let fc_embedding = upload_linear(
            model,
            arenas,
            pool,
            &format!("{mtp_prefix}fc_embedding.weight"),
            h,
            h,
        )?
        .0;
        let fc_hidden = upload_linear(
            model,
            arenas,
            pool,
            &format!("{mtp_prefix}fc_hidden.weight"),
            h,
            h,
        )?
        .0;
        // Official MTP layer 0 is a QSA + MoE decoder layer; take specs from the model's QSA layer.
        let qsa_spec = config
            .layers
            .iter()
            .find(|l| matches!(l.mixer, MixerSpec::SparseAttention { .. }))
            .or_else(|| config.layers.last())
            .expect("model has at least one layer")
            .clone();
        let (layer, _, _, _) = load_layer_at_prefix(
            model,
            &format!("{mtp_prefix}layers.0"),
            config,
            arenas,
            None,
            &qsa_spec,
            pool,
            false,
        )?;
        let mixer = load_gated_mixer(
            model,
            arenas,
            pool,
            &format!("{mtp_prefix}hyper_connection_mixer"),
            h,
            b,
            r,
        )?;
        return Ok(Some(MtpWeights::Official(Box::new(OfficialMtpWeights {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layer,
            layer_spec: qsa_spec,
            mixer,
        }))));
    }

    let enorm_name = find_first_tensor(
        model,
        &[
            "mtp.enorm.weight".to_owned(),
            format!("{prefix}mtp.enorm.weight"),
            "mtp.embed_norm.weight".to_owned(),
            format!("{prefix}mtp.embed_norm.weight"),
        ],
    );
    let hnorm_name = find_first_tensor(
        model,
        &[
            "mtp.hnorm.weight".to_owned(),
            format!("{prefix}mtp.hnorm.weight"),
            "mtp.hidden_norm.weight".to_owned(),
            format!("{prefix}mtp.hidden_norm.weight"),
        ],
    );
    let eh_proj_name = find_first_tensor(
        model,
        &[
            "mtp.eh_proj.weight".to_owned(),
            format!("{prefix}mtp.eh_proj.weight"),
            "mtp.fc.weight".to_owned(),
            format!("{prefix}mtp.fc.weight"),
        ],
    );
    let head_norm_name = find_first_tensor(
        model,
        &[
            "mtp.shared_head.norm.weight".to_owned(),
            format!("{prefix}mtp.shared_head.norm.weight"),
            "mtp.norm.weight".to_owned(),
            format!("{prefix}mtp.norm.weight"),
        ],
    );
    let (Some(enorm), Some(hnorm), Some(eh_proj), Some(head_norm)) =
        (enorm_name, hnorm_name, eh_proj_name, head_norm_name)
    else {
        return Ok(None);
    };

    let embed_norm = upload_raw(
        model,
        arenas,
        pool,
        &enorm,
        Dtype::Bf16,
        &[u64::from(config.hidden_size)],
    )?;
    let hidden_norm = upload_raw(
        model,
        arenas,
        pool,
        &hnorm,
        Dtype::Bf16,
        &[u64::from(config.hidden_size)],
    )?;
    let eh_proj = upload_linear(model, arenas, pool, &eh_proj, h, 2 * h)?.0;
    let head_norm = upload_raw(
        model,
        arenas,
        pool,
        &head_norm,
        Dtype::Bf16,
        &[u64::from(config.hidden_size)],
    )?;
    Ok(Some(MtpWeights::Legacy {
        embed_norm,
        hidden_norm,
        eh_proj,
        head_norm,
    }))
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

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn load_layer(
    model: &Model,
    prefix: &str,
    config: &ModelConfig,
    arenas: &mut WeightArenas,
    idx: usize,
    spec: &ion_model::LayerSpec,
    dense_pool: Pool,
    tiered_experts: bool,
) -> Result<(
    LayerWeights,
    Vec<ColdExpert>,
    Option<LayerExpertTables>,
    [usize; 6],
)> {
    let p = format!("{prefix}layers.{idx}");
    load_layer_at_prefix(
        model,
        &p,
        config,
        arenas,
        Some(idx as u32),
        spec,
        dense_pool,
        tiered_experts,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn load_layer_at_prefix(
    model: &Model,
    p: &str,
    config: &ModelConfig,
    arenas: &mut WeightArenas,
    layer_idx: Option<u32>,
    spec: &ion_model::LayerSpec,
    dense_pool: Pool,
    tiered_experts: bool,
) -> Result<(
    LayerWeights,
    Vec<ColdExpert>,
    Option<LayerExpertTables>,
    [usize; 6],
)> {
    let h = config.hidden_size as usize;
    let b = config.hyper_branches as usize;
    let r = config.hyper_rank as usize;
    let official_hc = model
        .weights
        .contains(&format!("{p}.attn_hyper_connection.hc_norm.weight"));

    let mixer_hc = if official_hc {
        load_gated_residual(
            model,
            arenas,
            dense_pool,
            &format!("{p}.attn_hyper_connection"),
            h,
            b,
            r,
        )?
    } else {
        load_hyperconn(
            model,
            arenas,
            dense_pool,
            &format!("{p}.input_layernorm.weight"),
            &format!("{p}.mixer_hc"),
            h,
            b,
            r,
        )?
    };

    let mixer = match &spec.mixer {
        MixerSpec::GatedDeltaNet {
            qk_heads,
            v_heads,
            head_dim,
            conv_kernel,
            ..
        } => MixerWeights::GatedDeltaNet(load_gdn(
            model,
            arenas,
            dense_pool,
            p,
            h,
            *qk_heads as usize,
            *v_heads as usize,
            *head_dim as usize,
            *conv_kernel as usize,
        )?),
        MixerSpec::SparseAttention {
            q_heads,
            kv_heads,
            head_dim,
            indexer,
            ..
        } => MixerWeights::SparseAttention(load_qsa(
            model,
            arenas,
            dense_pool,
            p,
            h,
            *q_heads as usize,
            *kv_heads as usize,
            *head_dim as usize,
            indexer.heads as usize,
            indexer.head_dim as usize,
            official_hc,
        )?),
    };

    let ple = match (&config.ple, layer_idx) {
        (Some(ple_spec), Some(idx)) if ple_spec.layer == idx => {
            if model.weights.contains(&format!("{p}.ple.key_proj.weight")) {
                let bh = b * h;
                let ple_dim = ple_spec.row_dim as usize;
                let conv_k = ple_spec.conv_kernel as usize;
                Some(LayerPleWeights::Official {
                    key_proj: upload_linear(
                        model,
                        arenas,
                        dense_pool,
                        &format!("{p}.ple.key_proj.weight"),
                        bh,
                        ple_dim,
                    )?
                    .0,
                    value_proj: upload_linear(
                        model,
                        arenas,
                        dense_pool,
                        &format!("{p}.ple.value_proj.weight"),
                        h,
                        ple_dim,
                    )?
                    .0,
                    norm_key: upload_bf16_plus_one(
                        model,
                        arenas,
                        dense_pool,
                        &format!("{p}.ple.norm_key.weight"),
                        &[bh as u64],
                    )?,
                    norm_query: upload_bf16_plus_one(
                        model,
                        arenas,
                        dense_pool,
                        &format!("{p}.ple.norm_query.weight"),
                        &[bh as u64],
                    )?,
                    norm_conv: upload_bf16_plus_one(
                        model,
                        arenas,
                        dense_pool,
                        &format!("{p}.ple.norm_conv.weight"),
                        &[bh as u64],
                    )?,
                    conv_w: upload_raw_shape_any(
                        model,
                        arenas,
                        dense_pool,
                        &format!("{p}.ple.conv1d.weight"),
                        Dtype::Bf16,
                        &[&[bh as u64, conv_k as u64], &[bh as u64, 1, conv_k as u64]],
                    )?,
                    conv_kernel: ple_spec.conv_kernel,
                    dilation: ple_spec.ngram_size.max(1),
                })
            } else if model.weights.contains(&format!("{p}.ple_proj.weight"))
                || model.weights.contains(&format!("{p}.ple_proj.qweight"))
            {
                Some(LayerPleWeights::LegacyProj(
                    upload_linear(
                        model,
                        arenas,
                        dense_pool,
                        &format!("{p}.ple_proj.weight"),
                        h,
                        ple_spec.row_dim as usize,
                    )?
                    .0,
                ))
            } else {
                None
            }
        }
        _ => None,
    };

    let ffn_hc = if official_hc {
        load_gated_residual(
            model,
            arenas,
            dense_pool,
            &format!("{p}.mlp_hyper_connection"),
            h,
            b,
            r,
        )?
    } else {
        load_hyperconn(
            model,
            arenas,
            dense_pool,
            &format!("{p}.post_attention_layernorm.weight"),
            &format!("{p}.ffn_hc"),
            h,
            b,
            r,
        )?
    };

    let (moe, cold_experts, table_opt, slot_sizes) = match spec.ffn {
        FfnSpec::Moe {
            routed_experts,
            expert_intermediate,
            shared_intermediate,
            ..
        } => load_moe(
            model,
            arenas,
            p,
            dense_pool,
            h,
            routed_experts as usize,
            expert_intermediate as usize,
            shared_intermediate as usize,
            tiered_experts,
            layer_idx.and_then(|idx| {
                config
                    .iq_experts
                    .as_ref()
                    .and_then(|formats| formats[idx as usize].packed())
            }),
        )?,
    };

    Ok((
        LayerWeights {
            mixer_hc,
            mixer,
            ple,
            ffn_hc,
            moe,
        },
        cold_experts,
        table_opt,
        slot_sizes,
    ))
}

#[allow(clippy::too_many_arguments)]
fn load_gated_residual(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    prefix: &str,
    h: usize,
    b: usize,
    r: usize,
) -> Result<HyperConnWeights> {
    let bh = b * h;
    Ok(HyperConnWeights::GatedResidual {
        hc_norm: upload_bf16_plus_one(
            model,
            arenas,
            pool,
            &format!("{prefix}.hc_norm.weight"),
            &[bh as u64],
        )?,
        in_down: upload_hyperconn_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.input_mix_weight_down.weight"),
            r,
            bh,
        )?,
        in_up: upload_hyperconn_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.input_mix_weight_up.weight"),
            bh,
            r,
        )?,
        block_inject: upload_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.block_inject_weight.weight"),
            b,
            bh,
        )?
        .0,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_hyperconn(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    norm_name: &str,
    prefix: &str,
    h: usize,
    b: usize,
    r: usize,
) -> Result<HyperConnWeights> {
    Ok(HyperConnWeights::Legacy {
        norm: upload_raw(model, arenas, pool, norm_name, Dtype::Bf16, &[h as u64])?,
        in_down: upload_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.in_down.weight"),
            r,
            b * h,
        )?
        .0,
        in_up: upload_linear(model, arenas, pool, &format!("{prefix}.in_up.weight"), b, r)?.0,
        out_down: upload_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.out_down.weight"),
            r,
            h,
        )?
        .0,
        out_up: upload_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.out_up.weight"),
            b,
            r,
        )?
        .0,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_gdn(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    p: &str,
    h: usize,
    qk_heads: usize,
    v_heads: usize,
    head_dim: usize,
    conv_k: usize,
) -> Result<GdnWeights> {
    let qkv_dim = (2 * qk_heads + v_heads) * head_dim;
    let v_dim = v_heads * head_dim;
    let base = format!("{p}.linear_attn");
    let ab_name = format!("{base}.in_proj_ab.weight");
    let in_proj_ab = if model.weights.contains(&ab_name)
        || model
            .weights
            .contains(&ab_name.replace(".weight", ".qweight"))
    {
        upload_linear(model, arenas, pool, &ab_name, 2 * v_heads, h)?.0
    } else {
        // Official HF Qwen4 stores separate `in_proj_a.weight` and `in_proj_b.weight` (F18).
        upload_concat_bf16_rows(
            model,
            arenas,
            pool,
            &format!("{base}.in_proj_a.weight"),
            &format!("{base}.in_proj_b.weight"),
            v_heads,
            v_heads,
            h,
        )?
    };
    Ok(GdnWeights {
        in_proj_qkv: upload_linear(
            model,
            arenas,
            pool,
            &format!("{base}.in_proj_qkv.weight"),
            qkv_dim,
            h,
        )?
        .0,
        in_proj_z: upload_linear(
            model,
            arenas,
            pool,
            &format!("{base}.in_proj_z.weight"),
            v_dim,
            h,
        )?
        .0,
        in_proj_ab,
        conv_w: upload_raw_shape_any(
            model,
            arenas,
            pool,
            &format!("{base}.conv1d.weight"),
            Dtype::Bf16,
            &[
                &[qkv_dim as u64, conv_k as u64],
                &[qkv_dim as u64, 1, conv_k as u64],
            ],
        )?,
        a_log: upload_f32_or_bf16_as_f32(
            model,
            arenas,
            pool,
            &format!("{base}.A_log"),
            &[v_heads as u64],
        )?,
        dt_bias: upload_f32_or_bf16_as_f32(
            model,
            arenas,
            pool,
            &format!("{base}.dt_bias"),
            &[v_heads as u64],
        )?,
        norm: upload_raw(
            model,
            arenas,
            pool,
            &format!("{base}.norm.weight"),
            Dtype::Bf16,
            &[head_dim as u64],
        )?,
        out_proj: upload_linear(
            model,
            arenas,
            pool,
            &format!("{base}.out_proj.weight"),
            h,
            v_dim,
        )?
        .0,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_qsa(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    p: &str,
    h: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    idx_heads: usize,
    idx_head_dim: usize,
    official_norms: bool,
) -> Result<QsaWeights> {
    let base = format!("{p}.self_attn");
    let q_name = format!("{base}.q_proj.weight");
    let q_packed_name = format!("{base}.q_proj.weight_packed");
    let q_dim = q_heads * head_dim;
    let has_q_gate = model
        .weights
        .tensor(&q_name)
        .or_else(|| model.weights.tensor(&q_packed_name))
        .is_some_and(|(info, _)| info.shape.first().copied() == Some((2 * q_dim) as u64));
    let q_out_rows = if has_q_gate { 2 * q_dim } else { q_dim };

    let upload_qk_norm = |arenas: &mut WeightArenas, name: &str, dim: usize| -> Result<DevicePtr> {
        if official_norms {
            upload_bf16_plus_one(model, arenas, pool, name, &[dim as u64])
        } else {
            upload_raw(model, arenas, pool, name, Dtype::Bf16, &[dim as u64])
        }
    };

    let q_norm = upload_qk_norm(arenas, &format!("{base}.q_norm.weight"), head_dim)?;
    let k_norm = upload_qk_norm(arenas, &format!("{base}.k_norm.weight"), head_dim)?;

    let fused_idx_name = format!("{base}.indexer.index_qk_proj.weight");
    let (index_q_proj, index_k_proj, idx_q_norm, idx_k_norm, index_head_weights) =
        if model.weights.contains(&fused_idx_name) {
            // Official HF QSA indexer: fused `index_qk_proj` + `q_layernorm` + `k_layernorm` (F18).
            let (iq, ik) = upload_split_bf16_rows(
                model,
                arenas,
                pool,
                &fused_idx_name,
                idx_heads * idx_head_dim,
                idx_head_dim,
                h,
            )?;
            let iqn = upload_bf16_plus_one(
                model,
                arenas,
                pool,
                &format!("{base}.indexer.q_layernorm.weight"),
                &[idx_head_dim as u64],
            )?;
            let ikn = upload_bf16_plus_one(
                model,
                arenas,
                pool,
                &format!("{base}.indexer.k_layernorm.weight"),
                &[idx_head_dim as u64],
            )?;
            let uniform = 1.0f32 / (idx_head_dim as f32).sqrt();
            let hw_bytes: Vec<u8> = (0..idx_heads).flat_map(|_| uniform.to_le_bytes()).collect();
            let hw_reg = arenas.reserve(pool, hw_bytes.len())?;
            hw_reg.write_from_host(&hw_bytes)?;
            (iq, ik, Some(iqn), Some(ikn), hw_reg.device_ptr())
        } else {
            let iq = upload_linear(
                model,
                arenas,
                pool,
                &format!("{base}.index_q_proj.weight"),
                idx_heads * idx_head_dim,
                h,
            )?
            .0;
            let ik = upload_linear(
                model,
                arenas,
                pool,
                &format!("{base}.index_k_proj.weight"),
                idx_head_dim,
                h,
            )?
            .0;
            let hw = upload_raw(
                model,
                arenas,
                pool,
                &format!("{base}.index_head_weights"),
                Dtype::F32,
                &[idx_heads as u64],
            )?;
            (iq, ik, None, None, hw)
        };

    Ok(QsaWeights {
        q_proj: upload_linear(model, arenas, pool, &q_name, q_out_rows, h)?.0,
        has_q_gate,
        k_proj: upload_linear(
            model,
            arenas,
            pool,
            &format!("{base}.k_proj.weight"),
            kv_heads * head_dim,
            h,
        )?
        .0,
        v_proj: upload_linear(
            model,
            arenas,
            pool,
            &format!("{base}.v_proj.weight"),
            kv_heads * head_dim,
            h,
        )?
        .0,
        q_norm,
        k_norm,
        index_q_proj,
        index_k_proj,
        idx_q_norm,
        idx_k_norm,
        index_head_weights,
        o_proj: upload_linear(
            model,
            arenas,
            pool,
            &format!("{base}.o_proj.weight"),
            h,
            q_dim,
        )?
        .0,
    })
}

struct RoutedExpertTables {
    expert_format: RoutedFormat,
    up_format: Option<IqFormat>,
    down_format: RoutedFormat,
    iq_q8_decode: bool,
    has_scales: bool,
    has_meta: bool,
    has_tensor_scales: bool,
    gu_data_ptrs: Vec<u8>,
    gu_scale_ptrs: Vec<u8>,
    gu_meta_ptrs: Vec<u8>,
    gu_tensor_scales: Vec<u8>,
    down_data_ptrs: Vec<u8>,
    down_scale_ptrs: Vec<u8>,
    down_meta_ptrs: Vec<u8>,
    down_tensor_scales: Vec<u8>,
    gu_splits: Vec<u8>,
    down_splits: Vec<u8>,
    cold_experts: Vec<ColdExpert>,
    slot_sizes: [usize; 6],
}

impl RoutedExpertTables {
    fn with_capacity(routed_experts: usize) -> Self {
        Self {
            expert_format: RoutedFormat::Linear(WeightFormat::Bf16),
            up_format: None,
            down_format: RoutedFormat::Linear(WeightFormat::Bf16),
            iq_q8_decode: false,
            has_scales: false,
            has_meta: false,
            has_tensor_scales: false,
            gu_data_ptrs: Vec::with_capacity(routed_experts * 8),
            gu_scale_ptrs: Vec::with_capacity(routed_experts * 8),
            gu_meta_ptrs: Vec::with_capacity(routed_experts * 8),
            gu_tensor_scales: Vec::with_capacity(routed_experts * 8),
            down_data_ptrs: Vec::with_capacity(routed_experts * 8),
            down_scale_ptrs: Vec::with_capacity(routed_experts * 8),
            down_meta_ptrs: Vec::with_capacity(routed_experts * 8),
            down_tensor_scales: Vec::with_capacity(routed_experts * 4),
            gu_splits: Vec::new(),
            down_splits: Vec::new(),
            cold_experts: Vec::new(),
            slot_sizes: [0usize; 6],
        }
    }

    fn push_expert(
        &mut self,
        index: usize,
        name: &str,
        gu: &LinearWeights,
        dn: &LinearWeights,
    ) -> Result<()> {
        if index == 0 {
            self.expert_format = RoutedFormat::Linear(gu.format);
            self.down_format = RoutedFormat::Linear(dn.format);
        }
        if RoutedFormat::Linear(gu.format) != self.expert_format || dn.format != gu.format {
            return Err(EngineError::InvalidWeight {
                name: name.to_owned(),
                detail: "routed experts in a layer must share one weight format".to_owned(),
            });
        }
        self.has_scales |= gu.scales.is_some() || dn.scales.is_some();
        self.has_meta |= gu.zeros_or_meta.is_some() || dn.zeros_or_meta.is_some();
        self.has_tensor_scales |= gu.format == WeightFormat::Nvfp4;

        push_ptr(&mut self.gu_data_ptrs, gu.data.0);
        push_ptr(&mut self.gu_scale_ptrs, gu.scales.map_or(0, |p| p.0));
        push_ptr(&mut self.gu_meta_ptrs, gu.zeros_or_meta.map_or(0, |p| p.0));
        self.gu_tensor_scales
            .extend_from_slice(&gu.tensor_scale.to_le_bytes());
        self.gu_tensor_scales
            .extend_from_slice(&gu.tensor_scale_hi.to_le_bytes());

        push_ptr(&mut self.down_data_ptrs, dn.data.0);
        push_ptr(&mut self.down_scale_ptrs, dn.scales.map_or(0, |p| p.0));
        push_ptr(
            &mut self.down_meta_ptrs,
            dn.zeros_or_meta.map_or(0, |p| p.0),
        );
        self.down_tensor_scales
            .extend_from_slice(&dn.tensor_scale.to_le_bytes());
        Ok(())
    }

    fn record_tiered(&mut self, cold: ColdExpert) {
        let sizes = [
            cold.gu_data.bytes(),
            cold.gu_scales.as_ref().map_or(0, Region::bytes),
            cold.gu_meta.as_ref().map_or(0, Region::bytes),
            cold.down_data.bytes(),
            cold.down_scales.as_ref().map_or(0, Region::bytes),
            cold.down_meta.as_ref().map_or(0, Region::bytes),
        ];
        for (dst, src) in self.slot_sizes.iter_mut().zip(sizes) {
            *dst = (*dst).max(src);
        }
        self.cold_experts.push(cold);
    }
}

fn push_ptr(dst: &mut Vec<u8>, ptr: u64) {
    dst.extend_from_slice(&ptr.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn load_routed_experts(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    h: usize,
    routed_experts: usize,
    expert_inter: usize,
    expert_pool: Pool,
    tiered_experts: bool,
    iq: Option<IqProjections>,
) -> Result<RoutedExpertTables> {
    let fused_gu = format!("{p}.mlp.experts.gate_up_proj");
    if iq.is_some() || model.weights.contains(&fused_gu) {
        return load_fused_routed_experts(
            model,
            arenas,
            p,
            h,
            routed_experts,
            expert_inter,
            expert_pool,
            tiered_experts,
            iq,
        );
    }

    let mut out = RoutedExpertTables::with_capacity(routed_experts);
    for e in 0..routed_experts {
        let ep = format!("{p}.mlp.experts.{e}");
        let (gu_w, gu_data, gu_scales, gu_meta) =
            upload_gate_up_linear(model, arenas, expert_pool, &ep, expert_inter, h)?;
        let (dn_w, down_data, down_scales, down_meta) = upload_linear(
            model,
            arenas,
            expert_pool,
            &format!("{ep}.down_proj.weight"),
            h,
            expert_inter,
        )?;
        out.push_expert(e, &ep, &gu_w, &dn_w)?;
        if tiered_experts {
            out.record_tiered(ColdExpert {
                gu_data,
                gu_scales,
                gu_meta,
                down_data,
                down_scales,
                down_meta,
            });
        }
    }
    Ok(out)
}

/// Uploads each fused tensor once and builds expert pointers from its physical expert stride.
#[allow(clippy::too_many_arguments)]
fn load_fused_routed_experts(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    h: usize,
    routed_experts: usize,
    expert_inter: usize,
    expert_pool: Pool,
    tiered_experts: bool,
    iq: Option<IqProjections>,
) -> Result<RoutedExpertTables> {
    if let Some(formats) = iq
        && formats.gate_up.is_neuron_split()
    {
        return load_neuron_split_routed_experts(
            model,
            arenas,
            p,
            routed_experts,
            expert_pool,
            tiered_experts,
            formats,
        );
    }
    let (keys, dtype, shapes, element_bytes) = match iq {
        Some(formats) => (
            formats.tensor_keys(),
            Dtype::U8,
            formats.shapes(routed_experts as u32, h as u32, expert_inter as u32)?,
            1,
        ),
        None => (
            ["gate_up_proj", "down_proj"],
            Dtype::Bf16,
            [
                vec![routed_experts as u64, (2 * expert_inter) as u64, h as u64],
                vec![routed_experts as u64, h as u64, expert_inter as u64],
            ],
            2,
        ),
    };
    let gu_name = format!("{p}.mlp.experts.{}", keys[0]);
    let dn_name = format!("{p}.mlp.experts.{}", keys[1]);
    let (gu_info, gu_bytes) = model
        .weights
        .tensor(&gu_name)
        .ok_or_else(|| EngineError::MissingWeight(gu_name.clone()))?;
    let (dn_info, dn_bytes) = model
        .weights
        .tensor(&dn_name)
        .ok_or_else(|| EngineError::MissingWeight(dn_name.clone()))?;
    if gu_info.dtype != dtype || dn_info.dtype != dtype {
        return Err(EngineError::InvalidWeight {
            name: gu_name,
            detail: format!(
                "expected {dtype:?} fused experts, got {:?}/{:?}",
                gu_info.dtype, dn_info.dtype
            ),
        });
    }
    check_shape_and_bytes(
        &gu_name,
        &gu_info.shape,
        &shapes[0],
        gu_bytes.len(),
        element_bytes,
    )?;
    check_shape_and_bytes(
        &dn_name,
        &dn_info.shape,
        &shapes[1],
        dn_bytes.len(),
        element_bytes,
    )?;

    let gu_stride = gu_bytes.len() / routed_experts;
    let dn_stride = dn_bytes.len() / routed_experts;
    let gu_reg = arenas.reserve(expert_pool, gu_bytes.len())?;
    gu_reg.write_from_host(gu_bytes)?;
    let dn_reg = arenas.reserve(expert_pool, dn_bytes.len())?;
    dn_reg.write_from_host(dn_bytes)?;

    let mut out = RoutedExpertTables::with_capacity(routed_experts);
    if let Some(formats) = iq {
        out.expert_format = if formats.is_w3() {
            RoutedFormat::W3(formats.gate_up)
        } else {
            RoutedFormat::Ggml(formats.gate_up)
        };
        out.up_format = formats.up;
        out.down_format = if formats.is_w3() {
            RoutedFormat::W3(formats.down)
        } else {
            RoutedFormat::Ggml(formats.down)
        };
        out.iq_q8_decode = formats.q8_decode;
    }
    for e in 0..routed_experts {
        let gu_sub = gu_reg.subregion(e * gu_stride, gu_stride)?;
        let dn_sub = dn_reg.subregion(e * dn_stride, dn_stride)?;
        push_ptr(&mut out.gu_data_ptrs, gu_sub.device_ptr().0);
        push_ptr(&mut out.down_data_ptrs, dn_sub.device_ptr().0);
        if tiered_experts {
            out.record_tiered(ColdExpert {
                gu_data: gu_sub,
                gu_scales: None,
                gu_meta: None,
                down_data: dn_sub,
                down_scales: None,
                down_meta: None,
            });
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn load_neuron_split_routed_experts(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    routed_experts: usize,
    expert_pool: Pool,
    tiered_experts: bool,
    formats: IqProjections,
) -> Result<RoutedExpertTables> {
    let is_v3 = formats.gate_up.is_neuron_split_v3();
    let splits_name = format!("{p}.mlp.experts.ion_splits");
    let gu_name = format!("{p}.mlp.experts.ion_gate_up");
    let dn_name = format!("{p}.mlp.experts.ion_down");
    let (sp_info, sp_bytes) = model
        .weights
        .tensor(&splits_name)
        .ok_or_else(|| EngineError::MissingWeight(splits_name.clone()))?;
    let (gu_info, gu_bytes) = model
        .weights
        .tensor(&gu_name)
        .ok_or_else(|| EngineError::MissingWeight(gu_name.clone()))?;
    let (dn_info, dn_bytes) = model
        .weights
        .tensor(&dn_name)
        .ok_or_else(|| EngineError::MissingWeight(dn_name.clone()))?;
    if sp_info.dtype != Dtype::U8 || gu_info.dtype != Dtype::U8 || dn_info.dtype != Dtype::U8 {
        return Err(EngineError::InvalidWeight {
            name: splits_name,
            detail: "expected U8 tensors for neuron-split routed experts".into(),
        });
    }
    let split_cols = if is_v3 { 3 } else { 2 };
    if sp_bytes.len() != routed_experts * split_cols {
        return Err(EngineError::InvalidWeight {
            name: splits_name,
            detail: format!(
                "expected {} split bytes, got {}",
                routed_experts * split_cols,
                sp_bytes.len()
            ),
        });
    }

    let mut gu_splits = Vec::with_capacity(routed_experts * if is_v3 { 2 } else { 1 });
    let mut dn_splits = Vec::with_capacity(routed_experts);
    let mut gu_offsets = Vec::with_capacity(routed_experts);
    let mut dn_offsets = Vec::with_capacity(routed_experts);
    let mut gu_total = 0usize;
    let mut dn_total = 0usize;
    if is_v3 {
        for (e, triple) in sp_bytes.chunks_exact(3).enumerate() {
            let (s_g, s_u, s_d) = (triple[0], triple[1], triple[2]);
            if s_g > NEURON_SPLIT_MAX_CHUNKS
                || s_u > NEURON_SPLIT_MAX_CHUNKS
                || s_d > NEURON_SPLIT_MAX_CHUNKS
            {
                return Err(EngineError::InvalidWeight {
                    name: splits_name,
                    detail: format!("expert {e} has invalid v3 split ({s_g}, {s_u}, {s_d})"),
                });
            }
            let gu_len = (neuron_split_bank_bytes(s_g) + neuron_split_bank_bytes(s_u)) as usize;
            let dn_len = neuron_split_bank_bytes(s_d) as usize;
            gu_splits.push(s_g);
            gu_splits.push(s_u);
            dn_splits.push(s_d);
            gu_offsets.push((gu_total, gu_len));
            dn_offsets.push((dn_total, dn_len));
            gu_total += gu_len;
            dn_total += dn_len;
        }
    } else {
        for (e, pair) in sp_bytes.chunks_exact(2).enumerate() {
            let s_gu = pair[0];
            let s_dn = pair[1];
            if s_gu > NEURON_SPLIT_MAX_CHUNKS || s_dn > NEURON_SPLIT_MAX_CHUNKS {
                return Err(EngineError::InvalidWeight {
                    name: splits_name,
                    detail: format!("expert {e} has invalid split ({s_gu}, {s_dn})"),
                });
            }
            let gu_len = (2 * neuron_split_bank_bytes(s_gu)) as usize;
            let dn_len = neuron_split_bank_bytes(s_dn) as usize;
            gu_splits.push(s_gu);
            dn_splits.push(s_dn);
            gu_offsets.push((gu_total, gu_len));
            dn_offsets.push((dn_total, dn_len));
            gu_total += gu_len;
            dn_total += dn_len;
        }
    }
    if gu_bytes.len() != gu_total || dn_bytes.len() != dn_total {
        return Err(EngineError::InvalidWeight {
            name: gu_name,
            detail: format!(
                "neuron-split bank size mismatch: expected ({gu_total}, {dn_total}), got ({}, {})",
                gu_bytes.len(),
                dn_bytes.len()
            ),
        });
    }

    let gu_reg = arenas.reserve(expert_pool, gu_bytes.len())?;
    gu_reg.write_from_host(gu_bytes)?;
    let dn_reg = arenas.reserve(expert_pool, dn_bytes.len())?;
    dn_reg.write_from_host(dn_bytes)?;

    let mut out = RoutedExpertTables::with_capacity(routed_experts);
    out.expert_format = RoutedFormat::W3(formats.gate_up);
    out.down_format = RoutedFormat::W3(formats.down);
    out.gu_splits = gu_splits;
    out.down_splits = dn_splits;
    if is_v3 {
        let scales_name = format!("{p}.mlp.experts.ion_bank_scales");
        let (sc_info, sc_bytes) = model
            .weights
            .tensor(&scales_name)
            .ok_or_else(|| EngineError::MissingWeight(scales_name.clone()))?;
        if sc_info.dtype != Dtype::F32 || sc_bytes.len() != routed_experts * 3 * 4 {
            return Err(EngineError::InvalidWeight {
                name: scales_name,
                detail: format!(
                    "expected {} F32 bank scale bytes, got {:?} ({} bytes)",
                    routed_experts * 3 * 4,
                    sc_info.dtype,
                    sc_bytes.len()
                ),
            });
        }
        out.has_tensor_scales = true;
        for triple in sc_bytes.chunks_exact(12) {
            out.gu_tensor_scales.extend_from_slice(&triple[0..8]);
            out.down_tensor_scales.extend_from_slice(&triple[8..12]);
        }
    }
    for e in 0..routed_experts {
        let (gu_off, gu_len) = gu_offsets[e];
        let (dn_off, dn_len) = dn_offsets[e];
        let gu_sub = gu_reg.subregion(gu_off, gu_len)?;
        let dn_sub = dn_reg.subregion(dn_off, dn_len)?;
        push_ptr(&mut out.gu_data_ptrs, gu_sub.device_ptr().0);
        push_ptr(&mut out.down_data_ptrs, dn_sub.device_ptr().0);
        if tiered_experts {
            out.record_tiered(ColdExpert {
                gu_data: gu_sub,
                gu_scales: None,
                gu_meta: None,
                down_data: dn_sub,
                down_scales: None,
                down_meta: None,
            });
        }
    }
    Ok(out)
}

fn load_shared_expert(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    h: usize,
    shared_inter: usize,
    dense_pool: Pool,
) -> Result<Option<SharedExpertWeights>> {
    if shared_inter == 0 {
        return Ok(None);
    }
    let sp = format!("{p}.mlp.shared_expert");
    Ok(Some(SharedExpertWeights {
        gate_up: upload_gate_up_linear(model, arenas, dense_pool, &sp, shared_inter, h)?.0,
        down: upload_linear(
            model,
            arenas,
            dense_pool,
            &format!("{sp}.down_proj.weight"),
            h,
            shared_inter,
        )?
        .0,
        gate: upload_linear(
            model,
            arenas,
            dense_pool,
            &format!("{p}.mlp.shared_expert_gate.weight"),
            1,
            h,
        )?
        .0,
    }))
}

fn upload_optional_table(
    arenas: &mut WeightArenas,
    pool: Pool,
    enabled: bool,
    bytes: &[u8],
) -> Result<Option<Region>> {
    if !enabled {
        return Ok(None);
    }
    let reg = arenas.reserve(pool, bytes.len())?;
    reg.write_from_host(bytes)?;
    Ok(Some(reg))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn load_moe(
    model: &Model,
    arenas: &mut WeightArenas,
    p: &str,
    dense_pool: Pool,
    h: usize,
    routed_experts: usize,
    expert_inter: usize,
    shared_inter: usize,
    tiered_experts: bool,
    iq: Option<IqProjections>,
) -> Result<(
    MoeWeights,
    Vec<ColdExpert>,
    Option<LayerExpertTables>,
    [usize; 6],
)> {
    let router = upload_linear(
        model,
        arenas,
        dense_pool,
        &format!("{p}.mlp.gate.weight"),
        routed_experts,
        h,
    )?
    .0;
    let expert_pool = if tiered_experts {
        Pool::PinnedHost
    } else {
        dense_pool
    };
    let routed = load_routed_experts(
        model,
        arenas,
        p,
        h,
        routed_experts,
        expert_inter,
        expert_pool,
        tiered_experts,
        iq,
    )?;
    let shared = load_shared_expert(model, arenas, p, h, shared_inter, dense_pool)?;

    let gu_data_reg = upload_optional_table(arenas, dense_pool, true, &routed.gu_data_ptrs)?
        .expect("always enabled");
    let gu_scale_reg =
        upload_optional_table(arenas, dense_pool, routed.has_scales, &routed.gu_scale_ptrs)?;
    let gu_meta_reg =
        upload_optional_table(arenas, dense_pool, routed.has_meta, &routed.gu_meta_ptrs)?;
    let gu_ts_reg = upload_optional_table(
        arenas,
        dense_pool,
        routed.has_tensor_scales,
        &routed.gu_tensor_scales,
    )?;
    let dn_data_reg = upload_optional_table(arenas, dense_pool, true, &routed.down_data_ptrs)?
        .expect("always enabled");
    let dn_scale_reg = upload_optional_table(
        arenas,
        dense_pool,
        routed.has_scales,
        &routed.down_scale_ptrs,
    )?;
    let dn_meta_reg =
        upload_optional_table(arenas, dense_pool, routed.has_meta, &routed.down_meta_ptrs)?;
    let dn_ts_reg = upload_optional_table(
        arenas,
        dense_pool,
        routed.has_tensor_scales,
        &routed.down_tensor_scales,
    )?;
    let gu_splits_reg = upload_optional_table(
        arenas,
        dense_pool,
        !routed.gu_splits.is_empty(),
        &routed.gu_splits,
    )?;
    let dn_splits_reg = upload_optional_table(
        arenas,
        dense_pool,
        !routed.down_splits.is_empty(),
        &routed.down_splits,
    )?;

    let moe = MoeWeights {
        router,
        expert_format: routed.expert_format,
        up_format: routed.up_format,
        down_format: routed.down_format,
        iq_q8_decode: routed.iq_q8_decode,
        gu_data_ptrs: gu_data_reg.device_ptr(),
        gu_scale_ptrs: gu_scale_reg.as_ref().map(Region::device_ptr),
        gu_meta_ptrs: gu_meta_reg.as_ref().map(Region::device_ptr),
        gu_tensor_scales: gu_ts_reg.as_ref().map(Region::device_ptr),
        down_data_ptrs: dn_data_reg.device_ptr(),
        down_scale_ptrs: dn_scale_reg.as_ref().map(Region::device_ptr),
        down_meta_ptrs: dn_meta_reg.as_ref().map(Region::device_ptr),
        down_tensor_scales: dn_ts_reg.as_ref().map(Region::device_ptr),
        gu_splits: gu_splits_reg.as_ref().map(Region::device_ptr),
        down_splits: dn_splits_reg.as_ref().map(Region::device_ptr),
        shared,
    };

    let tables = tiered_experts.then_some(LayerExpertTables {
        gu_data_ptrs: gu_data_reg,
        gu_scale_ptrs: gu_scale_reg,
        gu_meta_ptrs: gu_meta_reg,
        down_data_ptrs: dn_data_reg,
        down_scale_ptrs: dn_scale_reg,
        down_meta_ptrs: dn_meta_reg,
    });

    Ok((moe, routed.cold_experts, tables, routed.slot_sizes))
}

/// Reads a scalar (`[]` or `[1]`) F32 tensor value from the checkpoint.
fn read_scalar_f32(model: &Model, name: &str) -> Result<Option<f32>> {
    let Some((info, bytes)) = model.weights.tensor(name) else {
        return Ok(None);
    };
    if info.dtype != Dtype::F32 || bytes.len() != 4 {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected scalar F32, got {:?}", info.dtype),
        });
    }
    let val = f32::from_le_bytes(bytes.try_into().unwrap());
    if !val.is_finite() {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("non-finite scale value {val}"),
        });
    }
    Ok(Some(val))
}

struct Nvfp4Parts<'a> {
    data: &'a [u8],
    scales: &'a [u8],
    tensor_scale: f32,
}

/// Resolves NVFP4 packed weights, FP8 E4M3 group-16 scales, and the multiplicative
/// per-tensor scale for either `compressed-tensors` (`.weight_packed` +
/// `.weight_global_scale`, inverted as `1.0 / global_scale`) or ModelOpt
/// (`.weight` U8 + `.weight_scale_2`).
fn resolve_nvfp4_parts<'a>(
    model: &'a Model,
    base: &str,
    out_features: usize,
    in_features: usize,
) -> Result<Option<Nvfp4Parts<'a>>> {
    let packed_name = format!("{base}.weight_packed");
    let plain_name = format!("{base}.weight");
    let (data_name, data_info, data_bytes, is_compressed) =
        if let Some((info, bytes)) = model.weights.tensor(&packed_name) {
            (packed_name, info, bytes, true)
        } else if let Some((info, bytes)) = model.weights.tensor(&plain_name)
            && info.dtype == Dtype::U8
        {
            (plain_name, info, bytes, false)
        } else {
            return Ok(None);
        };

    if data_info.dtype != Dtype::U8 {
        return Err(EngineError::InvalidWeight {
            name: data_name,
            detail: format!("expected U8 NVFP4 weights, got {:?}", data_info.dtype),
        });
    }
    let k_packed = in_features.div_ceil(2) as u64;
    check_shape_and_bytes(
        &data_name,
        &data_info.shape,
        &[out_features as u64, k_packed],
        data_bytes.len(),
        1,
    )?;

    let scale_name = format!("{base}.weight_scale");
    let (s_info, s_bytes) = model
        .weights
        .tensor(&scale_name)
        .ok_or_else(|| EngineError::MissingWeight(scale_name.clone()))?;
    let groups = in_features.div_ceil(16) as u64;
    if s_info.dtype != Dtype::F8E4M3 && s_info.dtype != Dtype::U8 {
        return Err(EngineError::InvalidWeight {
            name: scale_name,
            detail: format!("expected F8E4M3 or U8 scale, got {:?}", s_info.dtype),
        });
    }
    check_shape_and_bytes(
        &scale_name,
        &s_info.shape,
        &[out_features as u64, groups],
        s_bytes.len(),
        1,
    )?;

    let tensor_scale = if is_compressed {
        let g_name = format!("{base}.weight_global_scale");
        let global_scale = read_scalar_f32(model, &g_name)?
            .ok_or_else(|| EngineError::MissingWeight(g_name.clone()))?;
        if global_scale <= 0.0 {
            return Err(EngineError::InvalidWeight {
                name: g_name,
                detail: format!("expected positive weight_global_scale, got {global_scale}"),
            });
        }
        1.0 / global_scale
    } else {
        read_scalar_f32(model, &format!("{base}.weight_scale_2"))?.unwrap_or(1.0)
    };

    Ok(Some(Nvfp4Parts {
        data: data_bytes,
        scales: s_bytes,
        tensor_scale,
    }))
}

/// Uploads a HyperConnections `in_down` (`[256, 8192]`) or `in_up` (`[8192, 256]`) matrix,
/// quantizing BF16 weights on the fly to FP8 E4M3fn Block-128 when `arenas.fp8_hyperconn()` is set.
fn upload_hyperconn_linear(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    out_features: usize,
    in_features: usize,
) -> Result<LinearWeights> {
    if arenas.fp8_hyperconn()
        && matches!((out_features, in_features), (256, 8192) | (8192, 256))
        && let Some((info, bytes)) = model.weights.tensor(name)
        && info.dtype == Dtype::Bf16
        && info.shape == [out_features as u64, in_features as u64]
    {
        let (fp8_data, scale_bytes) =
            quantize_bf16_to_fp8_block128(bytes, out_features, in_features);
        let data_reg = arenas.reserve(pool, fp8_data.len())?;
        data_reg.write_from_host(&fp8_data)?;
        let scale_reg = arenas.reserve(pool, scale_bytes.len())?;
        scale_reg.write_from_host(&scale_bytes)?;
        return Ok(LinearWeights {
            layout: LinearLayout::RowMajor,
            format: WeightFormat::Fp8Block128,
            out_features,
            in_features,
            data: data_reg.device_ptr(),
            scales: Some(scale_reg.device_ptr()),
            zeros_or_meta: None,
            tensor_scale: 1.0,
            tensor_scale_hi: 1.0,
        });
    }
    Ok(upload_linear(model, arenas, pool, name, out_features, in_features)?.0)
}

#[inline]
fn f32_to_fp8_e4m3fn(v: f32) -> u8 {
    if !v.is_finite() {
        return 0x7E;
    }
    let clamped = v.clamp(-448.0, 448.0);
    let sign = if clamped.is_sign_negative() {
        0x80u8
    } else {
        0u8
    };
    let a = clamped.abs();
    if a == 0.0 {
        return 0;
    }
    if a < 0.015625 {
        let q = (a * 512.0).round_ties_even() as u8;
        return sign | q.min(8);
    }
    let bits = a.to_bits();
    let mut exp = (((bits >> 23) & 0xFF) as i32) - 127 + 7;
    let mant = bits & 0x007F_FFFF;
    let mut m3 = mant >> 20;
    let rem = mant & 0x000F_FFFF;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            exp += 1;
        }
    }
    if exp > 15 || (exp == 15 && m3 > 6) {
        return sign | 0x7E;
    }
    sign | ((exp as u8) << 3) | (m3 as u8)
}

/// Quantizes a row-major `[rows, cols]` BF16 matrix (`rows % 128 == 0, cols % 128 == 0`)
/// into FP8 E4M3fn weights `[rows, cols]` + FP32 `scale_inv[rows / 128, cols / 128]`.
fn quantize_bf16_to_fp8_block128(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    let r_blocks = rows / 128;
    let c_blocks = cols / 128;
    let mut out_fp8 = vec![0u8; rows * cols];
    let mut scales_f32 = vec![0.0f32; r_blocks * c_blocks];
    for rb in 0..r_blocks {
        let r0 = rb * 128;
        for cb in 0..c_blocks {
            let c0 = cb * 128;
            let mut max_abs = 0.0f32;
            for r in r0..r0 + 128 {
                let row_off = (r * cols + c0) * 2;
                let slice = &bf16_bytes[row_off..row_off + 256];
                for pair in slice.chunks_exact(2) {
                    let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
                    let a = f32::from_bits(bits).abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
            let scale = (max_abs / 448.0).max(1e-12);
            let inv_scale = 1.0 / scale;
            scales_f32[rb * c_blocks + cb] = scale;
            for r in r0..r0 + 128 {
                let src_off = (r * cols + c0) * 2;
                let dst_off = r * cols + c0;
                let src_slice = &bf16_bytes[src_off..src_off + 256];
                let dst_slice = &mut out_fp8[dst_off..dst_off + 128];
                for (dst, pair) in dst_slice.iter_mut().zip(src_slice.chunks_exact(2)) {
                    let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
                    *dst = f32_to_fp8_e4m3fn(f32::from_bits(bits) * inv_scale);
                }
            }
        }
    }
    let mut scale_bytes = Vec::with_capacity(scales_f32.len() * 4);
    for s in scales_f32 {
        scale_bytes.extend_from_slice(&s.to_le_bytes());
    }
    (out_fp8, scale_bytes)
}

#[allow(clippy::type_complexity)]
fn upload_linear(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    out_features: usize,
    in_features: usize,
) -> Result<(LinearWeights, Region, Option<Region>, Option<Region>)> {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    if let Some(parts) = resolve_nvfp4_parts(model, base, out_features, in_features)? {
        let layout = match arenas {
            WeightArenas::Discrete {
                tile_nvfp4: true, ..
            } => nvfp4_tile::layout(
                base,
                out_features,
                in_features,
                model.architecture.config().dense_fp4_residual_m8,
            ),
            _ => LinearLayout::RowMajor,
        };
        let packed = (layout != LinearLayout::RowMajor)
            .then(|| nvfp4_tile::pack(&parts, out_features, in_features, layout));
        let (data, scales) = match &packed {
            Some((data, scales)) => (data.as_slice(), scales.as_deref()),
            None => (parts.data, Some(parts.scales)),
        };
        let data_reg = arenas.reserve(pool, data.len())?;
        data_reg.write_from_host(data)?;
        let scale_reg = if let Some(scales) = scales {
            let region = arenas.reserve(pool, scales.len())?;
            region.write_from_host(scales)?;
            Some(region)
        } else {
            None
        };
        let w = LinearWeights {
            layout,
            format: WeightFormat::Nvfp4,
            out_features,
            in_features,
            data: data_reg.device_ptr(),
            scales: scale_reg.as_ref().map(Region::device_ptr),
            zeros_or_meta: None,
            tensor_scale: parts.tensor_scale,
            tensor_scale_hi: parts.tensor_scale,
        };
        return Ok((w, data_reg, scale_reg, None));
    }

    if let Some((info, bytes)) = model.weights.tensor(name) {
        return match info.dtype {
            Dtype::Bf16 => {
                check_shape_and_bytes(
                    name,
                    &info.shape,
                    &[out_features as u64, in_features as u64],
                    bytes.len(),
                    2,
                )?;
                let data_reg = arenas.reserve(pool, bytes.len())?;
                data_reg.write_from_host(bytes)?;
                let w = LinearWeights {
                    layout: LinearLayout::RowMajor,
                    format: WeightFormat::Bf16,
                    out_features,
                    in_features,
                    data: data_reg.device_ptr(),
                    scales: None,
                    zeros_or_meta: None,
                    tensor_scale: 1.0,
                    tensor_scale_hi: 1.0,
                };
                Ok((w, data_reg, None, None))
            }
            Dtype::F8E4M3 => {
                check_shape_and_bytes(
                    name,
                    &info.shape,
                    &[out_features as u64, in_features as u64],
                    bytes.len(),
                    1,
                )?;
                let scale_name = format!("{name}_scale_inv");
                let (s_info, s_bytes) = model
                    .weights
                    .tensor(&scale_name)
                    .ok_or_else(|| EngineError::MissingWeight(scale_name.clone()))?;
                let shape = fp8_scale_shape(out_features as u64, in_features as u64);
                if s_info.dtype != Dtype::F32 {
                    return Err(EngineError::InvalidWeight {
                        name: scale_name,
                        detail: format!("expected F32, got {:?}", s_info.dtype),
                    });
                }
                check_shape_and_bytes(&scale_name, &s_info.shape, &shape, s_bytes.len(), 4)?;

                let data_reg = arenas.reserve(pool, bytes.len())?;
                data_reg.write_from_host(bytes)?;
                let scale_reg = arenas.reserve(pool, s_bytes.len())?;
                scale_reg.write_from_host(s_bytes)?;
                let w = LinearWeights {
                    layout: LinearLayout::RowMajor,
                    format: WeightFormat::Fp8Block128,
                    out_features,
                    in_features,
                    data: data_reg.device_ptr(),
                    scales: Some(scale_reg.device_ptr()),
                    zeros_or_meta: None,
                    tensor_scale: 1.0,
                    tensor_scale_hi: 1.0,
                };
                Ok((w, data_reg, Some(scale_reg), None))
            }
            ref other => Err(EngineError::InvalidWeight {
                name: name.to_owned(),
                detail: format!("unsupported linear weight dtype {other:?}"),
            }),
        };
    }

    // AWQ INT4 checkpoints: supports both row-packed (`[out, ceil(in/8)]` I32 +
    // `[out, groups]` F16 scales + U8 zeros) and standard AutoAWQ GEMM layout
    // (`[in, ceil(out/8)]` I32 + `[groups, out]` F16 scales + `[groups, ceil(out/8)]`
    // I32 packed zeros, repacked cleanly on load, F25).
    let qw_name = format!("{base}.qweight");
    let (qw_info, qw_bytes) = model
        .weights
        .tensor(&qw_name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if qw_info.dtype != Dtype::I32 {
        return Err(EngineError::InvalidWeight {
            name: qw_name,
            detail: format!("expected I32 qweight, got {:?}", qw_info.dtype),
        });
    }
    let sc_name = format!("{base}.scales");
    let (sc_info, sc_bytes) = model
        .weights
        .tensor(&sc_name)
        .ok_or_else(|| EngineError::MissingWeight(sc_name.clone()))?;
    if sc_info.dtype != Dtype::F16 {
        return Err(EngineError::InvalidWeight {
            name: sc_name,
            detail: format!("expected F16 scales, got {:?}", sc_info.dtype),
        });
    }
    let zp_name = format!("{base}.qzeros");
    let (zp_info, zp_bytes) = model
        .weights
        .tensor(&zp_name)
        .ok_or_else(|| EngineError::MissingWeight(zp_name.clone()))?;

    let k_words = in_features.div_ceil(8);
    let out_words = out_features.div_ceil(8);
    let groups = in_features.div_ceil(128);

    let (row_qw, row_sc, row_zp) =
        if qw_info.shape == [in_features as u64, out_words as u64] && zp_info.dtype == Dtype::I32 {
            // Standard AutoAWQ GEMM layout: repack along row/K into our kernel's row-packed layout.
            check_shape_and_bytes(
                &qw_name,
                &qw_info.shape,
                &[in_features as u64, out_words as u64],
                qw_bytes.len(),
                4,
            )?;
            check_shape_and_bytes(
                &sc_name,
                &sc_info.shape,
                &[groups as u64, out_features as u64],
                sc_bytes.len(),
                2,
            )?;
            check_shape_and_bytes(
                &zp_name,
                &zp_info.shape,
                &[groups as u64, out_words as u64],
                zp_bytes.len(),
                4,
            )?;
            repack_autoawq_gemm(
                qw_bytes,
                sc_bytes,
                zp_bytes,
                in_features,
                out_features,
                groups,
            )
        } else {
            check_shape_and_bytes(
                &qw_name,
                &qw_info.shape,
                &[out_features as u64, k_words as u64],
                qw_bytes.len(),
                4,
            )?;
            check_shape_and_bytes(
                &sc_name,
                &sc_info.shape,
                &[out_features as u64, groups as u64],
                sc_bytes.len(),
                2,
            )?;
            if zp_info.dtype != Dtype::U8 {
                return Err(EngineError::InvalidWeight {
                    name: zp_name,
                    detail: format!("expected U8 qzeros, got {:?}", zp_info.dtype),
                });
            }
            check_shape_and_bytes(
                &zp_name,
                &zp_info.shape,
                &[out_features as u64, groups as u64],
                zp_bytes.len(),
                1,
            )?;
            (qw_bytes.to_vec(), sc_bytes.to_vec(), zp_bytes.to_vec())
        };

    let data_reg = arenas.reserve(pool, row_qw.len())?;
    data_reg.write_from_host(&row_qw)?;
    let scale_reg = arenas.reserve(pool, row_sc.len())?;
    scale_reg.write_from_host(&row_sc)?;
    let zp_reg = arenas.reserve(pool, row_zp.len())?;
    zp_reg.write_from_host(&row_zp)?;
    let w = LinearWeights {
        layout: LinearLayout::RowMajor,
        format: WeightFormat::Int4Awq,
        out_features,
        in_features,
        data: data_reg.device_ptr(),
        scales: Some(scale_reg.device_ptr()),
        zeros_or_meta: Some(zp_reg.device_ptr()),
        tensor_scale: 1.0,
        tensor_scale_hi: 1.0,
    };
    Ok((w, data_reg, Some(scale_reg), Some(zp_reg)))
}

/// Uploads a `gate_up` projection whether stored fused (`{prefix}.gate_up_proj`)
/// or split (`{prefix}.gate_proj` + `{prefix}.up_proj`, as in official
/// Qwen4-35B-A3B FP8 and NVFP4 checkpoints, F18).
fn upload_gate_up_linear(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    prefix: &str,
    inter: usize,
    in_features: usize,
) -> Result<(LinearWeights, Region, Option<Region>, Option<Region>)> {
    let fused_name = format!("{prefix}.gate_up_proj.weight");
    let fused_packed = format!("{prefix}.gate_up_proj.weight_packed");
    let fused_awq = format!("{prefix}.gate_up_proj.qweight");
    if model.weights.contains(&fused_name)
        || model.weights.contains(&fused_packed)
        || model.weights.contains(&fused_awq)
    {
        return upload_linear(model, arenas, pool, &fused_name, 2 * inter, in_features);
    }

    // Split NVFP4 (`compressed-tensors` or ModelOpt) with independent gate/up tensor scales.
    let gate_base = format!("{prefix}.gate_proj");
    let up_base = format!("{prefix}.up_proj");
    if let Some(gate) = resolve_nvfp4_parts(model, &gate_base, inter, in_features)? {
        let up = resolve_nvfp4_parts(model, &up_base, inter, in_features)?
            .ok_or_else(|| EngineError::MissingWeight(format!("{up_base}.weight")))?;
        let mut combined = Vec::with_capacity(gate.data.len() + up.data.len());
        combined.extend_from_slice(gate.data);
        combined.extend_from_slice(up.data);
        let mut combined_sc = Vec::with_capacity(gate.scales.len() + up.scales.len());
        combined_sc.extend_from_slice(gate.scales);
        combined_sc.extend_from_slice(up.scales);
        let out_features = 2 * inter;
        let layout = match arenas {
            WeightArenas::Discrete {
                tile_nvfp4: true, ..
            } => nvfp4_tile::layout(
                prefix,
                out_features,
                in_features,
                model.architecture.config().dense_fp4_residual_m8,
            ),
            _ => LinearLayout::RowMajor,
        };
        let tiled = (layout != LinearLayout::RowMajor).then(|| {
            let parts = Nvfp4Parts {
                data: &combined,
                scales: &combined_sc,
                tensor_scale: gate.tensor_scale,
            };
            nvfp4_tile::pack(&parts, out_features, in_features, layout)
        });
        let (data_slice, scale_slice) = match &tiled {
            Some((d, sc)) => (d.as_slice(), sc.as_deref()),
            None => (combined.as_slice(), Some(combined_sc.as_slice())),
        };
        let data_reg = arenas.reserve(pool, data_slice.len())?;
        data_reg.write_from_host(data_slice)?;
        let scale_reg = if let Some(sc) = scale_slice {
            let reg = arenas.reserve(pool, sc.len())?;
            reg.write_from_host(sc)?;
            Some(reg)
        } else {
            None
        };
        return Ok((
            LinearWeights {
                layout,
                format: WeightFormat::Nvfp4,
                out_features,
                in_features,
                data: data_reg.device_ptr(),
                scales: scale_reg.as_ref().map(Region::device_ptr),
                zeros_or_meta: None,
                tensor_scale: gate.tensor_scale,
                tensor_scale_hi: up.tensor_scale,
            },
            data_reg,
            scale_reg,
            None,
        ));
    }

    let gate_name = format!("{gate_base}.weight");
    let up_name = format!("{up_base}.weight");
    let (g_info, g_bytes) = model
        .weights
        .tensor(&gate_name)
        .ok_or_else(|| EngineError::MissingWeight(gate_name.clone()))?;
    let (u_info, u_bytes) = model
        .weights
        .tensor(&up_name)
        .ok_or_else(|| EngineError::MissingWeight(up_name.clone()))?;
    if g_info.dtype != u_info.dtype {
        return Err(EngineError::InvalidWeight {
            name: prefix.to_owned(),
            detail: format!(
                "gate_proj ({:?}) and up_proj ({:?}) dtypes differ",
                g_info.dtype, u_info.dtype
            ),
        });
    }
    match g_info.dtype {
        Dtype::Bf16 => {
            check_shape_and_bytes(
                &gate_name,
                &g_info.shape,
                &[inter as u64, in_features as u64],
                g_bytes.len(),
                2,
            )?;
            check_shape_and_bytes(
                &up_name,
                &u_info.shape,
                &[inter as u64, in_features as u64],
                u_bytes.len(),
                2,
            )?;
            let mut combined = Vec::with_capacity(g_bytes.len() + u_bytes.len());
            combined.extend_from_slice(g_bytes);
            combined.extend_from_slice(u_bytes);
            let data_reg = arenas.reserve(pool, combined.len())?;
            data_reg.write_from_host(&combined)?;
            Ok((
                LinearWeights {
                    layout: LinearLayout::RowMajor,
                    format: WeightFormat::Bf16,
                    out_features: 2 * inter,
                    in_features,
                    data: data_reg.device_ptr(),
                    scales: None,
                    zeros_or_meta: None,
                    tensor_scale: 1.0,
                    tensor_scale_hi: 1.0,
                },
                data_reg,
                None,
                None,
            ))
        }
        Dtype::F8E4M3 => {
            check_shape_and_bytes(
                &gate_name,
                &g_info.shape,
                &[inter as u64, in_features as u64],
                g_bytes.len(),
                1,
            )?;
            check_shape_and_bytes(
                &up_name,
                &u_info.shape,
                &[inter as u64, in_features as u64],
                u_bytes.len(),
                1,
            )?;
            let g_sc_name = format!("{gate_name}_scale_inv");
            let u_sc_name = format!("{up_name}_scale_inv");
            let (gs_info, gs_bytes) = model
                .weights
                .tensor(&g_sc_name)
                .ok_or_else(|| EngineError::MissingWeight(g_sc_name.clone()))?;
            let (us_info, us_bytes) = model
                .weights
                .tensor(&u_sc_name)
                .ok_or_else(|| EngineError::MissingWeight(u_sc_name.clone()))?;
            let shape = fp8_scale_shape(inter as u64, in_features as u64);
            check_shape_and_bytes(&g_sc_name, &gs_info.shape, &shape, gs_bytes.len(), 4)?;
            check_shape_and_bytes(&u_sc_name, &us_info.shape, &shape, us_bytes.len(), 4)?;
            let mut combined = Vec::with_capacity(g_bytes.len() + u_bytes.len());
            combined.extend_from_slice(g_bytes);
            combined.extend_from_slice(u_bytes);
            let mut combined_sc = Vec::with_capacity(gs_bytes.len() + us_bytes.len());
            combined_sc.extend_from_slice(gs_bytes);
            combined_sc.extend_from_slice(us_bytes);
            let data_reg = arenas.reserve(pool, combined.len())?;
            data_reg.write_from_host(&combined)?;
            let scale_reg = arenas.reserve(pool, combined_sc.len())?;
            scale_reg.write_from_host(&combined_sc)?;
            Ok((
                LinearWeights {
                    layout: LinearLayout::RowMajor,
                    format: WeightFormat::Fp8Block128,
                    out_features: 2 * inter,
                    in_features,
                    data: data_reg.device_ptr(),
                    scales: Some(scale_reg.device_ptr()),
                    zeros_or_meta: None,
                    tensor_scale: 1.0,
                    tensor_scale_hi: 1.0,
                },
                data_reg,
                Some(scale_reg),
                None,
            ))
        }
        ref other => Err(EngineError::InvalidWeight {
            name: gate_name,
            detail: format!("unsupported split gate/up dtype {other:?}"),
        }),
    }
}

/// Converts standard AutoAWQ GEMM tensors (`qweight [in, out/8]` I32 with
/// AWQ nibble order `[0,2,4,6,1,3,5,7]`, `scales [groups, out]` F16,
/// `qzeros [groups, out/8]` I32) into row-major `[out, in/8]` I32 + `[out, groups]`
/// F16 scales + `[out, groups]` U8 zeros (F25).
fn repack_autoawq_gemm(
    qw_bytes: &[u8],
    sc_bytes: &[u8],
    zp_bytes: &[u8],
    in_features: usize,
    out_features: usize,
    groups: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let out_words = out_features.div_ceil(8);
    let k_words = in_features.div_ceil(8);

    let mut row_qw_words = vec![0u32; out_features * k_words];
    for k in 0..in_features {
        let kw = k >> 3;
        let k_shift = 4 * (k & 7);
        for ow in 0..out_words {
            let off = (k * out_words + ow) * 4;
            let word = u32::from_le_bytes(qw_bytes[off..off + 4].try_into().unwrap());
            for (slot, &logical_lane) in AWQ_ORDER.iter().enumerate() {
                let n = ow * 8 + logical_lane;
                if n < out_features {
                    let nib = (word >> (4 * slot)) & 0xFu32;
                    row_qw_words[n * k_words + kw] |= nib << k_shift;
                }
            }
        }
    }
    let mut row_qw = Vec::with_capacity(row_qw_words.len() * 4);
    for w in row_qw_words {
        row_qw.extend_from_slice(&w.to_le_bytes());
    }

    let mut row_sc = vec![0u8; out_features * groups * 2];
    for g in 0..groups {
        for n in 0..out_features {
            let src = (g * out_features + n) * 2;
            let dst = (n * groups + g) * 2;
            row_sc[dst] = sc_bytes[src];
            row_sc[dst + 1] = sc_bytes[src + 1];
        }
    }

    let mut row_zp = vec![0u8; out_features * groups];
    for g in 0..groups {
        for ow in 0..out_words {
            let off = (g * out_words + ow) * 4;
            let word = u32::from_le_bytes(zp_bytes[off..off + 4].try_into().unwrap());
            for (slot, &logical_lane) in AWQ_ORDER.iter().enumerate() {
                let n = ow * 8 + logical_lane;
                if n < out_features {
                    row_zp[n * groups + g] = ((word >> (4 * slot)) & 0xFu32) as u8;
                }
            }
        }
    }

    (row_qw, row_sc, row_zp)
}

fn check_shape_and_bytes(
    name: &str,
    actual_shape: &[u64],
    expected_shape: &[u64],
    actual_bytes: usize,
    elem_bytes: usize,
) -> Result<()> {
    if actual_shape != expected_shape {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected shape {expected_shape:?}, got {actual_shape:?}"),
        });
    }
    let expected_bytes = expected_shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|n| acc.checked_mul(n))
        })
        .and_then(|elems| elems.checked_mul(elem_bytes))
        .ok_or_else(|| EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: "shape byte count overflow".to_owned(),
        })?;
    if actual_bytes != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected {expected_bytes} bytes, got {actual_bytes}"),
        });
    }
    Ok(())
}

fn upload_raw(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    expected_dtype: Dtype,
    expected_shape: &[u64],
) -> Result<DevicePtr> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if info.dtype != expected_dtype {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected dtype {:?}, got {:?}", expected_dtype, info.dtype),
        });
    }
    let elem_bytes = expected_dtype.byte_size().unwrap_or(0);
    check_shape_and_bytes(name, &info.shape, expected_shape, bytes.len(), elem_bytes)?;
    let region = arenas.reserve(pool, bytes.len())?;
    region.write_from_host(bytes)?;
    Ok(region.device_ptr())
}

/// Uploads a BF16 `Qwen4MoeTextRMSNorm` weight shifted by `+1.0` (`output * (1.0 + weight)`).
fn upload_bf16_plus_one(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    expected_shape: &[u64],
) -> Result<DevicePtr> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if info.dtype != Dtype::Bf16 {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected dtype Bf16, got {:?}", info.dtype),
        });
    }
    check_shape_and_bytes(name, &info.shape, expected_shape, bytes.len(), 2)?;
    let mut shifted = Vec::with_capacity(bytes.len());
    for chunk in bytes.chunks_exact(2) {
        let v = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) + 1.0;
        shifted.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    let region = arenas.reserve(pool, shifted.len())?;
    region.write_from_host(&shifted)?;
    Ok(region.device_ptr())
}

/// Uploads an F32 or BF16 1D vector as F32 (`A_log` and `dt_bias` in official HF Qwen4 are BF16).
fn upload_f32_or_bf16_as_f32(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    expected_shape: &[u64],
) -> Result<DevicePtr> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    match info.dtype {
        Dtype::F32 => {
            check_shape_and_bytes(name, &info.shape, expected_shape, bytes.len(), 4)?;
            let region = arenas.reserve(pool, bytes.len())?;
            region.write_from_host(bytes)?;
            Ok(region.device_ptr())
        }
        Dtype::Bf16 => {
            check_shape_and_bytes(name, &info.shape, expected_shape, bytes.len(), 2)?;
            let mut f32_bytes = Vec::with_capacity(bytes.len() * 2);
            for chunk in bytes.chunks_exact(2) {
                let v = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                f32_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let region = arenas.reserve(pool, f32_bytes.len())?;
            region.write_from_host(&f32_bytes)?;
            Ok(region.device_ptr())
        }
        ref other => Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected F32 or Bf16, got {other:?}"),
        }),
    }
}

/// Uploads a raw tensor accepting any of `allowed_shapes` with identical flat byte layout.
fn upload_raw_shape_any(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    expected_dtype: Dtype,
    allowed_shapes: &[&[u64]],
) -> Result<DevicePtr> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if info.dtype != expected_dtype {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected dtype {:?}, got {:?}", expected_dtype, info.dtype),
        });
    }
    let elem_bytes = expected_dtype.byte_size().unwrap_or(0);
    if let Some(matched) = allowed_shapes.iter().find(|&&s| info.shape == s) {
        check_shape_and_bytes(name, &info.shape, matched, bytes.len(), elem_bytes)?;
        let region = arenas.reserve(pool, bytes.len())?;
        region.write_from_host(bytes)?;
        return Ok(region.device_ptr());
    }
    Err(EngineError::InvalidWeight {
        name: name.to_owned(),
        detail: format!("expected one of {allowed_shapes:?}, got {:?}", info.shape),
    })
}

/// Concatenates two BF16 linear matrices `[a_rows, cols]` + `[b_rows, cols]` along rows.
#[allow(clippy::too_many_arguments)]
fn upload_concat_bf16_rows(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    a_name: &str,
    b_name: &str,
    a_rows: usize,
    b_rows: usize,
    cols: usize,
) -> Result<LinearWeights> {
    let (a_info, a_bytes) = model
        .weights
        .tensor(a_name)
        .ok_or_else(|| EngineError::MissingWeight(a_name.to_owned()))?;
    let (b_info, b_bytes) = model
        .weights
        .tensor(b_name)
        .ok_or_else(|| EngineError::MissingWeight(b_name.to_owned()))?;
    if a_info.dtype != Dtype::Bf16 || b_info.dtype != Dtype::Bf16 {
        return Err(EngineError::InvalidWeight {
            name: a_name.to_owned(),
            detail: format!(
                "expected Bf16 for split linear concat, got {:?}/{:?}",
                a_info.dtype, b_info.dtype
            ),
        });
    }
    check_shape_and_bytes(
        a_name,
        &a_info.shape,
        &[a_rows as u64, cols as u64],
        a_bytes.len(),
        2,
    )?;
    check_shape_and_bytes(
        b_name,
        &b_info.shape,
        &[b_rows as u64, cols as u64],
        b_bytes.len(),
        2,
    )?;
    let mut joined = Vec::with_capacity(a_bytes.len() + b_bytes.len());
    joined.extend_from_slice(a_bytes);
    joined.extend_from_slice(b_bytes);
    let region = arenas.reserve(pool, joined.len())?;
    region.write_from_host(&joined)?;
    Ok(LinearWeights {
        layout: LinearLayout::RowMajor,
        format: WeightFormat::Bf16,
        out_features: a_rows + b_rows,
        in_features: cols,
        data: region.device_ptr(),
        scales: None,
        zeros_or_meta: None,
        tensor_scale: 1.0,
        tensor_scale_hi: 1.0,
    })
}

/// Splits a fused BF16 linear matrix `[q_rows + k_rows, cols]` along rows into `(q, k)`.
#[allow(clippy::too_many_arguments)]
fn upload_split_bf16_rows(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    q_rows: usize,
    k_rows: usize,
    cols: usize,
) -> Result<(LinearWeights, LinearWeights)> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if info.dtype != Dtype::Bf16 {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected Bf16 for fused indexer QK, got {:?}", info.dtype),
        });
    }
    check_shape_and_bytes(
        name,
        &info.shape,
        &[(q_rows + k_rows) as u64, cols as u64],
        bytes.len(),
        2,
    )?;
    let q_bytes_len = q_rows * cols * 2;
    let q_reg = arenas.reserve(pool, q_bytes_len)?;
    q_reg.write_from_host(&bytes[..q_bytes_len])?;
    let k_reg = arenas.reserve(pool, bytes.len() - q_bytes_len)?;
    k_reg.write_from_host(&bytes[q_bytes_len..])?;
    Ok((
        LinearWeights {
            layout: LinearLayout::RowMajor,
            format: WeightFormat::Bf16,
            out_features: q_rows,
            in_features: cols,
            data: q_reg.device_ptr(),
            scales: None,
            zeros_or_meta: None,
            tensor_scale: 1.0,
            tensor_scale_hi: 1.0,
        },
        LinearWeights {
            layout: LinearLayout::RowMajor,
            format: WeightFormat::Bf16,
            out_features: k_rows,
            in_features: cols,
            data: k_reg.device_ptr(),
            scales: None,
            zeros_or_meta: None,
            tensor_scale: 1.0,
            tensor_scale_hi: 1.0,
        },
    ))
}
