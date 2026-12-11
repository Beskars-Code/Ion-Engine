use ion_model::{Dtype, FfnSpec, MixerSpec, Model, ModelConfig};

use super::super::expert_cache::{ColdExpert, LayerExpertTables};
use super::hyperconn::{load_gated_residual, load_hyperconn};
use super::linear::upload_linear;
use super::mixers::{load_gdn, load_qsa};
use super::moe::load_moe;
use super::tensor::{upload_bf16_plus_one, upload_raw_shape_any};
use super::{LayerPleWeights, LayerWeights, MixerWeights, WeightArenas};

use crate::error::Result;
use crate::plan::Pool;

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn load_layer(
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
pub(super) fn load_layer_at_prefix(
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
