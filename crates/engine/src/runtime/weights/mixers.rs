use ion_hal::DevicePtr;
use ion_model::{Dtype, Model};

use super::linear::upload_linear;
use super::tensor::{
    upload_bf16_plus_one, upload_concat_bf16_rows, upload_f32_or_bf16_as_f32, upload_raw,
    upload_raw_shape_any, upload_split_bf16_rows,
};
use super::{GdnWeights, QsaWeights, WeightArenas};

use crate::error::Result;
use crate::plan::Pool;

#[allow(clippy::too_many_arguments)]
pub(super) fn load_gdn(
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
pub(super) fn load_qsa(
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
