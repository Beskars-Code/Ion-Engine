use ion_hal::{DevicePtr, Region, Stream};
use ion_kernels::KernelOps;
use ion_kernels::ops::{
    HeadNormRopeArgs, KvAppendArgs, KvAppendQuantArgs, QsaCompressIdxArgs, QsaFlashDecodeArgs,
    QsaIndexArgs, QsaIndexCompressedArgs, QsaIndexOfficialArgs, QsaSparseAttnArgs, QsaStageKvArgs,
};

use super::super::scratch::{
    ForwardScratch, QSA_DECODE_SPLITS, QSA_INDEX_CHUNK, QSA_STAGE_ROWS, kv_row_and_scale_bytes,
};
use super::super::state::{PagedKvLayer, SpeculativeRollbackRing};
use super::MAX_VERIFY_TOKENS;
use super::linear::LinearDispatcher;

use crate::error::Result;
use crate::plan::KvPrecision;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_qsa_mixer(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    w: &super::super::weights::QsaWeights,
    kv_layer: &PagedKvLayer,
    block_table: Option<DevicePtr>,
    qsa_idx_tail: Option<DevicePtr>,
    spec_idx_tail_backups: Option<(&SpeculativeRollbackRing, usize)>,
    scratch: &ForwardScratch,
    t: usize,
    start_pos: u32,
    pos_ptr: Option<DevicePtr>,
    for_graph: bool,
    all_hot: bool,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    indexer: &ion_model::arch::SparseIndexerSpec,
    eps: f32,
    rope_theta: f32,
) -> Result<()> {
    let t_u32 = t as u32;
    let scores_stride = scratch.max_num_blocks as u32;
    let grid_blocks = if for_graph {
        scores_stride.div_ceil(128).clamp(1, 256)
    } else {
        let max_seq_len = start_pos + t_u32;
        max_seq_len
            .div_ceil(indexer.block_tokens)
            .min(scores_stride)
            .div_ceil(128)
            .clamp(1, 256)
    };
    let kv_mode = match kv_layer.kv_precision {
        KvPrecision::Bf16 => 0u32,
        KvPrecision::Fp8 => 1u32,
        KvPrecision::Nvfp4 => 2u32,
    };
    let k_scale_ptr = kv_layer.k_scales.as_ref().map(Region::device_ptr);
    let v_scale_ptr = kv_layer.v_scales.as_ref().map(Region::device_ptr);
    let (cold_k, cold_v, cold_ks, cold_vs, hot_vram_tokens) = kv_layer.cold_ptrs();
    let qsa_kv_stage = scratch
        .qsa_kv_stage
        .as_ref()
        .filter(|_| kv_layer.needs_staging(all_hot));

    // SAFETY: QSA caches and scratch buffers are sized for `max_context` and `t <= scratch.max_tokens`.
    unsafe {
        let q_dst = if w.has_q_gate {
            scratch.q_gate_raw.device_ptr()
        } else {
            scratch.q.device_ptr()
        };
        linear.forward_triple(
            stream,
            &w.q_proj,
            q_dst,
            &w.k_proj,
            scratch.k.device_ptr(),
            &w.v_proj,
            scratch.v.device_ptr(),
            scratch.x_norm.device_ptr(),
            t,
        )?;
        if w.has_q_gate {
            ops.split_q_gate(
                stream,
                scratch.q_gate_raw.device_ptr(),
                scratch.q.device_ptr(),
                scratch.q_gate.device_ptr(),
                t_u32,
                q_heads,
                head_dim,
            )?;
        }
        ops.head_rmsnorm_rope(
            stream,
            HeadNormRopeArgs {
                x: scratch.q.device_ptr(),
                weight: w.q_norm,
                pos_ptr,
                tokens: t_u32,
                start_pos,
                heads: q_heads,
                head_dim,
                rope_dim,
                eps,
                rope_theta,
            },
        )?;
        ops.head_rmsnorm_rope(
            stream,
            HeadNormRopeArgs {
                x: scratch.k.device_ptr(),
                weight: w.k_norm,
                pos_ptr,
                tokens: t_u32,
                start_pos,
                heads: kv_heads,
                head_dim,
                rope_dim,
                eps,
                rope_theta,
            },
        )?;
        linear.forward_pair(
            stream,
            &w.index_q_proj,
            scratch.idx_q.device_ptr(),
            &w.index_k_proj,
            scratch.idx_k.device_ptr(),
            scratch.x_norm.device_ptr(),
            t,
        )?;
        if let Some(iqn) = w.idx_q_norm {
            ops.head_rmsnorm_rope(
                stream,
                HeadNormRopeArgs {
                    x: scratch.idx_q.device_ptr(),
                    weight: iqn,
                    pos_ptr,
                    tokens: t_u32,
                    start_pos,
                    heads: indexer.heads,
                    head_dim: indexer.head_dim,
                    rope_dim: rope_dim.min(indexer.head_dim),
                    eps,
                    rope_theta,
                },
            )?;
        }
        let use_compressed =
            kv_layer.compressed_block_size > 0 && w.idx_k_norm.is_some() && qsa_idx_tail.is_some();
        let append_idx_dim = if use_compressed { 0 } else { indexer.head_dim };
        if kv_mode == 0 {
            ops.kv_cache_append(
                stream,
                KvAppendArgs {
                    k_in: scratch.k.device_ptr(),
                    v_in: scratch.v.device_ptr(),
                    idx_k_in: scratch.idx_k.device_ptr(),
                    k_cache: kv_layer.k_cache.device_ptr(),
                    v_cache: kv_layer.v_cache.device_ptr(),
                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                    cold_k_cache: cold_k,
                    cold_v_cache: cold_v,
                    hot_vram_tokens,
                    pos_ptr,
                    block_table,
                    tokens: t_u32,
                    start_pos,
                    kv_dim: kv_heads * head_dim,
                    idx_dim: append_idx_dim,
                },
            )?;
        } else {
            ops.kv_cache_append_quant(
                stream,
                KvAppendQuantArgs {
                    k_in: scratch.k.device_ptr(),
                    v_in: scratch.v.device_ptr(),
                    idx_k_in: scratch.idx_k.device_ptr(),
                    k_cache: kv_layer.k_cache.device_ptr(),
                    v_cache: kv_layer.v_cache.device_ptr(),
                    k_scales: k_scale_ptr.expect("quantized KV always allocates k_scales"),
                    v_scales: v_scale_ptr.expect("quantized KV always allocates v_scales"),
                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                    cold_k_cache: cold_k,
                    cold_v_cache: cold_v,
                    cold_k_scales: cold_ks,
                    cold_v_scales: cold_vs,
                    hot_vram_tokens,
                    pos_ptr,
                    block_table,
                    tokens: t_u32,
                    start_pos,
                    kv_heads,
                    head_dim,
                    idx_dim: append_idx_dim,
                    kv_mode,
                },
            )?;
        }
        if use_compressed {
            let ikn = w.idx_k_norm.expect("checked above");
            let tail_ptr = qsa_idx_tail.expect("checked above");
            if let Some((ring, layer_idx)) = spec_idx_tail_backups {
                // Step token-by-token so linear speculative rollback restores exact QSA tails.
                let idx_row_bytes = indexer.head_dim as usize * 2;
                for r in 0..t {
                    ops.qsa_compress_idx_k(
                        stream,
                        QsaCompressIdxArgs {
                            idx_k_in: scratch.idx_k.device_ptr().offset(r * idx_row_bytes),
                            idx_k_tail: tail_ptr,
                            idx_k_norm: ikn,
                            idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                            pos_ptr,
                            block_table,
                            tokens: 1,
                            start_pos: if pos_ptr.is_some() {
                                r as u32
                            } else {
                                start_pos + r as u32
                            },
                            idx_dim: indexer.head_dim,
                            rope_dim: rope_dim.min(indexer.head_dim),
                            block_size: indexer.block_tokens,
                            eps,
                            rope_theta,
                        },
                    )?;
                    if let Some(backups) = ring.qsa_idx_tails.get(r)
                        && let Some((_, backup)) = backups.iter().find(|(idx, _)| *idx == layer_idx)
                    {
                        backup.device_ptr().copy_from_device_async(
                            tail_ptr,
                            backup.bytes(),
                            stream,
                        )?;
                    }
                }
            } else {
                ops.qsa_compress_idx_k(
                    stream,
                    QsaCompressIdxArgs {
                        idx_k_in: scratch.idx_k.device_ptr(),
                        idx_k_tail: tail_ptr,
                        idx_k_norm: ikn,
                        idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                        pos_ptr,
                        block_table,
                        tokens: t_u32,
                        start_pos: if pos_ptr.is_some() { 0 } else { start_pos },
                        idx_dim: indexer.head_dim,
                        rope_dim: rope_dim.min(indexer.head_dim),
                        block_size: indexer.block_tokens,
                        eps,
                        rope_theta,
                    },
                )?;
            }
        }
        let sel_stride = if w.idx_k_norm.is_some() {
            indexer.max_blocks + 1
        } else {
            indexer.max_blocks
        };
        let iq_row_bytes = (indexer.heads * indexer.head_dim) as usize * 2;
        let (index_chunk, index_stride) = if use_compressed
            && !for_graph
            && pos_ptr.is_none()
            && t > MAX_VERIFY_TOKENS
            && t % QSA_INDEX_CHUNK == 0
            && (indexer.heads, indexer.head_dim, indexer.block_tokens) == (4, 128, 4)
            && (start_pos / 4).min(scores_stride) >= 1024
        {
            let stride = ((start_pos + t_u32) / 4)
                .next_multiple_of(32)
                .min(scores_stride);
            let rows = scratch.block_scores.bytes() / (stride as usize * size_of::<f32>());
            (rows / QSA_INDEX_CHUNK * QSA_INDEX_CHUNK, stride)
        } else {
            (QSA_INDEX_CHUNK, scores_stride)
        };
        for row_off in (0..t).step_by(index_chunk) {
            let sub = (t - row_off).min(index_chunk);
            let sub_u32 = sub as u32;
            let sub_start_pos = start_pos + row_off as u32;
            let iq_ptr = scratch.idx_q.device_ptr().offset(row_off * iq_row_bytes);
            let sel_b_ptr = scratch
                .sel_blocks
                .device_ptr()
                .offset(row_off * sel_stride as usize * 4);
            let sel_c_ptr = scratch.sel_counts.device_ptr().offset(row_off * 4);
            if use_compressed {
                let comp_grid = if for_graph {
                    scores_stride.div_ceil(4).clamp(1, 512)
                } else {
                    ((sub_start_pos + sub_u32) / indexer.block_tokens)
                        .min(index_stride)
                        .div_ceil(4)
                        .clamp(1, 512)
                };
                ops.qsa_index_topk_compressed(
                    stream,
                    QsaIndexCompressedArgs {
                        idx_q: iq_ptr,
                        idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                        block_scores: scratch.block_scores.device_ptr(),
                        selected_blocks: sel_b_ptr,
                        selected_counts: sel_c_ptr,
                        pos_ptr,
                        block_table,
                        tokens: sub_u32,
                        start_pos: sub_start_pos,
                        idx_heads: indexer.heads,
                        idx_head_dim: indexer.head_dim,
                        block_size: indexer.block_tokens,
                        scores_stride: index_stride,
                        grid_blocks: comp_grid,
                        topk_blocks: indexer.max_blocks,
                        long_prefill: !for_graph && t > MAX_VERIFY_TOKENS,
                    },
                )?;
            } else if let Some(ikn) = w.idx_k_norm {
                let official_grid = if for_graph {
                    scores_stride.clamp(1, 256)
                } else {
                    ((sub_start_pos + sub_u32) / indexer.block_tokens)
                        .min(scores_stride)
                        .clamp(1, 256)
                };
                ops.qsa_index_topk_official(
                    stream,
                    QsaIndexOfficialArgs {
                        idx_q: iq_ptr,
                        idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                        idx_k_norm: ikn,
                        block_scores: scratch.block_scores.device_ptr(),
                        selected_blocks: sel_b_ptr,
                        selected_counts: sel_c_ptr,
                        pos_ptr,
                        block_table,
                        tokens: sub_u32,
                        start_pos: sub_start_pos,
                        idx_heads: indexer.heads,
                        idx_head_dim: indexer.head_dim,
                        rope_dim: rope_dim.min(indexer.head_dim),
                        block_size: indexer.block_tokens,
                        scores_stride,
                        grid_blocks: official_grid,
                        topk_blocks: indexer.max_blocks,
                        eps,
                        rope_theta,
                    },
                )?;
            } else {
                ops.qsa_index_topk(
                    stream,
                    QsaIndexArgs {
                        idx_q: iq_ptr,
                        idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                        idx_head_weights: w.index_head_weights,
                        block_scores: scratch.block_scores.device_ptr(),
                        selected_blocks: sel_b_ptr,
                        selected_counts: sel_c_ptr,
                        pos_ptr,
                        block_table,
                        tokens: sub_u32,
                        start_pos: sub_start_pos,
                        idx_heads: indexer.heads,
                        idx_head_dim: indexer.head_dim,
                        block_size: indexer.block_tokens,
                        scores_stride,
                        grid_blocks,
                        topk_blocks: indexer.max_blocks,
                    },
                )?;
            }
        }
        if t == 1 || (for_graph && t <= 8) {
            let (k_p, v_p, ks_p, vs_p, sb_p, bt_p, stage_orig) = if let Some(stage) = qsa_kv_stage {
                let (kv_row, sc_row) =
                    kv_row_and_scale_bytes(kv_heads, head_dim, kv_layer.kv_precision);
                ops.qsa_stage_sparse_kv(
                    stream,
                    QsaStageKvArgs {
                        src_k: kv_layer.k_cache.device_ptr(),
                        src_v: kv_layer.v_cache.device_ptr(),
                        src_k_scales: k_scale_ptr,
                        src_v_scales: v_scale_ptr,
                        cold_src_k: cold_k,
                        cold_src_v: cold_v,
                        cold_src_k_scales: cold_ks,
                        cold_src_v_scales: cold_vs,
                        hot_vram_tokens,
                        dst_k: stage.k.device_ptr(),
                        dst_v: stage.v.device_ptr(),
                        dst_k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                        dst_v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                        sel_blocks: scratch.sel_blocks.device_ptr(),
                        sel_counts: scratch.sel_counts.device_ptr(),
                        hash_key: stage.hash_key.device_ptr(),
                        hash_val: stage.hash_val.device_ptr(),
                        unique_blocks: stage.unique_blocks.device_ptr(),
                        staged_sel_blocks: stage.sel_blocks.device_ptr(),
                        stage_count: stage.stage_count.device_ptr(),
                        pos_ptr,
                        block_table,
                        start_pos,
                        rows: t_u32,
                        sel_stride,
                        hash_mask: stage.hash_mask,
                        prefix_only: false,
                        block_size: indexer.block_tokens,
                        kv_row_bytes: kv_row,
                        scale_row_bytes: sc_row,
                        max_unique_blocks: (t_u32 * sel_stride).min(stage.max_unique_blocks),
                    },
                )?;
                (
                    stage.k.device_ptr(),
                    stage.v.device_ptr(),
                    stage.k_scales.as_ref().map(Region::device_ptr),
                    stage.v_scales.as_ref().map(Region::device_ptr),
                    stage.sel_blocks.device_ptr(),
                    None,
                    Some(stage.unique_blocks.device_ptr()),
                )
            } else {
                (
                    kv_layer.k_cache.device_ptr(),
                    kv_layer.v_cache.device_ptr(),
                    k_scale_ptr,
                    v_scale_ptr,
                    scratch.sel_blocks.device_ptr(),
                    block_table,
                    None,
                )
            };
            ops.qsa_flash_decode(
                stream,
                QsaFlashDecodeArgs {
                    rows: t as u32,
                    selected_stride: sel_stride,
                    q: scratch.q.device_ptr(),
                    k_cache: k_p,
                    v_cache: v_p,
                    k_scales: ks_p,
                    v_scales: vs_p,
                    selected_blocks: sb_p,
                    selected_counts: scratch.sel_counts.device_ptr(),
                    partial_m: scratch.qsa_split_m.device_ptr(),
                    partial_l: scratch.qsa_split_l.device_ptr(),
                    partial_o: scratch.qsa_split_o.device_ptr(),
                    out: scratch.attn_out.device_ptr(),
                    pos_ptr,
                    block_table: bt_p,
                    stage_orig_blocks: stage_orig,
                    start_pos,
                    q_heads,
                    kv_heads,
                    head_dim,
                    block_size: indexer.block_tokens,
                    num_splits: QSA_DECODE_SPLITS as u32,
                    kv_mode,
                },
            )?;
        } else if let Some(stage) = qsa_kv_stage {
            let (kv_row, sc_row) =
                kv_row_and_scale_bytes(kv_heads, head_dim, kv_layer.kv_precision);
            let q_row_bytes = (q_heads * head_dim) as usize * 2;
            for row_off in (0..t).step_by(QSA_STAGE_ROWS) {
                let sub = (t - row_off).min(QSA_STAGE_ROWS);
                let sub_u32 = sub as u32;
                let sub_start_pos = start_pos + row_off as u32;
                let sel_b_ptr = scratch
                    .sel_blocks
                    .device_ptr()
                    .offset(row_off * sel_stride as usize * 4);
                let sel_c_ptr = scratch.sel_counts.device_ptr().offset(row_off * 4);
                ops.qsa_stage_sparse_kv(
                    stream,
                    QsaStageKvArgs {
                        src_k: kv_layer.k_cache.device_ptr(),
                        src_v: kv_layer.v_cache.device_ptr(),
                        src_k_scales: k_scale_ptr,
                        src_v_scales: v_scale_ptr,
                        cold_src_k: cold_k,
                        cold_src_v: cold_v,
                        cold_src_k_scales: cold_ks,
                        cold_src_v_scales: cold_vs,
                        hot_vram_tokens,
                        dst_k: stage.k.device_ptr(),
                        dst_v: stage.v.device_ptr(),
                        dst_k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                        dst_v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                        sel_blocks: sel_b_ptr,
                        sel_counts: sel_c_ptr,
                        hash_key: stage.hash_key.device_ptr(),
                        hash_val: stage.hash_val.device_ptr(),
                        unique_blocks: stage.unique_blocks.device_ptr(),
                        staged_sel_blocks: stage.sel_blocks.device_ptr(),
                        stage_count: stage.stage_count.device_ptr(),
                        pos_ptr,
                        block_table,
                        start_pos: sub_start_pos,
                        rows: sub_u32,
                        sel_stride,
                        hash_mask: stage.hash_mask,
                        prefix_only: false,
                        block_size: indexer.block_tokens,
                        kv_row_bytes: kv_row,
                        scale_row_bytes: sc_row,
                        max_unique_blocks: (sub_u32 * sel_stride).min(stage.max_unique_blocks),
                    },
                )?;
                ops.qsa_sparse_attn(
                    stream,
                    QsaSparseAttnArgs {
                        q: scratch.q.device_ptr().offset(row_off * q_row_bytes),
                        k_cache: stage.k.device_ptr(),
                        v_cache: stage.v.device_ptr(),
                        k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                        v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                        selected_blocks: stage.sel_blocks.device_ptr(),
                        selected_counts: sel_c_ptr,
                        out: scratch.attn_out.device_ptr().offset(row_off * q_row_bytes),
                        pos_ptr,
                        block_table: None,
                        stage_orig_blocks: Some(stage.unique_blocks.device_ptr()),
                        tokens: sub_u32,
                        start_pos: sub_start_pos,
                        q_heads,
                        kv_heads,
                        head_dim,
                        block_size: indexer.block_tokens,
                        topk_blocks: sel_stride,
                        kv_mode,
                    },
                )?;
            }
        } else {
            ops.qsa_sparse_attn(
                stream,
                QsaSparseAttnArgs {
                    q: scratch.q.device_ptr(),
                    k_cache: kv_layer.k_cache.device_ptr(),
                    v_cache: kv_layer.v_cache.device_ptr(),
                    k_scales: k_scale_ptr,
                    v_scales: v_scale_ptr,
                    selected_blocks: scratch.sel_blocks.device_ptr(),
                    selected_counts: scratch.sel_counts.device_ptr(),
                    out: scratch.attn_out.device_ptr(),
                    pos_ptr,
                    block_table,
                    stage_orig_blocks: None,
                    tokens: t_u32,
                    start_pos,
                    q_heads,
                    kv_heads,
                    head_dim,
                    block_size: indexer.block_tokens,
                    topk_blocks: sel_stride,
                    kv_mode,
                },
            )?;
        }
        if w.has_q_gate {
            ops.mul_sigmoid_inplace(
                stream,
                scratch.attn_out.device_ptr(),
                scratch.q_gate.device_ptr(),
                t_u32 * q_heads * head_dim,
            )?;
        }
        linear.forward(
            stream,
            &w.o_proj,
            scratch.attn_out.device_ptr(),
            scratch.mixer_out.device_ptr(),
            t,
        )?;
    }
    Ok(())
}
