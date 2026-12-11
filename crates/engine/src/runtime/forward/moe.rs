use ion_hal::Stream;
use ion_kernels::KernelOps;
use ion_kernels::ops::{
    MoeBuildTilesArgs, MoeFinishArgs, MoeGroupedDownQuantArgs, MoeGroupedGateUpQuantArgs,
    MoeRouteArgs, MoeTiledDownQuantArgs, MoeTiledGateUpQuantArgs,
};
use ion_model::FfnSpec;

use super::super::expert_cache::TieredExpertCache;
use super::super::scratch::ForwardScratch;
use super::super::weights::MoeWeights;
use super::linear::LinearDispatcher;
use super::{Qwen4Runtime, RoutingPolicy};

use crate::error::Result;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_moe_ffn(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    layer_idx: usize,
    moe: &MoeWeights,
    expert_cache: Option<&TieredExpertCache>,
    scratch: &ForwardScratch,
    t: usize,
    h: u32,
    routed_experts: u32,
    active_experts: u32,
    expert_inter: u32,
    shared_inter: u32,
    verify: bool,
    routing_policy: RoutingPolicy,
) -> Result<()> {
    let t_u32 = t as u32;
    let (route_threshold, route_min_experts) = match routing_policy {
        RoutingPolicy::ExactTopK => (0.0, active_experts),
        RoutingPolicy::AdaptiveThreshold {
            threshold,
            min_experts,
        } => (threshold, min_experts),
    };
    let adaptive_routes = routed_experts <= 256 && route_threshold > 0.0;

    // 1. Router logits (+ shared expert gate co-launched when present) and top-k selection on GPU.
    // SAFETY: router weights and routing buffers match `t` and `routed_experts`.
    unsafe {
        if let Some(shared) = &moe.shared {
            linear.forward_pair(
                stream,
                &moe.router,
                scratch.router_logits.device_ptr(),
                &shared.gate,
                scratch.shared_gate.device_ptr(),
                scratch.x_norm.device_ptr(),
                t,
            )?;
        } else {
            linear.forward(
                stream,
                &moe.router,
                scratch.x_norm.device_ptr(),
                scratch.router_logits.device_ptr(),
                t,
            )?;
        }
        ops.moe_route_topk(
            stream,
            MoeRouteArgs {
                router_logits: scratch.router_logits.device_ptr(),
                topk_ids: scratch.topk_ids.device_ptr(),
                topk_weights: scratch.topk_weights.device_ptr(),
                tokens: t_u32,
                num_experts: routed_experts,
                topk: active_experts,
                threshold: route_threshold,
                min_experts: route_min_experts,
            },
        )?;
    }

    // 2. Zero-sync async route logging for tiered expert promotion after the step finishes
    // (safe inside captured CUDA Graphs; tiled prefills use the GPU frequency histogram instead).
    let tile_shape = t >= 4 && routed_experts <= 512 && !(verify && t <= 16);
    let w3_tiled_max = if tile_shape
        && matches!(
            moe.expert_format,
            super::super::weights::RoutedFormat::W3(_)
        )
        && ops.has_w3_fp4()
        && h == 2048
        && expert_inter == 512
        && active_experts == 8
    {
        ion_kernels::ops::KernelOps::w3_tiled_max_tokens(scratch.logits.bytes())
    } else {
        0
    };
    let use_w3_tiled = w3_tiled_max >= 16;
    let gate_format = moe.expert_format.kernel_tag();
    let down_format = moe.down_format.kernel_tag();
    let use_w3_prefill = use_w3_tiled
        && !verify
        && t > 16
        && gate_format == 68
        && down_format == 68
        && ops.w3_prefill_fits(t, scratch.logits.bytes());
    let use_tiles = tile_shape
        && !matches!(
            moe.expert_format,
            super::super::weights::RoutedFormat::W3(_)
        );
    let use_prefill_hist =
        tile_shape && expert_cache.is_some_and(TieredExpertCache::has_prefill_hist);
    if !use_prefill_hist && let Some(cache) = expert_cache {
        let count = t.saturating_mul(active_experts as usize);
        if count <= cache.max_logged_ids_per_layer() {
            cache.record_layer_route_async(layer_idx, &scratch.topk_ids, count, stream)?;
        }
    }

    // 3. Shared expert on `stream` (`shared.gate` already computed alongside `moe.router`).
    let has_shared = if let Some(shared) = &moe.shared {
        // SAFETY: shared expert weights and scratch buffers match `t` and `shared_inter`.
        unsafe {
            linear.forward(
                stream,
                &shared.gate_up,
                scratch.x_norm.device_ptr(),
                scratch.shared_gu.device_ptr(),
                t,
            )?;
            ops.swiglu(
                stream,
                scratch.shared_gu.device_ptr(),
                scratch.shared_act.device_ptr(),
                t_u32,
                shared_inter,
            )?;
            linear.forward(
                stream,
                &shared.down,
                scratch.shared_act.device_ptr(),
                scratch.shared_out.device_ptr(),
                t,
            )?;
        }
        true
    } else {
        false
    };

    let up_format = moe.up_format.map(|format| format as u32);
    let total_items = t_u32 * active_experts;
    if use_tiles || (use_prefill_hist && !use_w3_prefill) {
        let out_expert_counts = if use_prefill_hist {
            expert_cache.and_then(|c| c.prefill_hist_layer_ptr(layer_idx))
        } else {
            None
        };
        // SAFETY: pointer tables, tile scratch, and activation buffers match `t` and layer dims.
        unsafe {
            ops.moe_build_expert_tiles(
                stream,
                MoeBuildTilesArgs {
                    topk_ids: scratch.topk_ids.device_ptr(),
                    sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                    tile_experts: scratch.moe_tile_experts.device_ptr(),
                    tile_starts: scratch.moe_tile_starts.device_ptr(),
                    tile_lens: scratch.moe_tile_lens.device_ptr(),
                    tile_count: scratch.moe_tile_count.device_ptr(),
                    out_expert_counts,
                    total_items,
                    num_experts: routed_experts,
                },
            )?;
        }
    }
    if use_tiles {
        let max_tiles = total_items.min(routed_experts + total_items / 8);
        scratch
            .moe_accum
            .subregion(0, t * h as usize * 4)?
            .zero_async(stream)?;
        // SAFETY: the route builder populated the tile arrays on this stream.
        unsafe {
            ops.moe_tiled_gate_up_swiglu_quant(
                stream,
                MoeTiledGateUpQuantArgs {
                    expert_data_ptrs: moe.gu_data_ptrs,
                    expert_scale_ptrs: moe.gu_scale_ptrs,
                    expert_meta_ptrs: moe.gu_meta_ptrs,
                    expert_tensor_scales: moe.gu_tensor_scales,
                    x_norm: scratch.x_norm.device_ptr(),
                    sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                    tile_experts: scratch.moe_tile_experts.device_ptr(),
                    tile_starts: scratch.moe_tile_starts.device_ptr(),
                    tile_lens: scratch.moe_tile_lens.device_ptr(),
                    tile_count: scratch.moe_tile_count.device_ptr(),
                    exp_act: scratch.exp_act.device_ptr(),
                    max_tiles,
                    topk: active_experts,
                    hidden: h,
                    inter: expert_inter,
                    format_tag: gate_format,
                    up_format_tag: up_format,
                },
            )?;
            ops.moe_tiled_down_accum_quant(
                stream,
                MoeTiledDownQuantArgs {
                    expert_data_ptrs: moe.down_data_ptrs,
                    expert_scale_ptrs: moe.down_scale_ptrs,
                    expert_meta_ptrs: moe.down_meta_ptrs,
                    expert_tensor_scales: moe.down_tensor_scales,
                    exp_act: scratch.exp_act.device_ptr(),
                    topk_weights: scratch.topk_weights.device_ptr(),
                    sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                    tile_experts: scratch.moe_tile_experts.device_ptr(),
                    tile_starts: scratch.moe_tile_starts.device_ptr(),
                    tile_lens: scratch.moe_tile_lens.device_ptr(),
                    tile_count: scratch.moe_tile_count.device_ptr(),
                    accum: scratch.moe_accum.device_ptr(),
                    max_tiles,
                    topk: active_experts,
                    hidden: h,
                    inter: expert_inter,
                    format_tag: down_format,
                },
            )?;
            ops.moe_finish(
                stream,
                MoeFinishArgs {
                    accum: scratch.moe_accum.device_ptr(),
                    shared_out: scratch.shared_out.device_ptr(),
                    shared_gate_logit: scratch.shared_gate.device_ptr(),
                    out: scratch.ffn_out.device_ptr(),
                    tokens: t_u32,
                    hidden: h,
                    has_shared,
                },
            )?;
        }
    } else {
        // SAFETY: pointer tables, activations, and scratch buffers match layer dims.
        unsafe {
            let gate_up = MoeGroupedGateUpQuantArgs {
                expert_data_ptrs: moe.gu_data_ptrs,
                expert_scale_ptrs: moe.gu_scale_ptrs,
                expert_meta_ptrs: moe.gu_meta_ptrs,
                expert_tensor_scales: moe.gu_tensor_scales,
                x_norm: scratch.x_norm.device_ptr(),
                topk_ids: scratch.topk_ids.device_ptr(),
                exp_act: scratch.exp_act.device_ptr(),
                tokens: t_u32,
                topk: active_experts,
                hidden: h,
                inter: expert_inter,
                format_tag: gate_format,
                up_format_tag: up_format,
                expert_splits: moe.gu_splits,
            };
            let down = MoeGroupedDownQuantArgs {
                expert_data_ptrs: moe.down_data_ptrs,
                expert_scale_ptrs: moe.down_scale_ptrs,
                expert_meta_ptrs: moe.down_meta_ptrs,
                expert_tensor_scales: moe.down_tensor_scales,
                exp_act: scratch.exp_act.device_ptr(),
                topk_ids: scratch.topk_ids.device_ptr(),
                topk_weights: scratch.topk_weights.device_ptr(),
                shared_out: scratch.shared_out.device_ptr(),
                shared_gate_logit: scratch.shared_gate.device_ptr(),
                out: scratch.ffn_out.device_ptr(),
                tokens: t_u32,
                topk: active_experts,
                hidden: h,
                inter: expert_inter,
                has_shared,
                format_tag: down_format,
                expert_splits: moe.down_splits,
            };
            // The LM projection follows every MoE layer, so its scratch can hold per-route down outputs.
            let down_bytes = t * active_experts as usize * h as usize * 2;
            let iq_scratch =
                down_bytes + t * active_experts as usize * expert_inter as usize / 32 * 36;
            if use_w3_prefill {
                let out_expert_counts = if use_prefill_hist {
                    expert_cache.and_then(|cache| cache.prefill_hist_layer_ptr(layer_idx))
                } else {
                    None
                };
                ops.w3_moe_prefill(
                    stream,
                    &gate_up,
                    &down,
                    MoeBuildTilesArgs {
                        topk_ids: scratch.topk_ids.device_ptr(),
                        sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                        tile_experts: scratch.moe_tile_experts.device_ptr(),
                        tile_starts: scratch.moe_tile_starts.device_ptr(),
                        tile_lens: scratch.moe_tile_lens.device_ptr(),
                        tile_count: scratch.moe_tile_count.device_ptr(),
                        out_expert_counts,
                        total_items,
                        num_experts: routed_experts,
                    },
                    &scratch.logits,
                )?;
            } else if use_w3_tiled {
                for start in (0..t).step_by(w3_tiled_max) {
                    let sub_t = (t - start).min(w3_tiled_max);
                    let sub_t_u32 = sub_t as u32;
                    let sub_items = sub_t_u32 * active_experts;
                    let sub_max_tiles = sub_items.min(routed_experts + sub_items / 8);
                    let route_off = start * active_experts as usize * 4;
                    ops.moe_build_expert_tiles(
                        stream,
                        MoeBuildTilesArgs {
                            topk_ids: scratch.topk_ids.device_ptr().offset(route_off),
                            sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                            tile_experts: scratch.moe_tile_experts.device_ptr(),
                            tile_starts: scratch.moe_tile_starts.device_ptr(),
                            tile_lens: scratch.moe_tile_lens.device_ptr(),
                            tile_count: scratch.moe_tile_count.device_ptr(),
                            out_expert_counts: None,
                            total_items: sub_items,
                            num_experts: routed_experts,
                        },
                    )?;
                    let sub_down = MoeGroupedDownQuantArgs {
                        tokens: sub_t_u32,
                        topk_weights: down.topk_weights.offset(route_off),
                        shared_out: down.shared_out.offset(start * h as usize * 2),
                        shared_gate_logit: down.shared_gate_logit.offset(start * 2),
                        out: down.out.offset(start * h as usize * 2),
                        ..down
                    };
                    if adaptive_routes {
                        scratch
                            .logits
                            .subregion(0, sub_items as usize * expert_inter as usize * 4)?
                            .zero_async(stream)?;
                    }
                    ops.w3_moe_tiled(
                        stream,
                        moe.gu_data_ptrs,
                        gate_format,
                        moe.gu_splits,
                        moe.gu_tensor_scales,
                        scratch.x_norm.device_ptr().offset(start * h as usize * 2),
                        &sub_down,
                        scratch.moe_sorted_routes.device_ptr(),
                        scratch.moe_tile_experts.device_ptr(),
                        scratch.moe_tile_starts.device_ptr(),
                        scratch.moe_tile_lens.device_ptr(),
                        scratch.moe_tile_count.device_ptr(),
                        &scratch.logits,
                        sub_max_tiles,
                    )?;
                }
            } else if matches!(
                moe.expert_format,
                super::super::weights::RoutedFormat::W3(_)
            ) {
                if verify
                    && t == 16
                    && routed_experts <= 512
                    && active_experts == 8
                    && h == 2048
                    && expert_inter == 512
                    && ops.has_w3_fp4()
                {
                    ops.moe_build_expert_tiles_m16(
                        stream,
                        MoeBuildTilesArgs {
                            topk_ids: scratch.topk_ids.device_ptr(),
                            sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                            tile_experts: scratch.moe_tile_experts.device_ptr(),
                            tile_starts: scratch.moe_tile_starts.device_ptr(),
                            tile_lens: scratch.moe_tile_lens.device_ptr(),
                            tile_count: scratch.moe_tile_count.device_ptr(),
                            out_expert_counts: None,
                            total_items,
                            num_experts: routed_experts,
                        },
                    )?;
                    if adaptive_routes {
                        scratch
                            .logits
                            .subregion(0, total_items as usize * expert_inter as usize * 4)?
                            .zero_async(stream)?;
                    }
                    ops.w3_moe_compact_m16(
                        stream,
                        gate_up,
                        down,
                        ion_kernels::ops::W3CompactTiles {
                            sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                            tile_experts: scratch.moe_tile_experts.device_ptr(),
                            tile_starts: scratch.moe_tile_starts.device_ptr(),
                            tile_lens: scratch.moe_tile_lens.device_ptr(),
                            tile_count: scratch.moe_tile_count.device_ptr(),
                        },
                        &scratch.logits,
                    )?;
                } else {
                    ops.w3_moe(stream, gate_up, down, &scratch.logits, verify)?;
                }
            } else if t <= 8
                && (1..=8).contains(&active_experts)
                && h == 2048
                && expert_inter == 512
                && matches!(
                    moe.expert_format,
                    super::super::weights::RoutedFormat::Ggml(_)
                )
                && matches!(
                    moe.down_format,
                    super::super::weights::RoutedFormat::Ggml(_)
                )
                && iq_scratch <= scratch.logits.bytes()
            {
                let workspace = scratch.logits.device_ptr();
                ops.moe_iq_gate_up(stream, gate_up, workspace, moe.iq_q8_decode)?;
                ops.moe_iq_down(stream, down, workspace, moe.iq_q8_decode)?;
            } else if verify && (2..=8).contains(&t) && down_bytes <= scratch.logits.bytes() {
                ops.moe_verify_nvfp4_gate_up(stream, gate_up)?;
                ops.moe_verify_nvfp4_down(stream, down, scratch.logits.device_ptr())?;
            } else {
                ops.moe_grouped_gate_up_swiglu_quant(stream, gate_up)?;
                ops.moe_grouped_down_accum_quant(stream, down)?;
            }
        }
    }
    Ok(())
}

impl Qwen4Runtime {
    fn active_experts_per_layer(&self) -> usize {
        self.config
            .layers
            .first()
            .map_or(0, |layer| match layer.ffn {
                FfnSpec::Moe { active_experts, .. } => active_experts as usize,
            })
    }

    pub(super) fn prepare_tiered_step(&mut self) -> Result<()> {
        self.pending_tiered_ids_per_layer = 0;
        if let Some(cache) = &mut self.expert_cache {
            cache.clear_prefill_hist();
            cache.wait_pending_prefetch(&self.stream)?;
        }
        Ok(())
    }

    pub(super) fn prepare_tiered_step_prefill(&mut self, use_hist: bool) -> Result<()> {
        self.pending_tiered_ids_per_layer = 0;
        if let Some(cache) = &mut self.expert_cache {
            cache.wait_pending_prefetch(&self.stream)?;
            if use_hist {
                cache.prepare_prefill_hist(&self.stream)?;
            } else {
                cache.clear_prefill_hist();
            }
        }
        Ok(())
    }

    pub(super) fn mark_tiered_step_logged(&mut self, tokens: usize) -> Result<()> {
        let active = self.active_experts_per_layer();
        let Some(cache) = &mut self.expert_cache else {
            return Ok(());
        };
        cache.mark_layer_consumed(&self.stream)?;
        if cache.has_prefill_hist() {
            return Ok(());
        }
        let ids = tokens.saturating_mul(active);
        if ids <= cache.max_logged_ids_per_layer() {
            self.pending_tiered_ids_per_layer = ids;
        }
        Ok(())
    }

    pub(super) fn flush_tiered_expert_log(&mut self, allow_promote: bool) -> Result<()> {
        let ids = self.pending_tiered_ids_per_layer;
        self.pending_tiered_ids_per_layer = 0;
        if let Some(cache) = &mut self.expert_cache {
            if cache.has_prefill_hist() {
                cache.promote_from_prefill_hist(&self.stream, allow_promote)?;
            } else if ids > 0 {
                cache.process_logged_step(ids, allow_promote)?;
            }
        }
        Ok(())
    }
}
