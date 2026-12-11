//! MoE routing and weighted accumulation kernel launchers.

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::KernelOps;
use crate::error::Result;

pub struct MoeRouteArgs {
    pub router_logits: DevicePtr,
    pub topk_ids: DevicePtr,
    pub topk_weights: DevicePtr,
    pub tokens: u32,
    pub num_experts: u32,
    pub topk: u32,
    /// Relative top-1 probability threshold below which tail slots `>= min_experts` are dropped.
    /// `0.0` runs exact stock top-k routing.
    pub threshold: f32,
    pub min_experts: u32,
}

pub struct MoeFinishArgs {
    pub accum: DevicePtr,
    pub shared_out: DevicePtr,
    pub shared_gate_logit: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub hidden: u32,
    pub has_shared: bool,
}

pub struct MoeGroupedGateUpArgs {
    pub expert_gate_up_ptrs: DevicePtr,
    pub x_norm: DevicePtr,
    pub topk_ids: DevicePtr,
    pub exp_act: DevicePtr,
    pub tokens: u32,
    pub topk: u32,
    pub hidden: u32,
    pub inter: u32,
}

pub struct MoeGroupedDownArgs {
    pub expert_down_ptrs: DevicePtr,
    pub exp_act: DevicePtr,
    pub topk_ids: DevicePtr,
    pub topk_weights: DevicePtr,
    pub shared_out: DevicePtr,
    pub shared_gate_logit: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub topk: u32,
    pub hidden: u32,
    pub inter: u32,
    pub has_shared: bool,
}

pub struct MoeGroupedGateUpQuantArgs {
    pub expert_data_ptrs: DevicePtr,
    pub expert_scale_ptrs: Option<DevicePtr>,
    pub expert_meta_ptrs: Option<DevicePtr>,
    pub expert_tensor_scales: Option<DevicePtr>,
    pub x_norm: DevicePtr,
    pub topk_ids: DevicePtr,
    pub exp_act: DevicePtr,
    pub tokens: u32,
    pub topk: u32,
    pub hidden: u32,
    pub inter: u32,
    pub format_tag: u32,
    pub up_format_tag: Option<u32>,
    pub expert_splits: Option<DevicePtr>,
}

pub struct MoeGroupedDownQuantArgs {
    pub expert_data_ptrs: DevicePtr,
    pub expert_scale_ptrs: Option<DevicePtr>,
    pub expert_meta_ptrs: Option<DevicePtr>,
    pub expert_tensor_scales: Option<DevicePtr>,
    pub exp_act: DevicePtr,
    pub topk_ids: DevicePtr,
    pub topk_weights: DevicePtr,
    pub shared_out: DevicePtr,
    pub shared_gate_logit: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub topk: u32,
    pub hidden: u32,
    pub inter: u32,
    pub has_shared: bool,
    pub format_tag: u32,
    pub expert_splits: Option<DevicePtr>,
}

pub struct MoeBuildTilesArgs {
    pub topk_ids: DevicePtr,
    pub sorted_routes: DevicePtr,
    pub tile_experts: DevicePtr,
    pub tile_starts: DevicePtr,
    pub tile_lens: DevicePtr,
    pub tile_count: DevicePtr,
    pub out_expert_counts: Option<DevicePtr>,
    pub total_items: u32,
    pub num_experts: u32,
}

pub struct MoeTiledGateUpQuantArgs {
    pub expert_data_ptrs: DevicePtr,
    pub expert_scale_ptrs: Option<DevicePtr>,
    pub expert_meta_ptrs: Option<DevicePtr>,
    pub expert_tensor_scales: Option<DevicePtr>,
    pub x_norm: DevicePtr,
    pub sorted_routes: DevicePtr,
    pub tile_experts: DevicePtr,
    pub tile_starts: DevicePtr,
    pub tile_lens: DevicePtr,
    pub tile_count: DevicePtr,
    pub exp_act: DevicePtr,
    pub max_tiles: u32,
    pub topk: u32,
    pub hidden: u32,
    pub inter: u32,
    pub format_tag: u32,
    pub up_format_tag: Option<u32>,
}

pub struct MoeTiledDownQuantArgs {
    pub expert_data_ptrs: DevicePtr,
    pub expert_scale_ptrs: Option<DevicePtr>,
    pub expert_meta_ptrs: Option<DevicePtr>,
    pub expert_tensor_scales: Option<DevicePtr>,
    pub exp_act: DevicePtr,
    pub topk_weights: DevicePtr,
    pub sorted_routes: DevicePtr,
    pub tile_experts: DevicePtr,
    pub tile_starts: DevicePtr,
    pub tile_lens: DevicePtr,
    pub tile_count: DevicePtr,
    pub accum: DevicePtr,
    pub max_tiles: u32,
    pub topk: u32,
    pub hidden: u32,
    pub inter: u32,
    pub format_tag: u32,
}

impl KernelOps {
    fn expert_projection_module(&self, format: u32) -> &ion_hal::Module {
        if is_ggml_iq(format) {
            &self.moe_iq
        } else {
            &self.moe
        }
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn moe_route_topk(&self, stream: &Stream, args: MoeRouteArgs) -> Result<()> {
        let warp_route = args.num_experts <= 256;
        let use_thresh = warp_route && args.threshold > 0.0;
        let (mut logits, mut ids, mut weights) =
            (args.router_logits.0, args.topk_ids.0, args.topk_weights.0);
        let (mut tokens, mut num_experts, mut topk) = (args.tokens, args.num_experts, args.topk);
        let cfg = LaunchConfig {
            grid: [
                if warp_route {
                    tokens
                } else {
                    tokens.div_ceil(64)
                },
                1,
                1,
            ],
            block: [if warp_route { 32 } else { 64 }, 1, 1],
            shared_mem_bytes: 0,
        };
        if use_thresh {
            let func = self.moe.function(c"ion_moe_route_warp_thresh")?;
            let (mut threshold, mut min_experts) = (args.threshold, args.min_experts.max(1));
            let mut params = [
                (&raw mut logits).cast::<c_void>(),
                (&raw mut ids).cast::<c_void>(),
                (&raw mut weights).cast::<c_void>(),
                (&raw mut tokens).cast::<c_void>(),
                (&raw mut num_experts).cast::<c_void>(),
                (&raw mut topk).cast::<c_void>(),
                (&raw mut threshold).cast::<c_void>(),
                (&raw mut min_experts).cast::<c_void>(),
            ];
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }
        let func = self.moe.function(if warp_route {
            c"ion_moe_route_warp"
        } else {
            c"ion_moe_route_topk"
        })?;
        let mut params = [
            (&raw mut logits).cast::<c_void>(),
            (&raw mut ids).cast::<c_void>(),
            (&raw mut weights).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut num_experts).cast::<c_void>(),
            (&raw mut topk).cast::<c_void>(),
        ];
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `accum` and `expert_out` must remain live and sized for `hidden` elements until `stream` finishes.
    pub unsafe fn moe_accum_weighted(
        &self,
        stream: &Stream,
        accum: DevicePtr,
        expert_out: DevicePtr,
        weight: f32,
        hidden: u32,
    ) -> Result<()> {
        let func = self.moe.function(c"ion_moe_accum_weighted")?;
        let (mut accum_p, mut out_p, mut weight, mut hidden) =
            (accum.0, expert_out.0, weight, hidden);
        let mut params = [
            (&raw mut accum_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut weight).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [hidden.div_ceil(256), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn moe_finish(&self, stream: &Stream, args: MoeFinishArgs) -> Result<()> {
        let func = self.moe.function(c"ion_moe_finish")?;
        let (mut accum_p, mut shared_p, mut gate_p, mut out_p) = (
            args.accum.0,
            args.shared_out.0,
            args.shared_gate_logit.0,
            args.out.0,
        );
        let (mut tokens, mut hidden, mut has_shared_u32) =
            (args.tokens, args.hidden, u32::from(args.has_shared));
        let mut params = [
            (&raw mut accum_p).cast::<c_void>(),
            (&raw mut shared_p).cast::<c_void>(),
            (&raw mut gate_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut has_shared_u32).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [(tokens * hidden).div_ceil(256), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Device-side fused MoE gate_up GEMV + SwiGLU (M2).
    ///
    /// # Safety
    /// All device pointers (and every pointer in `expert_gate_up_ptrs`) must remain
    /// live and properly sized until `stream` finishes.
    pub unsafe fn moe_grouped_gate_up_swiglu_bf16(
        &self,
        stream: &Stream,
        args: MoeGroupedGateUpArgs,
    ) -> Result<()> {
        let func = self.moe.function(c"ion_moe_grouped_gate_up_swiglu_bf16")?;
        let (mut ptrs, mut x, mut ids, mut act) = (
            args.expert_gate_up_ptrs.0,
            args.x_norm.0,
            args.topk_ids.0,
            args.exp_act.0,
        );
        let (mut tokens, mut topk, mut hidden, mut inter) =
            (args.tokens, args.topk, args.hidden, args.inter);
        let mut params = [
            (&raw mut ptrs).cast::<c_void>(),
            (&raw mut x).cast::<c_void>(),
            (&raw mut ids).cast::<c_void>(),
            (&raw mut act).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut topk).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut inter).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [inter.div_ceil(4), topk, tokens],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Device-side fused MoE down GEMV + weighted sum + optional shared expert (M2).
    ///
    /// # Safety
    /// All device pointers (and every pointer in `expert_down_ptrs`) must remain
    /// live and properly sized until `stream` finishes.
    pub unsafe fn moe_grouped_down_accum_bf16(
        &self,
        stream: &Stream,
        args: MoeGroupedDownArgs,
    ) -> Result<()> {
        let func = self.moe.function(c"ion_moe_grouped_down_accum_bf16")?;
        let (mut ptrs, mut act, mut ids, mut weights, mut shared_out, mut shared_gate, mut out) = (
            args.expert_down_ptrs.0,
            args.exp_act.0,
            args.topk_ids.0,
            args.topk_weights.0,
            args.shared_out.0,
            args.shared_gate_logit.0,
            args.out.0,
        );
        let (mut tokens, mut topk, mut hidden, mut inter, mut has_shared) = (
            args.tokens,
            args.topk,
            args.hidden,
            args.inter,
            u32::from(args.has_shared),
        );
        let mut params = [
            (&raw mut ptrs).cast::<c_void>(),
            (&raw mut act).cast::<c_void>(),
            (&raw mut ids).cast::<c_void>(),
            (&raw mut weights).cast::<c_void>(),
            (&raw mut shared_out).cast::<c_void>(),
            (&raw mut shared_gate).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut topk).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut inter).cast::<c_void>(),
            (&raw mut has_shared).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [hidden.div_ceil(4), tokens, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Quantized device-side MoE Stage 1 (M3): BF16/FP8/NVFP4/AWQ gate_up + SwiGLU.
    ///
    /// # Safety
    /// All device pointers and pointer tables must remain live until `stream` finishes.
    pub unsafe fn moe_grouped_gate_up_swiglu_quant(
        &self,
        stream: &Stream,
        args: MoeGroupedGateUpQuantArgs,
    ) -> Result<()> {
        if args.format_tag == 0 {
            return unsafe {
                self.moe_grouped_gate_up_swiglu_bf16(
                    stream,
                    MoeGroupedGateUpArgs {
                        expert_gate_up_ptrs: args.expert_data_ptrs,
                        x_norm: args.x_norm,
                        topk_ids: args.topk_ids,
                        exp_act: args.exp_act,
                        tokens: args.tokens,
                        topk: args.topk,
                        hidden: args.hidden,
                        inter: args.inter,
                    },
                )
            };
        }
        let func = self
            .expert_projection_module(args.format_tag)
            .function(c"ion_moe_grouped_gate_up_swiglu_quant")?;
        let (mut data_p, mut scale_p, mut meta_p, mut ts_p, mut x, mut ids, mut act) = (
            args.expert_data_ptrs.0,
            args.expert_scale_ptrs.map_or(0u64, |p| p.0),
            args.expert_meta_ptrs.map_or(0u64, |p| p.0),
            args.expert_tensor_scales.map_or(0u64, |p| p.0),
            args.x_norm.0,
            args.topk_ids.0,
            args.exp_act.0,
        );
        let (mut tokens, mut topk, mut hidden, mut inter, mut fmt) = (
            args.tokens,
            args.topk,
            args.hidden,
            args.inter,
            gate_up_format_tag(args.format_tag, args.up_format_tag),
        );
        let mut params = [
            (&raw mut data_p).cast::<c_void>(),
            (&raw mut scale_p).cast::<c_void>(),
            (&raw mut meta_p).cast::<c_void>(),
            (&raw mut ts_p).cast::<c_void>(),
            (&raw mut x).cast::<c_void>(),
            (&raw mut ids).cast::<c_void>(),
            (&raw mut act).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut topk).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut inter).cast::<c_void>(),
            (&raw mut fmt).cast::<c_void>(),
        ];
        let shared_mem_bytes = if hidden <= 4096 { hidden * 2 } else { 0 };
        let cfg = LaunchConfig {
            grid: [inter.div_ceil(8), topk, tokens],
            block: [256, 1, 1],
            shared_mem_bytes,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Quantized device-side MoE Stage 2 (M3): BF16/FP8/NVFP4/AWQ down GEMV + weighted sum.
    ///
    /// # Safety
    /// All device pointers and pointer tables must remain live until `stream` finishes.
    pub unsafe fn moe_grouped_down_accum_quant(
        &self,
        stream: &Stream,
        args: MoeGroupedDownQuantArgs,
    ) -> Result<()> {
        if args.format_tag == 0 {
            return unsafe {
                self.moe_grouped_down_accum_bf16(
                    stream,
                    MoeGroupedDownArgs {
                        expert_down_ptrs: args.expert_data_ptrs,
                        exp_act: args.exp_act,
                        topk_ids: args.topk_ids,
                        topk_weights: args.topk_weights,
                        shared_out: args.shared_out,
                        shared_gate_logit: args.shared_gate_logit,
                        out: args.out,
                        tokens: args.tokens,
                        topk: args.topk,
                        hidden: args.hidden,
                        inter: args.inter,
                        has_shared: args.has_shared,
                    },
                )
            };
        }
        let func = self
            .expert_projection_module(args.format_tag)
            .function(c"ion_moe_grouped_down_accum_quant")?;
        let (
            mut data_p,
            mut scale_p,
            mut meta_p,
            mut ts_p,
            mut act,
            mut ids,
            mut weights,
            mut shared_out,
            mut shared_gate,
            mut out,
        ) = (
            args.expert_data_ptrs.0,
            args.expert_scale_ptrs.map_or(0u64, |p| p.0),
            args.expert_meta_ptrs.map_or(0u64, |p| p.0),
            args.expert_tensor_scales.map_or(0u64, |p| p.0),
            args.exp_act.0,
            args.topk_ids.0,
            args.topk_weights.0,
            args.shared_out.0,
            args.shared_gate_logit.0,
            args.out.0,
        );
        let (mut tokens, mut topk, mut hidden, mut inter, mut has_shared, mut fmt) = (
            args.tokens,
            args.topk,
            args.hidden,
            args.inter,
            u32::from(args.has_shared),
            args.format_tag,
        );
        let mut params = [
            (&raw mut data_p).cast::<c_void>(),
            (&raw mut scale_p).cast::<c_void>(),
            (&raw mut meta_p).cast::<c_void>(),
            (&raw mut ts_p).cast::<c_void>(),
            (&raw mut act).cast::<c_void>(),
            (&raw mut ids).cast::<c_void>(),
            (&raw mut weights).cast::<c_void>(),
            (&raw mut shared_out).cast::<c_void>(),
            (&raw mut shared_gate).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut topk).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut inter).cast::<c_void>(),
            (&raw mut has_shared).cast::<c_void>(),
            (&raw mut fmt).cast::<c_void>(),
        ];
        let act_elems = topk.saturating_mul(inter);
        let shared_mem_bytes = if act_elems <= 8192 { act_elems * 2 } else { 0 };
        let cfg = LaunchConfig {
            grid: [hidden.div_ceil(8), tokens, 1],
            block: [256, 1, 1],
            shared_mem_bytes,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Groups routed `(tok, k_slot)` items by expert ID into `<= 8`-token tiles on GPU.
    ///
    /// # Safety
    /// All device buffers in `args` must remain live and sized for `total_items` / `max_tiles`.
    pub unsafe fn moe_build_expert_tiles(
        &self,
        stream: &Stream,
        args: MoeBuildTilesArgs,
    ) -> Result<()> {
        unsafe { self.launch_build_expert_tiles(stream, c"ion_moe_build_expert_tiles", args) }
    }

    /// Builds compacted per-expert tiles (`len <= 16`) for M=16 speculative tree verification.
    ///
    /// # Safety
    /// Same buffer contracts as `moe_build_expert_tiles`.
    pub unsafe fn moe_build_expert_tiles_m16(
        &self,
        stream: &Stream,
        args: MoeBuildTilesArgs,
    ) -> Result<()> {
        unsafe { self.launch_build_expert_tiles(stream, c"ion_moe_build_expert_tiles_m16", args) }
    }

    unsafe fn launch_build_expert_tiles(
        &self,
        stream: &Stream,
        name: &std::ffi::CStr,
        args: MoeBuildTilesArgs,
    ) -> Result<()> {
        let func = self.moe.function(name)?;
        let (mut ids, mut routes, mut exps, mut starts, mut lens, mut count, mut exp_counts) = (
            args.topk_ids.0,
            args.sorted_routes.0,
            args.tile_experts.0,
            args.tile_starts.0,
            args.tile_lens.0,
            args.tile_count.0,
            args.out_expert_counts.map_or(0u64, |p| p.0),
        );
        let (mut total_items, mut num_experts) = (args.total_items, args.num_experts);
        let mut params = [
            (&raw mut ids).cast::<c_void>(),
            (&raw mut routes).cast::<c_void>(),
            (&raw mut exps).cast::<c_void>(),
            (&raw mut starts).cast::<c_void>(),
            (&raw mut lens).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
            (&raw mut exp_counts).cast::<c_void>(),
            (&raw mut total_items).cast::<c_void>(),
            (&raw mut num_experts).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [1, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Grouped-token MoE Stage 1: gate_up + SwiGLU sharing each expert weight row across `<= 8` tokens.
    ///
    /// # Safety
    /// All device pointers and pointer tables must remain live until `stream` finishes.
    pub unsafe fn moe_tiled_gate_up_swiglu_quant(
        &self,
        stream: &Stream,
        args: MoeTiledGateUpQuantArgs,
    ) -> Result<()> {
        if args.max_tiles == 0 {
            return Ok(());
        }
        let func = self
            .expert_projection_module(args.format_tag)
            .function(c"ion_moe_tiled_gate_up_swiglu_quant")?;
        let (
            mut data_p,
            mut scale_p,
            mut meta_p,
            mut ts_p,
            mut x,
            mut routes,
            mut exps,
            mut starts,
            mut lens,
            mut count,
            mut act,
        ) = (
            args.expert_data_ptrs.0,
            args.expert_scale_ptrs.map_or(0u64, |p| p.0),
            args.expert_meta_ptrs.map_or(0u64, |p| p.0),
            args.expert_tensor_scales.map_or(0u64, |p| p.0),
            args.x_norm.0,
            args.sorted_routes.0,
            args.tile_experts.0,
            args.tile_starts.0,
            args.tile_lens.0,
            args.tile_count.0,
            args.exp_act.0,
        );
        let (mut topk, mut hidden, mut inter, mut fmt) = (
            args.topk,
            args.hidden,
            args.inter,
            gate_up_format_tag(args.format_tag, args.up_format_tag),
        );
        let mut params = [
            (&raw mut data_p).cast::<c_void>(),
            (&raw mut scale_p).cast::<c_void>(),
            (&raw mut meta_p).cast::<c_void>(),
            (&raw mut ts_p).cast::<c_void>(),
            (&raw mut x).cast::<c_void>(),
            (&raw mut routes).cast::<c_void>(),
            (&raw mut exps).cast::<c_void>(),
            (&raw mut starts).cast::<c_void>(),
            (&raw mut lens).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
            (&raw mut act).cast::<c_void>(),
            (&raw mut topk).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut inter).cast::<c_void>(),
            (&raw mut fmt).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [inter.div_ceil(8), args.max_tiles, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Grouped-token MoE Stage 2: down GEMV + weighted atomicAdd into FP32 `accum`.
    ///
    /// # Safety
    /// All device pointers and pointer tables must remain live until `stream` finishes.
    pub unsafe fn moe_tiled_down_accum_quant(
        &self,
        stream: &Stream,
        args: MoeTiledDownQuantArgs,
    ) -> Result<()> {
        if args.max_tiles == 0 {
            return Ok(());
        }
        let func = self
            .expert_projection_module(args.format_tag)
            .function(c"ion_moe_tiled_down_accum_quant")?;
        let (
            mut data_p,
            mut scale_p,
            mut meta_p,
            mut ts_p,
            mut act,
            mut weights,
            mut routes,
            mut exps,
            mut starts,
            mut lens,
            mut count,
            mut accum,
        ) = (
            args.expert_data_ptrs.0,
            args.expert_scale_ptrs.map_or(0u64, |p| p.0),
            args.expert_meta_ptrs.map_or(0u64, |p| p.0),
            args.expert_tensor_scales.map_or(0u64, |p| p.0),
            args.exp_act.0,
            args.topk_weights.0,
            args.sorted_routes.0,
            args.tile_experts.0,
            args.tile_starts.0,
            args.tile_lens.0,
            args.tile_count.0,
            args.accum.0,
        );
        let (mut topk, mut hidden, mut inter, mut fmt) =
            (args.topk, args.hidden, args.inter, args.format_tag);
        let mut params = [
            (&raw mut data_p).cast::<c_void>(),
            (&raw mut scale_p).cast::<c_void>(),
            (&raw mut meta_p).cast::<c_void>(),
            (&raw mut ts_p).cast::<c_void>(),
            (&raw mut act).cast::<c_void>(),
            (&raw mut weights).cast::<c_void>(),
            (&raw mut routes).cast::<c_void>(),
            (&raw mut exps).cast::<c_void>(),
            (&raw mut starts).cast::<c_void>(),
            (&raw mut lens).cast::<c_void>(),
            (&raw mut count).cast::<c_void>(),
            (&raw mut accum).cast::<c_void>(),
            (&raw mut topk).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut inter).cast::<c_void>(),
            (&raw mut fmt).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [hidden.div_ceil(8), args.max_tiles, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}

impl KernelOps {
    /// Native NVFP4 gate/up for short Qwen4 verification blocks. Other shapes
    /// use the ordinary grouped projection.
    ///
    /// # Safety
    /// Same device-pointer contracts as `moe_grouped_gate_up_swiglu_quant`.
    /// Each token's selected expert IDs must be distinct, as produced by the router.
    pub unsafe fn moe_verify_nvfp4_gate_up(
        &self,
        stream: &Stream,
        args: MoeGroupedGateUpQuantArgs,
    ) -> Result<()> {
        if !verify_nvfp4_shape(
            args.format_tag,
            args.tokens,
            args.topk,
            args.hidden,
            args.inter,
        ) {
            return unsafe { self.moe_grouped_gate_up_swiglu_quant(stream, args) };
        }
        unsafe {
            self.launch_verify_nvfp4_projection(
                stream,
                c"ion_moe_verify_nvfp4_gate_up",
                args.expert_data_ptrs,
                args.expert_scale_ptrs.unwrap(),
                args.expert_tensor_scales,
                args.x_norm,
                args.topk_ids,
                args.exp_act,
                args.tokens,
                args.topk,
                args.inter,
            )
        }
    }

    /// Native NVFP4 down projection with deterministic per-token weighted sum.
    ///
    /// # Safety
    /// Same device-pointer contracts as `moe_grouped_down_accum_quant`.
    /// Each token's selected expert IDs must be distinct, as produced by the router.
    /// `down_rows` must cover an additional disjoint, writable
    /// `[tokens,topk,hidden]` BF16 region until the stream completes.
    pub unsafe fn moe_verify_nvfp4_down(
        &self,
        stream: &Stream,
        args: MoeGroupedDownQuantArgs,
        down_rows: DevicePtr,
    ) -> Result<()> {
        if !verify_nvfp4_shape(
            args.format_tag,
            args.tokens,
            args.topk,
            args.hidden,
            args.inter,
        ) {
            return unsafe { self.moe_grouped_down_accum_quant(stream, args) };
        }
        unsafe {
            self.launch_verify_nvfp4_projection(
                stream,
                c"ion_moe_verify_nvfp4_down",
                args.expert_data_ptrs,
                args.expert_scale_ptrs.unwrap(),
                args.expert_tensor_scales,
                args.exp_act,
                args.topk_ids,
                down_rows,
                args.tokens,
                args.topk,
                args.hidden,
            )?;
        }
        unsafe { self.finish_short_moe_down(stream, &args, down_rows) }
    }

    pub(super) unsafe fn finish_short_moe_down(
        &self,
        stream: &Stream,
        args: &MoeGroupedDownQuantArgs,
        down_rows: DevicePtr,
    ) -> Result<()> {
        let function = self.moe.function(c"ion_moe_verify_nvfp4_finish")?;
        let has_shared = u32::from(args.has_shared);
        let mut params = [
            (&raw const down_rows.0).cast_mut().cast::<c_void>(),
            (&raw const args.topk_weights.0).cast_mut().cast(),
            (&raw const args.shared_out.0).cast_mut().cast(),
            (&raw const args.shared_gate_logit.0).cast_mut().cast(),
            (&raw const args.out.0).cast_mut().cast(),
            (&raw const args.topk).cast_mut().cast(),
            (&raw const has_shared).cast_mut().cast(),
        ];
        let cfg = LaunchConfig {
            grid: [args.hidden / 256, args.tokens, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { function.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_verify_nvfp4_projection(
        &self,
        stream: &Stream,
        name: &std::ffi::CStr,
        data: DevicePtr,
        scales: DevicePtr,
        tensor_scales: Option<DevicePtr>,
        input: DevicePtr,
        ids: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        topk: u32,
        out_dim: u32,
    ) -> Result<()> {
        let function = self.moe.function(name)?;
        let route_count = tokens * topk;
        let ts = tensor_scales.map_or(0, |p| p.0);
        let mut params = [
            (&raw const data.0).cast_mut().cast::<c_void>(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const ts).cast_mut().cast(),
            (&raw const input.0).cast_mut().cast(),
            (&raw const ids.0).cast_mut().cast(),
            (&raw const out.0).cast_mut().cast(),
            (&raw const route_count).cast_mut().cast(),
            (&raw const topk).cast_mut().cast(),
        ];
        // Gate/up shares both projections and uses more registers per warp.
        let warps = if out_dim == 512 { 4 } else { 8 };
        let cfg = LaunchConfig {
            grid: [out_dim / warps, route_count, 1],
            block: [32 * warps, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { function.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}

fn verify_nvfp4_shape(format: u32, tokens: u32, topk: u32, hidden: u32, inter: u32) -> bool {
    format == 2
        && (2..=8).contains(&tokens)
        && (1..=8).contains(&topk)
        && hidden == 2048
        && inter == 512
}

impl KernelOps {
    /// Routes a short IQ gate/up block through either exact BF16 activation
    /// arithmetic or symmetric per-32 Q8 activation quantization.
    ///
    /// # Safety
    /// Same device-pointer contract as grouped gate/up. Each token's routes
    /// must select distinct experts. For Q8, workspace holds 36 bytes per
    /// 32 elements of the input, disjoint from all inputs and outputs.
    pub unsafe fn moe_iq_gate_up(
        &self,
        stream: &Stream,
        args: MoeGroupedGateUpQuantArgs,
        workspace: DevicePtr,
        q8: bool,
    ) -> Result<()> {
        if !iq_short_shape(
            args.format_tag,
            args.tokens,
            args.topk,
            args.hidden,
            args.inter,
        ) {
            return unsafe { self.moe_grouped_gate_up_swiglu_quant(stream, args) };
        }
        let input = if q8 {
            unsafe {
                self.pack_iq_q8(
                    stream,
                    args.x_norm,
                    workspace,
                    args.tokens * (args.hidden / 32),
                )?
            };
            workspace
        } else {
            args.x_norm
        };
        let kernel = match (q8, args.up_format_tag.is_some()) {
            (true, true) => c"ion_iq_q8_gate_up_mixed",
            (true, false) => c"ion_iq_q8_gate_up",
            (false, true) => c"ion_iq_exact_gate_up_mixed",
            (false, false) => c"ion_iq_exact_gate_up",
        };
        unsafe {
            self.launch_short_iq(
                stream,
                kernel,
                args.expert_data_ptrs,
                input,
                args.topk_ids,
                args.exp_act,
                args.tokens,
                args.topk,
                gate_up_format_tag(args.format_tag, args.up_format_tag),
                args.inter,
                4,
            )
        }
    }

    /// Native IQ down projection followed by rank-ordered accumulation.
    ///
    /// # Safety
    /// Same device-pointer/route contracts as grouped down. Workspace must
    /// contain a disjoint BF16 [tokens,topk,hidden] matrix, followed in Q8
    /// mode by 36 bytes per 32 elements of [tokens,topk,inter].
    pub unsafe fn moe_iq_down(
        &self,
        stream: &Stream,
        args: MoeGroupedDownQuantArgs,
        workspace: DevicePtr,
        q8: bool,
    ) -> Result<()> {
        if !iq_short_shape(
            args.format_tag,
            args.tokens,
            args.topk,
            args.hidden,
            args.inter,
        ) {
            return unsafe { self.moe_grouped_down_accum_quant(stream, args) };
        }
        let routes = args.topk * args.tokens;
        let input = if q8 {
            let temp = workspace.offset((routes * args.hidden * 2) as usize);
            unsafe { self.pack_iq_q8(stream, args.exp_act, temp, routes * (args.inter / 32))? };
            temp
        } else {
            args.exp_act
        };
        let (kernel, warp_tiles, warps) =
            if q8 && args.format_tag == 21 && args.tokens == 8 && args.topk == 8 {
                (c"ion_iq3s_q8_down_four_rows", args.hidden / 4, 2)
            } else if q8 {
                (c"ion_iq_q8_down", args.hidden, 8)
            } else {
                (c"ion_iq_exact_down", args.hidden, 8)
            };
        unsafe {
            self.launch_short_iq(
                stream,
                kernel,
                args.expert_data_ptrs,
                input,
                args.topk_ids,
                workspace,
                args.tokens,
                args.topk,
                args.format_tag,
                warp_tiles,
                warps,
            )?;
            self.finish_short_moe_down(stream, &args, workspace)
        }
    }

    unsafe fn pack_iq_q8(
        &self,
        stream: &Stream,
        input: DevicePtr,
        output: DevicePtr,
        groups: u32,
    ) -> Result<()> {
        let kernel = self.moe_iq.function(c"ion_iq_pack_q8")?;
        let mut params = [
            (&raw const input.0).cast_mut().cast(),
            (&raw const output.0).cast_mut().cast(),
            (&raw const groups).cast_mut().cast(),
        ];
        let config = LaunchConfig {
            grid: [groups.div_ceil(8), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { kernel.launch(stream, config, &mut params)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_short_iq(
        &self,
        stream: &Stream,
        name: &std::ffi::CStr,
        experts: DevicePtr,
        input: DevicePtr,
        ids: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        topk: u32,
        format: u32,
        warp_tiles: u32,
        warps: u32,
    ) -> Result<()> {
        let kernel = self.moe_iq.function(name)?;
        let routes = tokens * topk;
        let mut params = [
            (&raw const experts.0).cast_mut().cast(),
            (&raw const input.0).cast_mut().cast(),
            (&raw const ids.0).cast_mut().cast(),
            (&raw const out.0).cast_mut().cast(),
            (&raw const routes).cast_mut().cast(),
            (&raw const topk).cast_mut().cast(),
            (&raw const format).cast_mut().cast(),
        ];
        let cfg = LaunchConfig {
            grid: [warp_tiles / warps, routes, 1],
            block: [32 * warps, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { kernel.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}

fn gate_up_format_tag(gate: u32, up: Option<u32>) -> u32 {
    // Only split GGML pairs use the high byte. Existing projection tags stay intact.
    gate | (up.unwrap_or(0) << 8)
}

fn is_ggml_iq(format: u32) -> bool {
    matches!(format, 16..=19 | 21 | 22 | 29)
}

fn iq_short_shape(format: u32, tokens: u32, topk: u32, hidden: u32, inter: u32) -> bool {
    is_ggml_iq(format)
        && (1..=8).contains(&tokens)
        && (1..=8).contains(&topk)
        && hidden == 2048
        && inter == 512
}
