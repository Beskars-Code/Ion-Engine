use super::{KernelOps, MoeBuildTilesArgs, MoeGroupedDownQuantArgs, MoeGroupedGateUpQuantArgs};
use crate::autotune::AutotuneCache;
use crate::error::{KernelError, Result};
use crate::images;
use ion_hal::{DevicePtr, LaunchConfig, Module, Region, Stream};
use std::ffi::{CStr, c_void};

const ROWS: usize = 8;
const MAX_FAST_ROWS: usize = 16;
const TOPK: usize = 8;
const HIDDEN: usize = 2048;
const INTER: usize = 512;
pub(crate) const W3_COMPACT_DOWN: &CStr = c"tc_down_ns_v3_m16_compact";

fn packed_layout(rows: usize) -> (usize, usize, usize) {
    let packed_values = rows * TOPK * INTER;
    let packed_scales = packed_values / 8;
    let row_scales = rows * TOPK * 4;
    (packed_values, packed_scales, row_scales)
}

pub fn w3_workspace_bytes(tokens: usize, residual_verify: bool) -> usize {
    let fast_rows = if tokens >= MAX_FAST_ROWS {
        MAX_FAST_ROWS
    } else {
        tokens.min(ROWS)
    };
    let projections = fast_rows * TOPK * HIDDEN * 2;
    if residual_verify && fast_rows >= ROWS {
        let (values, scales, row_scales) = packed_layout(fast_rows);
        projections + values + scales + row_scales
    } else {
        projections
    }
}

pub(super) struct W3Kernels {
    bf16: Module,
    fp4: Option<Module>,
    prefill: Option<Module>,
}

impl KernelOps {
    pub fn configure_w3_autotune(&mut self, cache: &AutotuneCache) {
        self.w3_compact_down_grid_y = cache.w3_compact_down_grid_y();
    }

    pub fn enable_w3(&mut self, residual_verify: bool) -> Result<()> {
        self.w3 = Some(W3Kernels {
            bf16: images::load_embedded("w3_bf16")?,
            fp4: if residual_verify {
                images::optional_arch_module("w3_fp4")?
            } else {
                None
            },
            prefill: if residual_verify {
                images::optional_arch_module("moe_prefill")?
            } else {
                None
            },
        });
        Ok(())
    }

    pub fn has_w3_fp4(&self) -> bool {
        self.w3.as_ref().is_some_and(|k| k.fp4.is_some())
    }

    pub fn w3_prefill_fits(&self, tokens: usize, workspace_bytes: usize) -> bool {
        let (values, scales, row_scales) = packed_layout(tokens);
        let projections = tokens * TOPK * HIDDEN * size_of::<u16>();
        self.w3.as_ref().is_some_and(|k| k.prefill.is_some())
            && projections + values + scales + row_scales <= workspace_bytes
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn w3_moe_prefill(
        &self,
        stream: &Stream,
        gate: &MoeGroupedGateUpQuantArgs,
        down: &MoeGroupedDownQuantArgs,
        tiles: MoeBuildTilesArgs,
        workspace: &Region,
    ) -> Result<()> {
        let module = self
            .w3
            .as_ref()
            .and_then(|k| k.prefill.as_ref())
            .ok_or(KernelError::InvalidW3("moe_prefill module not initialized"))?;
        let tokens = down.tokens;
        let rows = tokens as usize;
        let routes = tokens * TOPK as u32;
        let projection_bytes = routes as usize * HIDDEN * size_of::<u16>();
        let (packed_values, packed_scales, row_scale_bytes) = packed_layout(rows);
        let scratch = workspace.subregion(
            0,
            projection_bytes + packed_values + packed_scales + row_scale_bytes,
        )?;
        let projections = scratch.device_ptr();
        let values = projections.offset(projection_bytes);
        let scales = values.offset(packed_values);
        let row_scales = scales.offset(packed_scales);
        let max_tiles = routes.min(tiles.num_experts + routes / 16);
        let tile_ptrs = [
            tiles.sorted_routes,
            tiles.tile_experts,
            tiles.tile_starts,
            tiles.tile_lens,
            tiles.tile_count,
        ];
        let (gate_splits, gate_scales) =
            w3_prefill_bank(gate.expert_splits, gate.expert_tensor_scales)?;
        let (down_splits, down_scales) =
            w3_prefill_bank(down.expert_splits, down.expert_tensor_scales)?;
        let matrix_args = |data, splits, scales_ptr, output| {
            [
                data,
                splits,
                scales_ptr,
                values,
                scales,
                row_scales,
                tile_ptrs[0],
                tile_ptrs[1],
                tile_ptrs[2],
                tile_ptrs[3],
                tile_ptrs[4],
                down.topk_weights,
                output,
            ]
        };
        let width = HIDDEN as u32;
        let mut pack_gate = [
            (&raw const gate.x_norm.0).cast_mut().cast::<c_void>(),
            (&raw const values.0).cast_mut().cast(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw const tokens).cast_mut().cast(),
            (&raw const width).cast_mut().cast(),
        ];
        let mut pack_down = [
            (&raw const gate.exp_act.0).cast_mut().cast::<c_void>(),
            (&raw const down.topk_weights.0).cast_mut().cast(),
            (&raw const values.0).cast_mut().cast(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw const routes).cast_mut().cast(),
        ];
        unsafe {
            self.moe_build_expert_tiles_m16(stream, tiles)?;
            module.function(c"ion_pack_a4r_h2048")?.launch(
                stream,
                launch(tokens, 1, 256, 0),
                &mut pack_gate,
            )?;
            w3_prefill_matmul(
                module,
                stream,
                c"ion_w3_prefill_gate",
                launch(INTER as u32 / 16, max_tiles, 128, 0),
                matrix_args(
                    gate.expert_data_ptrs,
                    gate_splits,
                    gate_scales,
                    gate.exp_act,
                ),
                tokens,
            )?;
            module.function(c"ion_w3_prefill_pack_down")?.launch(
                stream,
                launch(routes, 1, 256, 0),
                &mut pack_down,
            )?;
            w3_prefill_matmul(
                module,
                stream,
                c"ion_w3_prefill_down",
                launch(width / 64, max_tiles, 128, 0),
                matrix_args(down.expert_data_ptrs, down_splits, down_scales, projections),
                tokens,
            )?;
            self.finish_short_moe_down(stream, down, projections)?;
        }
        Ok(())
    }

    pub fn w3_tiled_max_tokens(workspace_bytes: usize) -> usize {
        let per_tok = TOPK * HIDDEN * 2 + TOPK * INTER + TOPK * (INTER / 8) + TOPK * 4;
        (workspace_bytes.saturating_sub(256) / per_tok).min(256)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn w3_moe_tiled(
        &self,
        stream: &Stream,
        gate_data_ptrs: DevicePtr,
        gate_format_tag: u32,
        gate_splits: Option<DevicePtr>,
        gate_bank_scales: Option<DevicePtr>,
        x_norm: DevicePtr,
        down: &MoeGroupedDownQuantArgs,
        sorted_routes: DevicePtr,
        tile_experts: DevicePtr,
        tile_starts: DevicePtr,
        tile_lens: DevicePtr,
        tile_count: DevicePtr,
        workspace: &Region,
        max_tiles: u32,
    ) -> Result<()> {
        let kernels = self
            .w3
            .as_ref()
            .and_then(|k| k.fp4.as_ref())
            .ok_or(KernelError::InvalidW3("w3_fp4 module not initialized"))?;
        let tokens = down.tokens;
        let rows = tokens as usize;
        let routes = rows * TOPK;
        let proj_bytes = (routes * HIDDEN * 2).next_multiple_of(256);
        let (packed_values, packed_scales, row_scales_bytes) = packed_layout(rows);
        let needed = proj_bytes + packed_values + packed_scales + row_scales_bytes;
        let scratch = workspace.subregion(0, needed)?;
        let temp_proj = scratch.device_ptr();
        let values = temp_proj.offset(proj_bytes);
        let scales = values.offset(packed_values);
        let row_scales = scales.offset(packed_scales);

        let mut gate_rows = tokens;
        let mut gate_width = HIDDEN as u32;
        let mut down_rows = routes as u32;
        let mut pack_gate = [
            (&raw const x_norm.0).cast_mut().cast::<c_void>(),
            (&raw const values.0).cast_mut().cast(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw mut gate_rows).cast::<c_void>(),
            (&raw mut gate_width).cast::<c_void>(),
        ];
        let mut swiglu_pack = [
            (&raw const temp_proj.0).cast_mut().cast::<c_void>(),
            (&raw const values.0).cast_mut().cast(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw mut down_rows).cast::<c_void>(),
        ];
        let shared_bytes = 16 * 128;
        let mut n_tok = tokens;
        let mut n_routes = routes as u32;
        let gate_v3 = gate_format_tag == 68;
        let down_v3 = down.format_tag == 68;
        unsafe {
            let pack_fn = if gate_v3 {
                c"ion_pack_a4r_h2048"
            } else {
                c"ion_pack_a4r"
            };
            kernels
                .function(pack_fn)?
                .launch(stream, launch(tokens, 1, 256, 0), &mut pack_gate)?;
            if gate_v3 {
                let splits = gate_splits.ok_or(KernelError::InvalidW3(
                    "neuron-split v3 gate_up requires expert splits table",
                ))?;
                let bank_scales = gate_bank_scales.ok_or(KernelError::InvalidW3(
                    "neuron-split v3 gate_up requires bank scales table",
                ))?;
                let mut params = [
                    (&raw const gate_data_ptrs.0).cast_mut().cast::<c_void>(),
                    (&raw const splits.0).cast_mut().cast(),
                    (&raw const bank_scales.0).cast_mut().cast(),
                    (&raw const values.0).cast_mut().cast(),
                    (&raw const scales.0).cast_mut().cast(),
                    (&raw const row_scales.0).cast_mut().cast(),
                    (&raw const sorted_routes.0).cast_mut().cast(),
                    (&raw const tile_experts.0).cast_mut().cast(),
                    (&raw const tile_starts.0).cast_mut().cast(),
                    (&raw const tile_lens.0).cast_mut().cast(),
                    (&raw const tile_count.0).cast_mut().cast(),
                    (&raw const temp_proj.0).cast_mut().cast(),
                    (&raw mut n_tok).cast::<c_void>(),
                    (&raw mut n_routes).cast::<c_void>(),
                ];
                kernels.function(c"tc_gate_ns_v3_tiled")?.launch(
                    stream,
                    launch((2 * INTER) as u32 / 16, max_tiles, 128, shared_bytes),
                    &mut params,
                )?;
            } else if gate_format_tag == 67 {
                let splits = gate_splits.ok_or(KernelError::InvalidW3(
                    "neuron-split gate_up requires expert splits table",
                ))?;
                let mut params = [
                    (&raw const gate_data_ptrs.0).cast_mut().cast::<c_void>(),
                    (&raw const splits.0).cast_mut().cast(),
                    (&raw const values.0).cast_mut().cast(),
                    (&raw const scales.0).cast_mut().cast(),
                    (&raw const row_scales.0).cast_mut().cast(),
                    (&raw const sorted_routes.0).cast_mut().cast(),
                    (&raw const tile_experts.0).cast_mut().cast(),
                    (&raw const tile_starts.0).cast_mut().cast(),
                    (&raw const tile_lens.0).cast_mut().cast(),
                    (&raw const tile_count.0).cast_mut().cast(),
                    (&raw const temp_proj.0).cast_mut().cast(),
                    (&raw mut n_tok).cast::<c_void>(),
                    (&raw mut n_routes).cast::<c_void>(),
                ];
                kernels.function(c"tc_gate_ns_tiled")?.launch(
                    stream,
                    launch((2 * INTER) as u32 / 16, max_tiles, 128, shared_bytes),
                    &mut params,
                )?;
            } else {
                let gate_name = match gate_format_tag {
                    66 => c"tc_gate_w2_tiled",
                    65 => c"tc_gate_r_v2_tiled",
                    _ => c"tc_gate_r_tiled",
                };
                let mut params = [
                    (&raw const gate_data_ptrs.0).cast_mut().cast::<c_void>(),
                    (&raw const values.0).cast_mut().cast(),
                    (&raw const scales.0).cast_mut().cast(),
                    (&raw const row_scales.0).cast_mut().cast(),
                    (&raw const sorted_routes.0).cast_mut().cast(),
                    (&raw const tile_experts.0).cast_mut().cast(),
                    (&raw const tile_starts.0).cast_mut().cast(),
                    (&raw const tile_lens.0).cast_mut().cast(),
                    (&raw const tile_count.0).cast_mut().cast(),
                    (&raw const temp_proj.0).cast_mut().cast(),
                    (&raw mut n_tok).cast::<c_void>(),
                    (&raw mut n_routes).cast::<c_void>(),
                ];
                kernels.function(gate_name)?.launch(
                    stream,
                    launch((2 * INTER) as u32 / 16, max_tiles, 128, shared_bytes),
                    &mut params,
                )?;
            }
            let swiglu_fn = if down_v3 {
                c"tc_swiglu_pack_a4r_h64"
            } else {
                c"tc_swiglu_pack_a4r"
            };
            kernels.function(swiglu_fn)?.launch(
                stream,
                launch(down_rows, 1, 256, 0),
                &mut swiglu_pack,
            )?;
            if down_v3 {
                let splits = down.expert_splits.ok_or(KernelError::InvalidW3(
                    "neuron-split v3 down requires expert splits table",
                ))?;
                let bank_scales = down.expert_tensor_scales.ok_or(KernelError::InvalidW3(
                    "neuron-split v3 down requires bank scales table",
                ))?;
                let mut params = [
                    (&raw const down.expert_data_ptrs.0)
                        .cast_mut()
                        .cast::<c_void>(),
                    (&raw const splits.0).cast_mut().cast(),
                    (&raw const bank_scales.0).cast_mut().cast(),
                    (&raw const values.0).cast_mut().cast(),
                    (&raw const scales.0).cast_mut().cast(),
                    (&raw const row_scales.0).cast_mut().cast(),
                    (&raw const sorted_routes.0).cast_mut().cast(),
                    (&raw const tile_experts.0).cast_mut().cast(),
                    (&raw const tile_starts.0).cast_mut().cast(),
                    (&raw const tile_lens.0).cast_mut().cast(),
                    (&raw const tile_count.0).cast_mut().cast(),
                    (&raw const temp_proj.0).cast_mut().cast(),
                    (&raw mut n_tok).cast::<c_void>(),
                    (&raw mut n_routes).cast::<c_void>(),
                ];
                kernels.function(c"tc_down_ns_v3_tiled")?.launch(
                    stream,
                    launch(HIDDEN as u32 / 16, max_tiles, 128, shared_bytes),
                    &mut params,
                )?;
            } else if down.format_tag == 67 {
                let splits = down.expert_splits.ok_or(KernelError::InvalidW3(
                    "neuron-split down requires expert splits table",
                ))?;
                let mut params = [
                    (&raw const down.expert_data_ptrs.0)
                        .cast_mut()
                        .cast::<c_void>(),
                    (&raw const splits.0).cast_mut().cast(),
                    (&raw const values.0).cast_mut().cast(),
                    (&raw const scales.0).cast_mut().cast(),
                    (&raw const row_scales.0).cast_mut().cast(),
                    (&raw const sorted_routes.0).cast_mut().cast(),
                    (&raw const tile_experts.0).cast_mut().cast(),
                    (&raw const tile_starts.0).cast_mut().cast(),
                    (&raw const tile_lens.0).cast_mut().cast(),
                    (&raw const tile_count.0).cast_mut().cast(),
                    (&raw const temp_proj.0).cast_mut().cast(),
                    (&raw mut n_tok).cast::<c_void>(),
                    (&raw mut n_routes).cast::<c_void>(),
                ];
                kernels.function(c"tc_down_ns_tiled")?.launch(
                    stream,
                    launch(HIDDEN as u32 / 16, max_tiles, 128, shared_bytes),
                    &mut params,
                )?;
            } else {
                let down_name = match down.format_tag {
                    66 => c"tc_down_w2_tiled",
                    65 => c"tc_down_r_v2_tiled",
                    _ => c"tc_down_r_tiled",
                };
                let mut params = [
                    (&raw const down.expert_data_ptrs.0)
                        .cast_mut()
                        .cast::<c_void>(),
                    (&raw const values.0).cast_mut().cast(),
                    (&raw const scales.0).cast_mut().cast(),
                    (&raw const row_scales.0).cast_mut().cast(),
                    (&raw const sorted_routes.0).cast_mut().cast(),
                    (&raw const tile_experts.0).cast_mut().cast(),
                    (&raw const tile_starts.0).cast_mut().cast(),
                    (&raw const tile_lens.0).cast_mut().cast(),
                    (&raw const tile_count.0).cast_mut().cast(),
                    (&raw const temp_proj.0).cast_mut().cast(),
                    (&raw mut n_tok).cast::<c_void>(),
                    (&raw mut n_routes).cast::<c_void>(),
                ];
                kernels.function(down_name)?.launch(
                    stream,
                    launch(HIDDEN as u32 / 16, max_tiles, 128, shared_bytes),
                    &mut params,
                )?;
            }
            self.finish_short_moe_down(stream, down, temp_proj)?;
        }
        Ok(())
    }

    pub unsafe fn w3_moe(
        &self,
        stream: &Stream,
        gate: MoeGroupedGateUpQuantArgs,
        down: MoeGroupedDownQuantArgs,
        workspace: &Region,
        verify: bool,
    ) -> Result<()> {
        if gate.tokens == 0
            || gate.tokens != down.tokens
            || !matches!(gate.format_tag, 64..=68)
            || !matches!(down.format_tag, 64..=68)
            || [
                (gate.hidden, gate.inter, gate.topk),
                (down.hidden, down.inter, down.topk),
            ]
            .iter()
            .any(|&dims| dims != (2048, 512, 8))
        {
            return Err(KernelError::InvalidW3(
                "expected W2/W3 E2M1 formats with matching row counts, H2048, I512 and top8",
            ));
        }
        let kernels = self
            .w3
            .as_ref()
            .ok_or(KernelError::InvalidW3("modules were not initialized"))?;
        let fast = kernels
            .fp4
            .as_ref()
            .filter(|_| verify && matches!(gate.tokens as usize, ROWS | MAX_FAST_ROWS));
        let scratch =
            workspace.subregion(0, w3_workspace_bytes(gate.tokens as usize, fast.is_some()))?;
        let temp = scratch.device_ptr();
        if let Some(module) = fast {
            unsafe {
                project_residual_block(module, stream, &gate, &down, temp, None)?;
                self.finish_short_moe_down(stream, &down, temp)?;
            }
            return Ok(());
        }

        let gate_name = match gate.format_tag {
            66 => c"w2_gate16",
            65 => c"w3_gate16_v2",
            _ => c"w3_gate16",
        };
        let down_name = match down.format_tag {
            66 => c"w2_down16",
            65 => c"w3_down16_v2",
            _ => c"w3_down16",
        };
        for start in (0..gate.tokens as usize).step_by(ROWS) {
            let rows = (gate.tokens as usize - start).min(ROWS) as u32;
            let route = start * TOPK;
            let ids = gate.topk_ids.offset(route * 4);
            let x = gate.x_norm.offset(start * HIDDEN * 2);
            unsafe {
                if gate.format_tag == 68 {
                    let splits = gate.expert_splits.ok_or(KernelError::InvalidW3(
                        "neuron-split v3 gate_up requires expert splits table",
                    ))?;
                    let bank_scales = gate.expert_tensor_scales.ok_or(KernelError::InvalidW3(
                        "neuron-split v3 gate_up requires bank scales table",
                    ))?;
                    pointers(
                        &kernels.bf16,
                        stream,
                        c"ion_hadamard_2048_bf16",
                        launch(rows, 1, 256, 0),
                        [x, temp],
                    )?;
                    pointers(
                        &kernels.bf16,
                        stream,
                        c"wns_v3_gate16",
                        launch(INTER as u32 / 4, rows * 8, 128, 0),
                        [
                            gate.expert_data_ptrs,
                            splits,
                            bank_scales,
                            ids,
                            temp,
                            gate.exp_act,
                        ],
                    )?;
                } else if gate.format_tag == 67 {
                    let splits = gate.expert_splits.ok_or(KernelError::InvalidW3(
                        "neuron-split gate_up requires expert splits table",
                    ))?;
                    pointers(
                        &kernels.bf16,
                        stream,
                        c"wns_gate16",
                        launch(INTER as u32 / 4, rows * 8, 128, 0),
                        [gate.expert_data_ptrs, splits, ids, x, gate.exp_act],
                    )?;
                } else {
                    pointers(
                        &kernels.bf16,
                        stream,
                        gate_name,
                        launch(INTER as u32 / 4, rows * 8, 128, 0),
                        [gate.expert_data_ptrs, ids, x, gate.exp_act],
                    )?;
                }
                if down.format_tag == 68 {
                    let splits = down.expert_splits.ok_or(KernelError::InvalidW3(
                        "neuron-split v3 down requires expert splits table",
                    ))?;
                    let bank_scales = down.expert_tensor_scales.ok_or(KernelError::InvalidW3(
                        "neuron-split v3 down requires bank scales table",
                    ))?;
                    pointers(
                        &kernels.bf16,
                        stream,
                        c"ion_hadamard_64_bf16",
                        launch(rows * 8, 1, 256, 0),
                        [gate.exp_act],
                    )?;
                    pointers(
                        &kernels.bf16,
                        stream,
                        c"wns_v3_down16",
                        launch(HIDDEN as u32 / 4, rows * 8, 128, 0),
                        [
                            down.expert_data_ptrs,
                            splits,
                            bank_scales,
                            ids,
                            gate.exp_act,
                            temp,
                        ],
                    )?;
                } else if down.format_tag == 67 {
                    let splits = down.expert_splits.ok_or(KernelError::InvalidW3(
                        "neuron-split down requires expert splits table",
                    ))?;
                    pointers(
                        &kernels.bf16,
                        stream,
                        c"wns_down16",
                        launch(HIDDEN as u32 / 4, rows * 8, 128, 0),
                        [down.expert_data_ptrs, splits, ids, gate.exp_act, temp],
                    )?;
                } else {
                    pointers(
                        &kernels.bf16,
                        stream,
                        down_name,
                        launch(HIDDEN as u32 / 4, rows * 8, 128, 0),
                        [down.expert_data_ptrs, ids, gate.exp_act, temp],
                    )?;
                }
                let finish = MoeGroupedDownQuantArgs {
                    tokens: rows,
                    topk_weights: down.topk_weights.offset(route * 4),
                    shared_out: down.shared_out.offset(start * HIDDEN * 2),
                    shared_gate_logit: down.shared_gate_logit.offset(start * 2),
                    out: down.out.offset(start * HIDDEN * 2),
                    ..down
                };
                self.finish_short_moe_down(stream, &finish, temp)?;
            }
        }
        Ok(())
    }

    pub unsafe fn pack_w3_moe_compact_m16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        gate_format: u32,
        tiles: &MoeBuildTilesArgs,
        workspace: &Region,
        shared_swiglu: Option<(DevicePtr, DevicePtr, u32)>,
    ) -> Result<()> {
        let rows = MAX_FAST_ROWS;
        let (packed_values, packed_scales, _) = packed_layout(rows);
        let scratch = workspace.subregion(0, w3_workspace_bytes(rows, true))?;
        let values = scratch.device_ptr().offset(rows * TOPK * HIDDEN * 2);
        let scales = values.offset(packed_values);
        let row_scales = scales.offset(packed_scales);
        let gate_rows = rows as u32;
        let (shared_gu, shared_act, shared_inter) =
            shared_swiglu.unwrap_or((DevicePtr(0), DevicePtr(0), 0));
        let hadamard = u32::from(gate_format == 68);
        let expert_counts = tiles.out_expert_counts.map_or(0, |p| p.0);
        let mut pack_tiles = [
            (&raw const x.0).cast_mut().cast::<c_void>(),
            (&raw const values.0).cast_mut().cast(),
            (&raw const scales.0).cast_mut().cast(),
            (&raw const row_scales.0).cast_mut().cast(),
            (&raw const tiles.topk_ids.0).cast_mut().cast(),
            (&raw const tiles.sorted_routes.0).cast_mut().cast(),
            (&raw const tiles.tile_experts.0).cast_mut().cast(),
            (&raw const tiles.tile_starts.0).cast_mut().cast(),
            (&raw const tiles.tile_lens.0).cast_mut().cast(),
            (&raw const tiles.tile_count.0).cast_mut().cast(),
            (&raw const expert_counts).cast_mut().cast(),
            (&raw const tiles.total_items).cast_mut().cast(),
            (&raw const tiles.num_experts).cast_mut().cast(),
            (&raw const gate_rows).cast_mut().cast(),
            (&raw const hadamard).cast_mut().cast(),
            (&raw const shared_gu.0).cast_mut().cast(),
            (&raw const shared_act.0).cast_mut().cast(),
            (&raw const shared_inter).cast_mut().cast(),
        ];
        unsafe {
            self.moe.function(c"ion_moe_pack_tiles_m16")?.launch(
                stream,
                launch(
                    gate_rows + 1 + (gate_rows * shared_inter).div_ceil(256),
                    1,
                    256,
                    0,
                ),
                &mut pack_tiles,
            )?;
        }
        Ok(())
    }

    pub unsafe fn project_w3_moe_compact_m16(
        &self,
        stream: &Stream,
        gate: MoeGroupedGateUpQuantArgs,
        down: MoeGroupedDownQuantArgs,
        tiles: MoeBuildTilesArgs,
        workspace: &Region,
    ) -> Result<()> {
        let kernels = self
            .w3
            .as_ref()
            .ok_or(KernelError::InvalidW3("modules were not initialized"))?;
        let module = kernels
            .fp4
            .as_ref()
            .ok_or(KernelError::InvalidW3("w3_fp4 module not initialized"))?;
        let scratch = workspace.subregion(0, w3_workspace_bytes(MAX_FAST_ROWS, true))?;
        let temp = scratch.device_ptr();
        unsafe {
            project_residual_block(
                module,
                stream,
                &gate,
                &down,
                temp,
                Some((&tiles, self.w3_compact_down_grid_y)),
            )?;
            self.finish_short_moe_down(stream, &down, temp)?;
        }
        Ok(())
    }
}

fn launch(x: u32, y: u32, threads: u32, shared: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [x, y, 1],
        block: [threads, 1, 1],
        shared_mem_bytes: shared,
    }
}

pub(crate) fn w3_compact_down_launch(grid_y: u32) -> LaunchConfig {
    launch(HIDDEN as u32 / 16, grid_y, 128, 32 * 128)
}

fn w3_prefill_bank(
    splits: Option<DevicePtr>,
    scales: Option<DevicePtr>,
) -> Result<(DevicePtr, DevicePtr)> {
    splits.zip(scales).ok_or(KernelError::InvalidW3(
        "neuron-split v3 prefill requires splits and bank scales",
    ))
}

unsafe fn w3_prefill_matmul(
    module: &Module,
    stream: &Stream,
    name: &CStr,
    config: LaunchConfig,
    addresses: [DevicePtr; 13],
    tokens: u32,
) -> Result<()> {
    let mut params = std::array::from_fn::<_, 14, _>(|i| match i {
        13 => (&raw const tokens).cast_mut().cast::<c_void>(),
        _ => (&raw const addresses[i].0).cast_mut().cast(),
    });
    unsafe { module.function(name)?.launch(stream, config, &mut params)? };
    Ok(())
}

unsafe fn pointers<const N: usize>(
    module: &Module,
    stream: &Stream,
    name: &CStr,
    config: LaunchConfig,
    addresses: [DevicePtr; N],
) -> Result<()> {
    let mut params =
        std::array::from_fn::<_, N, _>(|i| (&raw const addresses[i].0).cast_mut().cast::<c_void>());
    unsafe {
        module.function(name)?.launch(stream, config, &mut params)?;
    }
    Ok(())
}

unsafe fn project_residual_block(
    module: &Module,
    stream: &Stream,
    gate: &MoeGroupedGateUpQuantArgs,
    down: &MoeGroupedDownQuantArgs,
    temp: DevicePtr,
    compact_m16: Option<(&MoeBuildTilesArgs, u32)>,
) -> Result<()> {
    let rows = gate.tokens as usize;
    let is_m16 = rows == MAX_FAST_ROWS;
    let (packed_values, packed_scales, _) = packed_layout(rows);
    let values = temp.offset(rows * TOPK * HIDDEN * 2);
    let scales = values.offset(packed_values);
    let row_scales = scales.offset(packed_scales);
    let use_compact = is_m16 && compact_m16.is_some();
    let gate_name = match (gate.format_tag, is_m16, use_compact) {
        (66, true, true) => c"tc_gate_w2_m16_compact",
        (66, true, false) => c"tc_gate_w2_m16",
        (66, false, _) => c"tc_gate_w2",
        (65, true, true) => c"tc_gate_r_v2_m16_compact",
        (65, true, false) => c"tc_gate_r_v2_m16",
        (65, false, _) => c"tc_gate_r_v2",
        (_, true, true) => c"tc_gate_r_m16_compact",
        (_, true, false) => c"tc_gate_r_m16",
        (_, false, _) => c"tc_gate_r",
    };
    let down_name = match (down.format_tag, is_m16, use_compact) {
        (66, true, true) => c"tc_down_w2_m16_compact",
        (66, true, false) => c"tc_down_w2_m16",
        (66, false, _) => c"tc_down_w2",
        (65, true, true) => c"tc_down_r_v2_m16_compact",
        (65, true, false) => c"tc_down_r_v2_m16",
        (65, false, _) => c"tc_down_r_v2",
        (_, true, true) => c"tc_down_r_m16_compact",
        (_, true, false) => c"tc_down_r_m16",
        (_, false, _) => c"tc_down_r",
    };
    let gate_rows = rows as u32;
    let gate_width = 2048u32;
    let down_rows = (rows * TOPK) as u32;
    let shared_bytes = if is_m16 { 32 * 128 } else { 16 * 128 };
    let mut pack_gate = [
        (&raw const gate.x_norm.0).cast_mut().cast::<c_void>(),
        (&raw const values.0).cast_mut().cast(),
        (&raw const scales.0).cast_mut().cast(),
        (&raw const row_scales.0).cast_mut().cast(),
        (&raw const gate_rows).cast_mut().cast(),
        (&raw const gate_width).cast_mut().cast(),
    ];
    let mut swiglu_pack = [
        (&raw const temp.0).cast_mut().cast::<c_void>(),
        (&raw const values.0).cast_mut().cast(),
        (&raw const scales.0).cast_mut().cast(),
        (&raw const row_scales.0).cast_mut().cast(),
        (&raw const down_rows).cast_mut().cast(),
    ];
    let gate_v3 = gate.format_tag == 68;
    let down_v3 = down.format_tag == 68;
    unsafe {
        let pack_fn = if gate_v3 {
            c"ion_pack_a4r_h2048"
        } else {
            c"ion_pack_a4r"
        };
        if !use_compact {
            module.function(pack_fn)?.launch(
                stream,
                launch(gate_rows, 1, 256, 0),
                &mut pack_gate,
            )?;
        }
        if let Some((tiles, _)) = compact_m16.filter(|_| is_m16) {
            if gate_v3 {
                let splits = gate.expert_splits.ok_or(KernelError::InvalidW3(
                    "neuron-split v3 gate_up requires expert splits table",
                ))?;
                let bank_scales = gate.expert_tensor_scales.ok_or(KernelError::InvalidW3(
                    "neuron-split v3 gate_up requires bank scales table",
                ))?;
                pointers(
                    module,
                    stream,
                    c"tc_gate_ns_v3_m16_compact",
                    launch(1024 / 16, 64, 128, shared_bytes),
                    [
                        gate.expert_data_ptrs,
                        splits,
                        bank_scales,
                        values,
                        scales,
                        row_scales,
                        tiles.sorted_routes,
                        tiles.tile_experts,
                        tiles.tile_starts,
                        tiles.tile_lens,
                        tiles.tile_count,
                        temp,
                    ],
                )?;
            } else if gate.format_tag == 67 {
                let splits = gate.expert_splits.ok_or(KernelError::InvalidW3(
                    "neuron-split gate_up requires expert splits table",
                ))?;
                pointers(
                    module,
                    stream,
                    c"tc_gate_ns_m16_compact",
                    launch(1024 / 16, 64, 128, shared_bytes),
                    [
                        gate.expert_data_ptrs,
                        splits,
                        values,
                        scales,
                        row_scales,
                        tiles.sorted_routes,
                        tiles.tile_experts,
                        tiles.tile_starts,
                        tiles.tile_lens,
                        tiles.tile_count,
                        temp,
                    ],
                )?;
            } else {
                pointers(
                    module,
                    stream,
                    gate_name,
                    launch(1024 / 16, down_rows, 128, shared_bytes),
                    [
                        gate.expert_data_ptrs,
                        values,
                        scales,
                        row_scales,
                        tiles.sorted_routes,
                        tiles.tile_experts,
                        tiles.tile_starts,
                        tiles.tile_lens,
                        tiles.tile_count,
                        temp,
                    ],
                )?;
            }
        } else if gate_v3 {
            let splits = gate.expert_splits.ok_or(KernelError::InvalidW3(
                "neuron-split v3 gate_up requires expert splits table",
            ))?;
            let bank_scales = gate.expert_tensor_scales.ok_or(KernelError::InvalidW3(
                "neuron-split v3 gate_up requires bank scales table",
            ))?;
            let name = if is_m16 {
                c"tc_gate_ns_v3_m16"
            } else {
                c"tc_gate_ns_v3"
            };
            pointers(
                module,
                stream,
                name,
                launch(1024 / 16, down_rows, 128, shared_bytes),
                [
                    gate.expert_data_ptrs,
                    splits,
                    bank_scales,
                    values,
                    scales,
                    row_scales,
                    gate.topk_ids,
                    temp,
                ],
            )?;
        } else if gate.format_tag == 67 {
            let splits = gate.expert_splits.ok_or(KernelError::InvalidW3(
                "neuron-split gate_up requires expert splits table",
            ))?;
            let name = if is_m16 {
                c"tc_gate_ns_m16"
            } else {
                c"tc_gate_ns"
            };
            pointers(
                module,
                stream,
                name,
                launch(1024 / 16, down_rows, 128, shared_bytes),
                [
                    gate.expert_data_ptrs,
                    splits,
                    values,
                    scales,
                    row_scales,
                    gate.topk_ids,
                    temp,
                ],
            )?;
        } else {
            pointers(
                module,
                stream,
                gate_name,
                launch(1024 / 16, down_rows, 128, shared_bytes),
                [
                    gate.expert_data_ptrs,
                    values,
                    scales,
                    row_scales,
                    gate.topk_ids,
                    temp,
                ],
            )?;
        }
        let swiglu_fn = if down_v3 {
            c"tc_swiglu_pack_a4r_h64"
        } else {
            c"tc_swiglu_pack_a4r"
        };
        module.function(swiglu_fn)?.launch(
            stream,
            launch(down_rows, 1, 256, 0),
            &mut swiglu_pack,
        )?;
        if let Some((tiles, grid_y)) = compact_m16.filter(|_| is_m16) {
            if down_v3 {
                let splits = down.expert_splits.ok_or(KernelError::InvalidW3(
                    "neuron-split v3 down requires expert splits table",
                ))?;
                let bank_scales = down.expert_tensor_scales.ok_or(KernelError::InvalidW3(
                    "neuron-split v3 down requires bank scales table",
                ))?;
                pointers(
                    module,
                    stream,
                    W3_COMPACT_DOWN,
                    w3_compact_down_launch(grid_y),
                    [
                        down.expert_data_ptrs,
                        splits,
                        bank_scales,
                        values,
                        scales,
                        row_scales,
                        tiles.sorted_routes,
                        tiles.tile_experts,
                        tiles.tile_starts,
                        tiles.tile_lens,
                        tiles.tile_count,
                        temp,
                    ],
                )?;
            } else if down.format_tag == 67 {
                let splits = down.expert_splits.ok_or(KernelError::InvalidW3(
                    "neuron-split down requires expert splits table",
                ))?;
                pointers(
                    module,
                    stream,
                    c"tc_down_ns_m16_compact",
                    launch(2048 / 16, 64, 128, shared_bytes),
                    [
                        down.expert_data_ptrs,
                        splits,
                        values,
                        scales,
                        row_scales,
                        tiles.sorted_routes,
                        tiles.tile_experts,
                        tiles.tile_starts,
                        tiles.tile_lens,
                        tiles.tile_count,
                        temp,
                    ],
                )?;
            } else {
                pointers(
                    module,
                    stream,
                    down_name,
                    launch(2048 / 16, down_rows, 128, shared_bytes),
                    [
                        down.expert_data_ptrs,
                        values,
                        scales,
                        row_scales,
                        tiles.sorted_routes,
                        tiles.tile_experts,
                        tiles.tile_starts,
                        tiles.tile_lens,
                        tiles.tile_count,
                        temp,
                    ],
                )?;
            }
        } else if down_v3 {
            let splits = down.expert_splits.ok_or(KernelError::InvalidW3(
                "neuron-split v3 down requires expert splits table",
            ))?;
            let bank_scales = down.expert_tensor_scales.ok_or(KernelError::InvalidW3(
                "neuron-split v3 down requires bank scales table",
            ))?;
            let name = if is_m16 {
                c"tc_down_ns_v3_m16"
            } else {
                c"tc_down_ns_v3"
            };
            pointers(
                module,
                stream,
                name,
                launch(2048 / 16, down_rows, 128, shared_bytes),
                [
                    down.expert_data_ptrs,
                    splits,
                    bank_scales,
                    values,
                    scales,
                    row_scales,
                    gate.topk_ids,
                    temp,
                ],
            )?;
        } else if down.format_tag == 67 {
            let splits = down.expert_splits.ok_or(KernelError::InvalidW3(
                "neuron-split down requires expert splits table",
            ))?;
            let name = if is_m16 {
                c"tc_down_ns_m16"
            } else {
                c"tc_down_ns"
            };
            pointers(
                module,
                stream,
                name,
                launch(2048 / 16, down_rows, 128, shared_bytes),
                [
                    down.expert_data_ptrs,
                    splits,
                    values,
                    scales,
                    row_scales,
                    gate.topk_ids,
                    temp,
                ],
            )?;
        } else {
            pointers(
                module,
                stream,
                down_name,
                launch(2048 / 16, down_rows, 128, shared_bytes),
                [
                    down.expert_data_ptrs,
                    values,
                    scales,
                    row_scales,
                    gate.topk_ids,
                    temp,
                ],
            )?;
        }
    }
    Ok(())
}
