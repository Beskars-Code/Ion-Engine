//! W3 E2M1 G64 routed projections. Gate and up are consecutive tiled banks in
//! each expert record. Scale bytes reside inside those banks, including when
//! the expert table points into mapped host memory instead of resident VRAM.
use super::{KernelOps, MoeGroupedDownQuantArgs, MoeGroupedGateUpQuantArgs};
use crate::error::{KernelError, Result};
use crate::images;
use ion_hal::{DevicePtr, LaunchConfig, Module, Region, Stream};
use std::ffi::{CStr, c_void};

const ROWS: usize = 8;
const MAX_FAST_ROWS: usize = 16;
const TOPK: usize = 8;
const HIDDEN: usize = 2048;
const INTER: usize = 512;

fn packed_layout(rows: usize) -> (usize, usize, usize) {
    let packed_values = rows * TOPK * INTER; // Two FP4 passes.
    let packed_scales = packed_values / 8; // One byte per 16 values per pass.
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
}

impl KernelOps {
    /// Load only when a W3 checkpoint has passed format and shape validation.
    pub fn enable_w3(&mut self, residual_verify: bool) -> Result<()> {
        self.w3 = Some(W3Kernels {
            bf16: images::load_embedded("w3_bf16")?,
            fp4: if residual_verify {
                images::optional_arch_module("w3_fp4")?
            } else {
                None
            },
        });
        Ok(())
    }

    /// Runs the routed projections and their shared-expert epilogue.
    ///
    /// # Safety
    /// The pointer contracts are those of the grouped MoE launchers. Each
    /// expert table must resolve to a live W3 record. Each router row contains
    /// eight distinct valid IDs. Workspace must be disjoint from those tables
    /// and all activation arguments until the ordered stream completes.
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
            || !matches!(gate.format_tag, 64..=66)
            || !matches!(down.format_tag, 64..=66)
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
                project_residual_block(module, stream, &gate, &down, temp)?;
                self.finish_short_moe_down(stream, &down, temp)?;
            }
            return Ok(());
        }

        // A bounded temporary also covers long prefills. All offsets except
        // the reusable local exp_act/down_rows buffers advance with the token.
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
                pointers(
                    &kernels.bf16,
                    stream,
                    gate_name,
                    launch(INTER as u32 / 4, rows * 8, 128, 0),
                    [gate.expert_data_ptrs, ids, x, gate.exp_act],
                )?;
                pointers(
                    &kernels.bf16,
                    stream,
                    down_name,
                    launch(HIDDEN as u32 / 4, rows * 8, 128, 0),
                    [down.expert_data_ptrs, ids, gate.exp_act, temp],
                )?;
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
}

fn launch(x: u32, y: u32, threads: u32, shared: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [x, y, 1],
        block: [threads, 1, 1],
        shared_mem_bytes: shared,
    }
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
) -> Result<()> {
    let rows = gate.tokens as usize;
    let is_m16 = rows == MAX_FAST_ROWS;
    let (packed_values, packed_scales, _) = packed_layout(rows);
    // Gate/up and down reuse the projection buffer. Packed activations start
    // after the larger `[rows*8, 2048]` down result and never overlap a matrix output.
    let values = temp.offset(rows * TOPK * HIDDEN * 2);
    let scales = values.offset(packed_values);
    let row_scales = scales.offset(packed_scales);
    let gate_name = match (gate.format_tag, is_m16) {
        (66, true) => c"tc_gate_w2_m16",
        (66, false) => c"tc_gate_w2",
        (65, true) => c"tc_gate_r_v2_m16",
        (65, false) => c"tc_gate_r_v2",
        (_, true) => c"tc_gate_r_m16",
        (_, false) => c"tc_gate_r",
    };
    let down_name = match (down.format_tag, is_m16) {
        (66, true) => c"tc_down_w2_m16",
        (66, false) => c"tc_down_w2",
        (65, true) => c"tc_down_r_v2_m16",
        (65, false) => c"tc_down_r_v2",
        (_, true) => c"tc_down_r_m16",
        (_, false) => c"tc_down_r",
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
    unsafe {
        module.function(c"ion_pack_a4r")?.launch(
            stream,
            launch(gate_rows, 1, 256, 0),
            &mut pack_gate,
        )?;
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
        module.function(c"tc_swiglu_pack_a4r")?.launch(
            stream,
            launch(down_rows, 1, 256, 0),
            &mut swiglu_pack,
        )?;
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
    Ok(())
}
