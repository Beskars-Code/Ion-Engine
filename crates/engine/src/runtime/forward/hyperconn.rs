use ion_hal::{DevicePtr, Stream};
use ion_kernels::KernelOps;
use ion_kernels::linear::{LinearWeights, WeightFormat};
use ion_kernels::ops::{
    GatedResidualMixArgs, GroupedRmsNormArgs, HyperConnAddArgs, RmsNormArgs, RmsNormHyperConnInArgs,
};
use ion_model::ModelConfig;

use super::super::scratch::ForwardScratch;
use super::super::weights::{FinalNormWeights, HyperConnWeights};
use super::linear::LinearDispatcher;

use crate::error::Result;

#[allow(clippy::too_many_arguments)]
fn run_gated_up_mix(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    up: &LinearWeights,
    scratch: &ForwardScratch,
    output: DevicePtr,
    config: &ModelConfig,
    rows: usize,
) -> Result<()> {
    let normalized = scratch.hc_normed.device_ptr();
    let input = scratch.hc_hid.device_ptr();
    // SAFETY: official HC tensors are validated at load and each scratch region holds rows.
    unsafe {
        if (rows == 8 || rows == 16)
            && config.hyper_branches == 4
            && config.hidden_size == 2048
            && up.in_features == 256
            && up.out_features == 8192
        {
            if up.format == WeightFormat::Fp8Block128
                && let Some(scales) = up.scales
            {
                return Ok(ops.hc_upmix_fp8_rows(
                    stream,
                    up.data,
                    scales,
                    input,
                    normalized,
                    output,
                    rows as u32,
                )?);
            }
            if up.format == WeightFormat::Bf16 {
                return Ok(ops.hc_upmix8_rows(
                    stream,
                    up.data,
                    input,
                    normalized,
                    output,
                    rows as u32,
                )?);
            }
        }
        let projected = scratch.hc_mix_up.device_ptr();
        linear.forward(stream, up, input, projected, rows)?;
        ops.gated_residual_mix(
            stream,
            GatedResidualMixArgs {
                h_norm: normalized,
                mix_up: projected,
                out: output,
                tokens: rows as u32,
                branches: config.hyper_branches,
                hidden: config.hidden_size,
            },
        )?;
    }
    Ok(())
}

pub(super) fn run_final_norm(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    final_norm: &FinalNormWeights,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    run_final_norm_rows(ops, linear, stream, final_norm, scratch, config, 0..t)
}

pub(super) fn run_final_norm_rows(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    final_norm: &FinalNormWeights,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let t = rows.len();
    let t_u32 = t as u32;
    let h = config.hidden_size;
    let b = config.hyper_branches;
    let residual = scratch
        .residual_stream
        .device_ptr()
        .offset(rows.start * b as usize * h as usize * 2);
    match final_norm {
        FinalNormWeights::Legacy(weight) => {
            // SAFETY: head scratch buffers hold `t <= scratch.max_tokens` rows.
            unsafe {
                ops.branch_mean(stream, residual, scratch.x_mixed.device_ptr(), t_u32, b, h)?;
                ops.rmsnorm(
                    stream,
                    RmsNormArgs {
                        x: scratch.x_mixed.device_ptr(),
                        weight: *weight,
                        out: scratch.final_norm.device_ptr(),
                        rows: t_u32,
                        dim: h,
                        eps: config.rms_norm_eps,
                    },
                )?;
            }
        }
        FinalNormWeights::GatedMixer {
            hc_norm,
            in_down,
            in_up,
        } => {
            // SAFETY: head scratch buffers hold `t <= scratch.max_tokens` rows.
            unsafe {
                ops.grouped_rmsnorm(
                    stream,
                    GroupedRmsNormArgs {
                        x: residual,
                        weight: *hc_norm,
                        out: scratch.hc_normed.device_ptr(),
                        tokens: t_u32,
                        groups: b,
                        group_dim: h,
                        eps: config.rms_norm_eps,
                    },
                )?;
                linear.forward(
                    stream,
                    in_down,
                    scratch.hc_normed.device_ptr(),
                    scratch.hc_hid.device_ptr(),
                    t,
                )?;
                ops.silu_scale_inplace(
                    stream,
                    scratch.hc_hid.device_ptr(),
                    t_u32 * config.hyper_rank,
                    1.0 / b as f32,
                )?;
                run_gated_up_mix(
                    ops,
                    linear,
                    stream,
                    in_up,
                    scratch,
                    scratch.final_norm.device_ptr(),
                    config,
                    t,
                )?;
            }
        }
    }
    Ok(())
}

pub(super) fn run_hyperconn_in(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    hc: &HyperConnWeights,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    let t_u32 = t as u32;
    let b = config.hyper_branches;
    let h = config.hidden_size;
    match hc {
        HyperConnWeights::Legacy {
            norm,
            in_down,
            in_up,
            ..
        } => {
            // SAFETY: scratch buffers and `hc` weights are sized for `t <= scratch.max_tokens`.
            unsafe {
                linear.forward(
                    stream,
                    in_down,
                    scratch.residual_stream.device_ptr(),
                    scratch.hc_hid.device_ptr(),
                    t,
                )?;
                ops.silu_inplace(
                    stream,
                    scratch.hc_hid.device_ptr(),
                    t_u32 * config.hyper_rank,
                )?;
                linear.forward(
                    stream,
                    in_up,
                    scratch.hc_hid.device_ptr(),
                    scratch.hc_logits.device_ptr(),
                    t,
                )?;
                ops.rmsnorm_hyperconn_in(
                    stream,
                    RmsNormHyperConnInArgs {
                        residual_stream: scratch.residual_stream.device_ptr(),
                        logits: scratch.hc_logits.device_ptr(),
                        weight: *norm,
                        out: scratch.x_norm.device_ptr(),
                        tokens: t_u32,
                        branches: b,
                        hidden: h,
                        eps: config.rms_norm_eps,
                    },
                )?;
            }
        }
        HyperConnWeights::GatedResidual {
            hc_norm,
            in_down,
            in_up,
            block_inject,
        } => {
            // SAFETY: scratch buffers and official `Qwen4MoeTextGatedResidual` weights stay live on `stream`.
            unsafe {
                ops.grouped_rmsnorm(
                    stream,
                    GroupedRmsNormArgs {
                        x: scratch.residual_stream.device_ptr(),
                        weight: *hc_norm,
                        out: scratch.hc_normed.device_ptr(),
                        tokens: t_u32,
                        groups: b,
                        group_dim: h,
                        eps: config.rms_norm_eps,
                    },
                )?;
                let fused_silu = linear.forward_pair_with_silu(
                    stream,
                    in_down,
                    scratch.hc_hid.device_ptr(),
                    block_inject,
                    scratch.hc_logits.device_ptr(),
                    scratch.hc_normed.device_ptr(),
                    t,
                    1.0 / b as f32,
                )?;
                if !fused_silu {
                    ops.silu_scale_inplace(
                        stream,
                        scratch.hc_hid.device_ptr(),
                        t_u32 * config.hyper_rank,
                        1.0 / b as f32,
                    )?;
                }
                run_gated_up_mix(
                    ops,
                    linear,
                    stream,
                    in_up,
                    scratch,
                    scratch.x_norm.device_ptr(),
                    config,
                    t,
                )?;
            }
        }
    }
    Ok(())
}

/// Runs `GatedResidual` hyper-connection input when `scratch.hc_normed` was already computed
/// by a fused `ion_hc_inject_norm2048` on the preceding residual write-back.
pub(super) fn run_hyperconn_in_from_normed(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    hc: &HyperConnWeights,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    let t_u32 = t as u32;
    let b = config.hyper_branches;
    match hc {
        HyperConnWeights::GatedResidual {
            in_down,
            in_up,
            block_inject,
            ..
        } => {
            // SAFETY: `scratch.hc_normed` was produced by `hc_inject_norm2048` on `stream`.
            unsafe {
                let fused_silu = linear.forward_pair_with_silu(
                    stream,
                    in_down,
                    scratch.hc_hid.device_ptr(),
                    block_inject,
                    scratch.hc_logits.device_ptr(),
                    scratch.hc_normed.device_ptr(),
                    t,
                    1.0 / b as f32,
                )?;
                if !fused_silu {
                    ops.silu_scale_inplace(
                        stream,
                        scratch.hc_hid.device_ptr(),
                        t_u32 * config.hyper_rank,
                        1.0 / b as f32,
                    )?;
                }
                run_gated_up_mix(
                    ops,
                    linear,
                    stream,
                    in_up,
                    scratch,
                    scratch.x_norm.device_ptr(),
                    config,
                    t,
                )?;
            }
            Ok(())
        }
        HyperConnWeights::Legacy { .. } => {
            run_hyperconn_in(ops, linear, stream, hc, scratch, config, t)
        }
    }
}

/// Runs residual write-back and, when `hc` and `next_hc` are both `GatedResidual` on the
/// `4 x 2048` Qwen4 shape, fuses the inject and next grouped RMSNorm into one kernel
/// (returning `true` when `scratch.hc_normed` is already populated for `next_hc`).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_hyperconn_out_and_norm(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    hc: &HyperConnWeights,
    y: DevicePtr,
    next_hc: Option<&HyperConnWeights>,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<bool> {
    if config.hyper_branches == 4
        && config.hidden_size == 2048
        && matches!(hc, HyperConnWeights::GatedResidual { .. })
        && let Some(HyperConnWeights::GatedResidual {
            hc_norm: next_norm, ..
        }) = next_hc
    {
        // SAFETY: `residual_stream`, `y`, `hc_logits`, `next_norm`, and `hc_normed` stay live on `stream`.
        unsafe {
            ops.hc_inject_norm2048(
                stream,
                scratch.residual_stream.device_ptr(),
                y,
                scratch.hc_logits.device_ptr(),
                *next_norm,
                scratch.hc_normed.device_ptr(),
                t as u32,
                config.rms_norm_eps,
            )?;
        }
        return Ok(true);
    }
    run_hyperconn_out(ops, linear, stream, hc, y, scratch, config, t)?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_hyperconn_out(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    hc: &HyperConnWeights,
    y: DevicePtr,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    let t_u32 = t as u32;
    match hc {
        HyperConnWeights::Legacy {
            out_down, out_up, ..
        } => {
            // SAFETY: scratch buffers, `y`, and `hc` weights are sized for `t <= scratch.max_tokens`.
            unsafe {
                linear.forward(stream, out_down, y, scratch.hc_hid.device_ptr(), t)?;
                ops.silu_inplace(
                    stream,
                    scratch.hc_hid.device_ptr(),
                    t_u32 * config.hyper_rank,
                )?;
                linear.forward(
                    stream,
                    out_up,
                    scratch.hc_hid.device_ptr(),
                    scratch.hc_logits.device_ptr(),
                    t,
                )?;
                ops.hyperconn_add(
                    stream,
                    HyperConnAddArgs {
                        residual_stream: scratch.residual_stream.device_ptr(),
                        y,
                        logits: scratch.hc_logits.device_ptr(),
                        tokens: t_u32,
                        branches: config.hyper_branches,
                        hidden: config.hidden_size,
                    },
                )?;
            }
        }
        HyperConnWeights::GatedResidual { .. } => {
            // `scratch.hc_logits` holds `block_inject(hc_normed)` computed in `run_hyperconn_in`.
            // SAFETY: scratch buffers and `y` remain live on `stream`.
            unsafe {
                ops.gated_residual_inject(
                    stream,
                    HyperConnAddArgs {
                        residual_stream: scratch.residual_stream.device_ptr(),
                        y,
                        logits: scratch.hc_logits.device_ptr(),
                        tokens: t_u32,
                        branches: config.hyper_branches,
                        hidden: config.hidden_size,
                    },
                )?;
            }
        }
    }
    Ok(())
}
