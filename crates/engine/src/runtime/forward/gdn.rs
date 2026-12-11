use ion_hal::{Region, Stream};
use ion_kernels::KernelOps;
use ion_kernels::ops::{GdnConvArgs, GdnDecodeArgs, GdnRecurrenceArgs};

use super::super::scratch::ForwardScratch;
use super::linear::LinearDispatcher;

use crate::error::Result;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gdn_mixer(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    w: &super::super::weights::GdnWeights,
    conv_tail: &Region,
    rec_state: &Region,
    scratch: &ForwardScratch,
    t: usize,
    qk_heads: u32,
    v_heads: u32,
    head_dim: u32,
    conv_kernel: u32,
    eps: f32,
    use_sigmoid_gate: bool,
) -> Result<()> {
    let t_u32 = t as u32;
    let qkv_dim = (2 * qk_heads + v_heads) * head_dim;
    // SAFETY: GDN weights, recurrent state regions, and scratch buffers match layer dimensions.
    unsafe {
        linear.forward(
            stream,
            &w.in_proj_qkv,
            scratch.x_norm.device_ptr(),
            scratch.qkv.device_ptr(),
            t,
        )?;
        linear.forward(
            stream,
            &w.in_proj_z,
            scratch.x_norm.device_ptr(),
            scratch.z_raw.device_ptr(),
            t,
        )?;
        linear.forward(
            stream,
            &w.in_proj_ab,
            scratch.x_norm.device_ptr(),
            scratch.ab_raw.device_ptr(),
            t,
        )?;
        ops.gdn_conv1d_silu(
            stream,
            GdnConvArgs {
                qkv_in: scratch.qkv.device_ptr(),
                conv_w: w.conv_w,
                conv_tail: conv_tail.device_ptr(),
                qkv_out: scratch.qkv_conv.device_ptr(),
                tokens: t_u32,
                qkv_dim,
                conv_k: conv_kernel,
            },
        )?;
        if t == 1 {
            ops.gdn_decode_step(
                stream,
                GdnDecodeArgs {
                    qkv_conv: scratch.qkv_conv.device_ptr(),
                    z_raw: scratch.z_raw.device_ptr(),
                    ab_raw: scratch.ab_raw.device_ptr(),
                    a_log: w.a_log,
                    dt_bias: w.dt_bias,
                    norm_w: w.norm,
                    rec_state: rec_state.device_ptr(),
                    out: scratch.gdn_out.device_ptr(),
                    qk_heads,
                    v_heads,
                    head_dim,
                    eps,
                    use_sigmoid_gate,
                },
            )?;
        } else {
            ops.gdn_recurrence(
                stream,
                GdnRecurrenceArgs {
                    qkv_conv: scratch.qkv_conv.device_ptr(),
                    z_raw: scratch.z_raw.device_ptr(),
                    ab_raw: scratch.ab_raw.device_ptr(),
                    a_log: w.a_log,
                    dt_bias: w.dt_bias,
                    norm_w: w.norm,
                    rec_state: rec_state.device_ptr(),
                    out: scratch.gdn_out.device_ptr(),
                    tokens: t_u32,
                    qk_heads,
                    v_heads,
                    head_dim,
                    eps,
                    use_sigmoid_gate,
                },
            )?;
        }
        linear.forward(
            stream,
            &w.out_proj,
            scratch.gdn_out.device_ptr(),
            scratch.mixer_out.device_ptr(),
            t,
        )?;
    }
    Ok(())
}
