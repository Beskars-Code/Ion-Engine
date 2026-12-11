use ion_hal::{DevicePtr, Region};
use ion_model::{FfnSpec, MixerSpec};

use super::super::expert_cache::TieredExpertCache;
use super::super::weights::{LayerPleWeights, MixerWeights};
use super::capture::{CalibrationCapture, capture_bf16, capture_dense_input};
use super::gdn::run_gdn_mixer;
use super::hyperconn::{
    run_hyperconn_in, run_hyperconn_in_from_normed, run_hyperconn_out, run_hyperconn_out_and_norm,
};
use super::moe::run_moe_ffn;
use super::ple::run_official_ple_single;
use super::qsa::run_qsa_mixer;
use super::{CapturedTensor, Qwen4Runtime};

use crate::error::Result;

impl Qwen4Runtime {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_layer_ops(
        &self,
        slot: usize,
        layer_idx: usize,
        t: usize,
        start_pos: usize,
        pos_ptr: Option<DevicePtr>,
        for_graph: bool,
        all_hot: bool,
        expert_cache: Option<&TieredExpertCache>,
        mut capture: Option<&mut Vec<CapturedTensor>>,
        mut calibration: Option<&mut CalibrationCapture<'_>>,
    ) -> Result<()> {
        let t_u32 = t as u32;
        let h = self.config.hidden_size;
        let b = self.config.hyper_branches;

        if let Some(LayerPleWeights::Official {
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            conv_kernel,
            dilation,
        }) = &self.weights.layers[layer_idx].ple
        {
            let tail = self.slots[slot]
                .ple_conv_tail
                .as_ref()
                .expect("PLE conv tail allocated when PLE enabled");
            run_official_ple_single(
                &self.ops,
                &self.linear,
                &self.stream,
                tail,
                key_proj,
                value_proj,
                *norm_key,
                *norm_query,
                *norm_conv,
                *conv_w,
                *conv_kernel,
                *dilation,
                &self.scratch,
                &self.config,
                t,
            )?;
        }

        run_hyperconn_in(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].mixer_hc,
            &self.scratch,
            &self.config,
            t,
        )?;
        self.capture_dflash(layer_idx, t)?;
        if let Some(CalibrationCapture::Dense(sink)) = calibration.as_deref_mut() {
            capture_dense_input(
                &self.stream,
                &self.scratch.x_norm,
                &format!("layer-{layer_idx}-mixer-in"),
                t,
                h as usize,
                sink,
            )?;
        }

        let (mixer_out_input, mixer_out_width) = match (
            &self.config.layers[layer_idx].mixer,
            &self.weights.layers[layer_idx].mixer,
        ) {
            (
                MixerSpec::GatedDeltaNet {
                    qk_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    sigmoid_gate,
                },
                MixerWeights::GatedDeltaNet(w),
            ) => {
                let rec = self.slots[slot].layers[layer_idx]
                    .as_ref()
                    .expect("GDN layer always has recurrent state");
                run_gdn_mixer(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    w,
                    &rec.conv_tail,
                    &rec.rec_state,
                    &self.scratch,
                    t,
                    *qk_heads,
                    *v_heads,
                    *head_dim,
                    *conv_kernel,
                    self.config.rms_norm_eps,
                    *sigmoid_gate,
                )?;
                (&self.scratch.gdn_out, w.out_proj.in_features)
            }
            (
                MixerSpec::SparseAttention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    rope_dim,
                    indexer,
                },
                MixerWeights::SparseAttention(w),
            ) => {
                let kv_layer = self.kv_pool.layer(layer_idx);
                let block_table = Some(self.slots[slot].kv_block_table.device_ptr());
                let qsa_idx_tail = self.slots[slot].qsa_idx_tails[layer_idx]
                    .as_ref()
                    .map(Region::device_ptr);
                run_qsa_mixer(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    w,
                    kv_layer,
                    block_table,
                    qsa_idx_tail,
                    None,
                    &self.scratch,
                    t,
                    start_pos as u32,
                    pos_ptr,
                    for_graph,
                    all_hot,
                    *q_heads,
                    *kv_heads,
                    *head_dim,
                    *rope_dim,
                    indexer,
                    self.config.rms_norm_eps,
                    self.config.rope_theta as f32,
                )?;
                (&self.scratch.attn_out, w.o_proj.in_features)
            }
            _ => unreachable!("mixer weights always match layer spec"),
        };
        if let Some(CalibrationCapture::Dense(sink)) = calibration.as_deref_mut() {
            capture_dense_input(
                &self.stream,
                mixer_out_input,
                &format!("layer-{layer_idx}-mixer-out"),
                t,
                mixer_out_width,
                sink,
            )?;
        }

        if let Some(LayerPleWeights::LegacyProj(ple_proj)) = &self.weights.layers[layer_idx].ple {
            unsafe {
                self.linear.forward(
                    &self.stream,
                    ple_proj,
                    self.scratch.ple_gathered.device_ptr(),
                    self.scratch.ple_delta.device_ptr(),
                    t,
                )?;
                self.ops.add_inplace(
                    &self.stream,
                    self.scratch.mixer_out.device_ptr(),
                    self.scratch.ple_delta.device_ptr(),
                    (t * h as usize) as u32,
                )?;
            }
        }

        if let Some(sink) = capture.as_deref_mut() {
            capture_bf16(
                &self.stream,
                &self.scratch.mixer_out,
                &format!("layers.{layer_idx}.mixer_out"),
                &[t as u64, u64::from(h)],
                sink,
            )?;
        }

        let ffn_normed = run_hyperconn_out_and_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].mixer_hc,
            self.scratch.mixer_out.device_ptr(),
            Some(&self.weights.layers[layer_idx].ffn_hc),
            &self.scratch,
            &self.config,
            t,
        )?;

        if ffn_normed {
            run_hyperconn_in_from_normed(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.layers[layer_idx].ffn_hc,
                &self.scratch,
                &self.config,
                t,
            )?;
        } else {
            run_hyperconn_in(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.layers[layer_idx].ffn_hc,
                &self.scratch,
                &self.config,
                t,
            )?;
        }

        let FfnSpec::Moe {
            routed_experts,
            active_experts,
            expert_intermediate,
            shared_intermediate,
        } = self.config.layers[layer_idx].ffn;
        run_moe_ffn(
            &self.ops,
            &self.linear,
            &self.stream,
            layer_idx,
            &self.weights.layers[layer_idx].moe,
            expert_cache,
            &self.scratch,
            t,
            h,
            routed_experts,
            active_experts,
            expert_intermediate,
            shared_intermediate,
            false,
            self.routing_policy,
        )?;
        match calibration {
            Some(CalibrationCapture::Moe(sink)) => {
                let mut x_raw = vec![0u8; t * h as usize * 2];
                let mut ids_raw = vec![0u8; t * active_experts as usize * 4];
                let mut w_raw = vec![0u8; t * active_experts as usize * 4];
                self.scratch
                    .x_norm
                    .read_to_host_on_stream(&mut x_raw, &self.stream)?;
                self.scratch
                    .topk_ids
                    .read_to_host_on_stream(&mut ids_raw, &self.stream)?;
                self.scratch
                    .topk_weights
                    .read_to_host_on_stream(&mut w_raw, &self.stream)?;
                sink(layer_idx, &x_raw, &ids_raw, &w_raw)?;
            }
            Some(CalibrationCapture::Dense(sink))
                if self.weights.layers[layer_idx].moe.shared.is_some() =>
            {
                capture_dense_input(
                    &self.stream,
                    &self.scratch.x_norm,
                    &format!("layer-{layer_idx}-shared-in"),
                    t,
                    h as usize,
                    sink,
                )?;
                capture_dense_input(
                    &self.stream,
                    &self.scratch.shared_act,
                    &format!("layer-{layer_idx}-shared-down"),
                    t,
                    shared_intermediate as usize,
                    sink,
                )?;
            }
            _ => {}
        }

        run_hyperconn_out(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].ffn_hc,
            self.scratch.ffn_out.device_ptr(),
            &self.scratch,
            &self.config,
            t,
        )?;

        if let Some(sink) = capture {
            unsafe {
                self.ops.branch_mean(
                    &self.stream,
                    self.scratch.residual_stream.device_ptr(),
                    self.scratch.x_mixed.device_ptr(),
                    t_u32,
                    b,
                    h,
                )?;
            }
            capture_bf16(
                &self.stream,
                &self.scratch.x_mixed,
                &format!("layers.{layer_idx}.output"),
                &[t as u64, u64::from(h)],
                sink,
            )?;
        }
        Ok(())
    }
}
