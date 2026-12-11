use ion_hal::{DevicePtr, Region};
use ion_kernels::linear::WeightFormat;
use ion_kernels::ops::{
    HeadNormRopeArgs, KvAppendArgs, KvAppendQuantArgs, LmHeadArgmaxArgs, MtpCombineArgs,
    RmsNormArgs, SampleArgs,
};
use ion_model::{FfnSpec, MixerSpec};

use super::super::ple::bf16_bytes_to_f32;
use super::super::scratch::LM_ARGMAX_BLOCKS;
use super::super::weights::{MixerWeights, MtpWeights};
use super::hyperconn::{run_final_norm, run_hyperconn_in, run_hyperconn_out};
use super::moe::run_moe_ffn;
use super::qsa::run_qsa_mixer;
use super::sampling::{filtered_probs, sample_from_probs};
use super::{MAX_VERIFY_TOKENS, Qwen4Runtime, RoutingPolicy};

use crate::error::{EngineError, Result};
use crate::plan::KvPrecision;
use crate::scheduler::{SamplingParams, SequenceId};

const MTP_RNG_DOMAIN: u64 = 0xD6E8_FEB8_6659_FD93;

impl Qwen4Runtime {
    /// Drafts `depth` candidate tokens autoregressively using the native Qwen4 MTP
    /// head (`ion_mtp_combine` -> `eh_proj` -> `head_norm` -> shared `lm_head`) with
    /// zero main-transformer layer passes (M5).
    pub fn draft_mtp_tokens(
        &mut self,
        id: SequenceId,
        seed_token: u32,
        depth: usize,
        sampling: &SamplingParams,
    ) -> Result<Vec<(u32, Option<Vec<f32>>)>> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(Vec::new());
        };
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        let h = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        // Leave room for the prepended `last_token` so verification has <= MAX_VERIFY_TOKENS rows (F1).
        let depth = depth.min(MAX_VERIFY_TOKENS - 1);
        if depth == 0 || seed_token >= vocab {
            return Ok(Vec::new());
        }

        match mtp {
            MtpWeights::Official(off) => {
                let pre_fc_norm_embedding = &off.pre_fc_norm_embedding;
                let pre_fc_norm_hidden = &off.pre_fc_norm_hidden;
                let fc_embedding = &off.fc_embedding;
                let fc_hidden = &off.fc_hidden;
                let layer = &off.layer;
                let layer_spec = &off.layer_spec;
                let mixer = &off.mixer;
                let b = self.config.hyper_branches;
                let bh_bytes = b as usize * h as usize * 2;
                let fused_bf16 = greedy && self.weights.lm_head.format == WeightFormat::Bf16;
                let blocks = vocab.div_ceil(8).min(LM_ARGMAX_BLOCKS as u32).max(1);
                let mtp_pool = self
                    .mtp_kv_pool
                    .as_ref()
                    .ok_or(EngineError::InvalidSequence(id.0))?;
                let mtp_kv_layer = &mtp_pool.layer;
                let mtp_block_table = Some(mtp_pool.slot_block_table(slot));
                let base_mtp_pos = self.slots[slot].pos().saturating_sub(1);
                let kv_cap = self.max_context.min(self.slots[slot].kv_capacity_tokens());

                let mut drafts = Vec::with_capacity(depth);
                let mut cur_tok = seed_token;
                let mut cur_stream_ptr = self.slots[slot].last_hidden_stream.device_ptr();

                for step_d in 0..depth {
                    let mtp_pos = base_mtp_pos + step_d;
                    if cur_tok >= vocab || mtp_pos >= kv_cap {
                        break;
                    }
                    self.scratch
                        .token_ids
                        .write_from_host_on_stream(&cur_tok.to_le_bytes(), &self.stream)?;
                    // SAFETY: official MTP weights, `mtp_kv_layer`, and scratch buffers stay live on `stream`.
                    unsafe {
                        self.ops.embed_gather(
                            &self.stream,
                            self.weights.embed_tokens,
                            self.scratch.token_ids.device_ptr(),
                            self.scratch.embed.device_ptr(),
                            1,
                            h,
                        )?;
                        self.ops.rmsnorm(
                            &self.stream,
                            RmsNormArgs {
                                x: self.scratch.embed.device_ptr(),
                                weight: *pre_fc_norm_embedding,
                                out: self.scratch.x_mixed.device_ptr(),
                                rows: 1,
                                dim: h,
                                eps: self.config.rms_norm_eps,
                            },
                        )?;
                        self.linear.forward(
                            &self.stream,
                            fc_embedding,
                            self.scratch.x_mixed.device_ptr(),
                            self.scratch.mtp_hidden.device_ptr(),
                            1,
                        )?;
                        // Official Qwen4 MTP normalizes the flattened `[B * H]` stream with a
                        // single RMS denominator before reshaping to `[B, H]` for `fc_hidden` (F20).
                        self.ops.rmsnorm(
                            &self.stream,
                            RmsNormArgs {
                                x: cur_stream_ptr,
                                weight: *pre_fc_norm_hidden,
                                out: self.scratch.mtp_stream_norm.device_ptr(),
                                rows: 1,
                                dim: b * h,
                                eps: self.config.rms_norm_eps,
                            },
                        )?;
                        self.linear.forward(
                            &self.stream,
                            fc_hidden,
                            self.scratch.mtp_stream_norm.device_ptr(),
                            self.scratch.residual_stream.device_ptr(),
                            b as usize,
                        )?;
                        self.ops.broadcast_add(
                            &self.stream,
                            self.scratch.residual_stream.device_ptr(),
                            self.scratch.mtp_hidden.device_ptr(),
                            1,
                            b,
                            h,
                        )?;
                    }

                    // Run `mtp.layers.0` (QSA + MoE decoder layer) at sequence-relative `mtp_pos` (F20).
                    run_hyperconn_in(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &layer.mixer_hc,
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    if let (
                        MixerSpec::SparseAttention {
                            q_heads,
                            kv_heads,
                            head_dim,
                            rope_dim,
                            indexer,
                        },
                        MixerWeights::SparseAttention(qsa_w),
                    ) = (&layer_spec.mixer, &layer.mixer)
                    {
                        run_qsa_mixer(
                            &self.ops,
                            &self.linear,
                            &self.stream,
                            qsa_w,
                            mtp_kv_layer,
                            mtp_block_table,
                            None,
                            None,
                            &self.scratch,
                            1,
                            mtp_pos as u32,
                            None,
                            false,
                            true,
                            *q_heads,
                            *kv_heads,
                            *head_dim,
                            *rope_dim,
                            indexer,
                            self.config.rms_norm_eps,
                            self.config.rope_theta as f32,
                        )?;
                    }
                    run_hyperconn_out(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &layer.mixer_hc,
                        self.scratch.mixer_out.device_ptr(),
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    run_hyperconn_in(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &layer.ffn_hc,
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    let FfnSpec::Moe {
                        routed_experts,
                        active_experts,
                        expert_intermediate,
                        shared_intermediate,
                    } = layer_spec.ffn;
                    run_moe_ffn(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        0,
                        &layer.moe,
                        None,
                        &self.scratch,
                        1,
                        h,
                        routed_experts,
                        active_experts,
                        expert_intermediate,
                        shared_intermediate,
                        false,
                        RoutingPolicy::ExactTopK,
                    )?;
                    run_hyperconn_out(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &layer.ffn_hc,
                        self.scratch.ffn_out.device_ptr(),
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    // Persist updated `[B, H]` stream for the next autoregressive draft step.
                    // SAFETY: `mtp_stream` and `residual_stream` both hold `bh_bytes`.
                    unsafe {
                        self.scratch
                            .mtp_stream
                            .device_ptr()
                            .copy_from_device_async(
                                self.scratch.residual_stream.device_ptr(),
                                bh_bytes,
                                &self.stream,
                            )?;
                    }
                    run_final_norm(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        mixer,
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    if greedy {
                        let out_tok_ptr = self.scratch.sampled_token.device_ptr();
                        // SAFETY: `final_norm` and `sampled_token` remain live on `stream`.
                        unsafe {
                            if fused_bf16 {
                                self.ops.lm_head_argmax(
                                    &self.stream,
                                    LmHeadArgmaxArgs {
                                        weight: self.weights.lm_head.data,
                                        x: self.scratch.final_norm.device_ptr(),
                                        partial_val: self.scratch.lm_argmax_val.device_ptr(),
                                        partial_idx: self.scratch.lm_argmax_idx.device_ptr(),
                                        out_token: out_tok_ptr,
                                        vocab_size: vocab,
                                        hidden: h,
                                        num_blocks: blocks,
                                    },
                                )?;
                            } else {
                                self.linear.forward(
                                    &self.stream,
                                    &self.weights.lm_head,
                                    self.scratch.final_norm.device_ptr(),
                                    self.scratch.logits.device_ptr(),
                                    1,
                                )?;
                                self.ops.sample_logits(
                                    &self.stream,
                                    SampleArgs {
                                        logits: self.scratch.logits.device_ptr(),
                                        scratch_probs: self.scratch.sample_probs.device_ptr(),
                                        out_token: out_tok_ptr,
                                        vocab_size: vocab,
                                        temperature: 0.0,
                                        top_k: 1,
                                        top_p: 1.0,
                                        seed: 0,
                                    },
                                )?;
                            }
                        }
                        let mut raw = [0u8; 4];
                        self.scratch
                            .sampled_token
                            .read_to_host_on_stream(&mut raw, &self.stream)?;
                        let next_tok = u32::from_le_bytes(raw);
                        drafts.push((next_tok, None));
                        cur_tok = next_tok;
                    } else {
                        // SAFETY: `final_norm` and `logits` remain live on `stream`.
                        unsafe {
                            self.linear.forward(
                                &self.stream,
                                &self.weights.lm_head,
                                self.scratch.final_norm.device_ptr(),
                                self.scratch.logits.device_ptr(),
                                1,
                            )?;
                        }
                        let mut host_bf16 = vec![0u8; vocab as usize * 2];
                        self.scratch
                            .logits
                            .read_to_host_on_stream(&mut host_bf16, &self.stream)?;
                        let logits = bf16_bytes_to_f32(&host_bf16);
                        let mut counter = self.slot_draw_counters[slot];
                        counter = counter.wrapping_add(1);
                        self.slot_draw_counters[slot] = counter;
                        let probs = filtered_probs(&logits, sampling);
                        let mtp_seed =
                            Some(sampling.seed.unwrap_or(0x9E37_79B9_7F4A_7C15) ^ MTP_RNG_DOMAIN);
                        let next_tok = sample_from_probs(&probs, mtp_seed, counter);
                        drafts.push((next_tok, Some(probs)));
                        cur_tok = next_tok;
                    }
                    cur_stream_ptr = self.scratch.mtp_stream.device_ptr();
                }
                Ok(drafts)
            }
            MtpWeights::Legacy {
                embed_norm,
                hidden_norm,
                eh_proj,
                head_norm,
            } => {
                if greedy {
                    // Zero intermediate host syncs: chain `sampled_token[d-1]` -> `embed_gather`
                    // on GPU across all `depth` draft steps, reading all `depth` u32s in ONE sync.
                    self.scratch
                        .token_ids
                        .write_from_host_on_stream(&seed_token.to_le_bytes(), &self.stream)?;
                    let fused_bf16 = self.weights.lm_head.format == WeightFormat::Bf16;
                    let blocks = vocab.div_ceil(8).min(LM_ARGMAX_BLOCKS as u32).max(1);
                    let mut cur_tok_ptr = self.scratch.token_ids.device_ptr();
                    let mut cur_hidden_ptr = self.slots[slot].last_hidden.device_ptr();
                    for d in 0..depth {
                        let out_tok_ptr = self.scratch.sampled_token.device_ptr().offset(d * 4);
                        // SAFETY: MTP weights, `sampled_token[0..depth]`, and scratch buffers stay live on `stream`.
                        unsafe {
                            self.ops.embed_gather(
                                &self.stream,
                                self.weights.embed_tokens,
                                cur_tok_ptr,
                                self.scratch.embed.device_ptr(),
                                1,
                                h,
                            )?;
                            self.ops.mtp_combine(
                                &self.stream,
                                MtpCombineArgs {
                                    embed: self.scratch.embed.device_ptr(),
                                    hidden_state: cur_hidden_ptr,
                                    embed_norm_w: *embed_norm,
                                    hidden_norm_w: *hidden_norm,
                                    out: self.scratch.mtp_combined.device_ptr(),
                                    hidden: h,
                                    eps: self.config.rms_norm_eps,
                                },
                            )?;
                            self.linear.forward(
                                &self.stream,
                                eh_proj,
                                self.scratch.mtp_combined.device_ptr(),
                                self.scratch.mtp_hidden.device_ptr(),
                                1,
                            )?;
                            self.ops.rmsnorm(
                                &self.stream,
                                RmsNormArgs {
                                    x: self.scratch.mtp_hidden.device_ptr(),
                                    weight: *head_norm,
                                    out: self.scratch.mtp_normed.device_ptr(),
                                    rows: 1,
                                    dim: h,
                                    eps: self.config.rms_norm_eps,
                                },
                            )?;
                            if fused_bf16 {
                                self.ops.lm_head_argmax(
                                    &self.stream,
                                    LmHeadArgmaxArgs {
                                        weight: self.weights.lm_head.data,
                                        x: self.scratch.mtp_normed.device_ptr(),
                                        partial_val: self.scratch.lm_argmax_val.device_ptr(),
                                        partial_idx: self.scratch.lm_argmax_idx.device_ptr(),
                                        out_token: out_tok_ptr,
                                        vocab_size: vocab,
                                        hidden: h,
                                        num_blocks: blocks,
                                    },
                                )?;
                            } else {
                                self.linear.forward(
                                    &self.stream,
                                    &self.weights.lm_head,
                                    self.scratch.mtp_normed.device_ptr(),
                                    self.scratch.logits.device_ptr(),
                                    1,
                                )?;
                                self.ops.sample_logits(
                                    &self.stream,
                                    SampleArgs {
                                        logits: self.scratch.logits.device_ptr(),
                                        scratch_probs: self.scratch.sample_probs.device_ptr(),
                                        out_token: out_tok_ptr,
                                        vocab_size: vocab,
                                        temperature: 0.0,
                                        top_k: 1,
                                        top_p: 1.0,
                                        seed: 0,
                                    },
                                )?;
                            }
                        }
                        cur_tok_ptr = out_tok_ptr;
                        cur_hidden_ptr = self.scratch.mtp_normed.device_ptr();
                    }
                    let mut raw = vec![0u8; depth * 4];
                    self.scratch
                        .sampled_token
                        .read_to_host_on_stream(&mut raw, &self.stream)?;
                    return Ok(raw
                        .chunks_exact(4)
                        .map(|c| (u32::from_le_bytes(c.try_into().unwrap()), None))
                        .collect());
                }

                let mut drafts = Vec::with_capacity(depth);
                let mut cur_tok = seed_token;
                let mut cur_hidden_ptr = self.slots[slot].last_hidden.device_ptr();

                for _ in 0..depth {
                    if cur_tok >= vocab {
                        break;
                    }
                    self.scratch
                        .token_ids
                        .write_from_host_on_stream(&cur_tok.to_le_bytes(), &self.stream)?;
                    // SAFETY: MTP weights and scratch buffers are sized for `h` and `vocab_size`.
                    unsafe {
                        self.ops.embed_gather(
                            &self.stream,
                            self.weights.embed_tokens,
                            self.scratch.token_ids.device_ptr(),
                            self.scratch.embed.device_ptr(),
                            1,
                            h,
                        )?;
                        self.ops.mtp_combine(
                            &self.stream,
                            MtpCombineArgs {
                                embed: self.scratch.embed.device_ptr(),
                                hidden_state: cur_hidden_ptr,
                                embed_norm_w: *embed_norm,
                                hidden_norm_w: *hidden_norm,
                                out: self.scratch.mtp_combined.device_ptr(),
                                hidden: h,
                                eps: self.config.rms_norm_eps,
                            },
                        )?;
                        self.linear.forward(
                            &self.stream,
                            eh_proj,
                            self.scratch.mtp_combined.device_ptr(),
                            self.scratch.mtp_hidden.device_ptr(),
                            1,
                        )?;
                        self.ops.rmsnorm(
                            &self.stream,
                            RmsNormArgs {
                                x: self.scratch.mtp_hidden.device_ptr(),
                                weight: *head_norm,
                                out: self.scratch.mtp_normed.device_ptr(),
                                rows: 1,
                                dim: h,
                                eps: self.config.rms_norm_eps,
                            },
                        )?;
                        self.linear.forward(
                            &self.stream,
                            &self.weights.lm_head,
                            self.scratch.mtp_normed.device_ptr(),
                            self.scratch.logits.device_ptr(),
                            1,
                        )?;
                    }
                    let mut host_bf16 = vec![0u8; vocab as usize * 2];
                    self.scratch
                        .logits
                        .read_to_host_on_stream(&mut host_bf16, &self.stream)?;
                    let logits = bf16_bytes_to_f32(&host_bf16);
                    let mut counter = self.slot_draw_counters[slot];
                    counter = counter.wrapping_add(1);
                    self.slot_draw_counters[slot] = counter;
                    let probs = filtered_probs(&logits, sampling);
                    let mtp_seed =
                        Some(sampling.seed.unwrap_or(0x9E37_79B9_7F4A_7C15) ^ MTP_RNG_DOMAIN);
                    let next_tok = sample_from_probs(&probs, mtp_seed, counter);
                    drafts.push((next_tok, Some(probs)));
                    cur_tok = next_tok;
                    cur_hidden_ptr = self.scratch.mtp_normed.device_ptr();
                }
                Ok(drafts)
            }
        }
    }

    /// Populates `mtp_kv_pool` at sequence-relative positions `mtp_start_pos..`
    /// from `(hidden_streams[i], tokens[i])` pairs so official `mtp.layers.0`
    /// attends over the sequence's prior MTP context (F20).
    ///
    /// Leaves `scratch.final_norm`, `scratch.logits`, and `scratch.sampled_token` untouched.
    pub(super) fn sync_official_mtp_kv(
        &mut self,
        slot: usize,
        mtp_start_pos: usize,
        tokens: &[u32],
        hidden_streams: DevicePtr,
    ) -> Result<()> {
        if tokens.is_empty() || self.mtp_kv_pool.is_none() {
            return Ok(());
        }
        self.upload_prefill_inputs(tokens)?;
        self.sync_official_mtp_kv_from_device(
            slot,
            mtp_start_pos,
            self.scratch.token_ids.device_ptr(),
            tokens.len(),
            hidden_streams,
        )
    }

    pub(super) fn sync_official_mtp_kv_from_device(
        &self,
        slot: usize,
        mtp_start_pos: usize,
        token_ids: DevicePtr,
        tokens: usize,
        hidden_streams: DevicePtr,
    ) -> Result<()> {
        let Some(MtpWeights::Official(off)) = &self.weights.mtp else {
            return Ok(());
        };
        let Some(mtp_pool) = &self.mtp_kv_pool else {
            return Ok(());
        };
        let kv_cap = self.max_context.min(self.slots[slot].kv_capacity_tokens());
        if mtp_start_pos >= kv_cap {
            return Ok(());
        }
        let count = tokens.min(kv_cap - mtp_start_pos);
        if count == 0 {
            return Ok(());
        }

        let h = self.config.hidden_size;
        let b = self.config.hyper_branches;
        let c_u32 = count as u32;
        // SAFETY: `count <= scratch.max_tokens`, `hidden_streams` holds `count * b * h` BF16 values,
        // and all MTP weights / `mtp_pool` buffers stay live on `self.stream`.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                token_ids,
                self.scratch.embed.device_ptr(),
                c_u32,
                h,
            )?;
            self.ops.rmsnorm(
                &self.stream,
                RmsNormArgs {
                    x: self.scratch.embed.device_ptr(),
                    weight: off.pre_fc_norm_embedding,
                    out: self.scratch.x_mixed.device_ptr(),
                    rows: c_u32,
                    dim: h,
                    eps: self.config.rms_norm_eps,
                },
            )?;
            self.linear.forward(
                &self.stream,
                &off.fc_embedding,
                self.scratch.x_mixed.device_ptr(),
                self.scratch.mixer_out.device_ptr(),
                count,
            )?;
            self.ops.rmsnorm(
                &self.stream,
                RmsNormArgs {
                    x: hidden_streams,
                    weight: off.pre_fc_norm_hidden,
                    out: self.scratch.ple_conv_in.device_ptr(),
                    rows: c_u32,
                    dim: b * h,
                    eps: self.config.rms_norm_eps,
                },
            )?;
            self.linear.forward(
                &self.stream,
                &off.fc_hidden,
                self.scratch.ple_conv_in.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                count * b as usize,
            )?;
            self.ops.broadcast_add(
                &self.stream,
                self.scratch.residual_stream.device_ptr(),
                self.scratch.mixer_out.device_ptr(),
                c_u32,
                b,
                h,
            )?;
        }

        run_hyperconn_in(
            &self.ops,
            &self.linear,
            &self.stream,
            &off.layer.mixer_hc,
            &self.scratch,
            &self.config,
            count,
        )?;

        if let (
            MixerSpec::SparseAttention {
                kv_heads,
                head_dim,
                rope_dim,
                indexer,
                ..
            },
            MixerWeights::SparseAttention(qsa_w),
        ) = (&off.layer_spec.mixer, &off.layer.mixer)
        {
            let kv_layer = &mtp_pool.layer;
            let block_table = Some(mtp_pool.slot_block_table(slot));
            let kv_mode = match kv_layer.kv_precision {
                KvPrecision::Bf16 => 0u32,
                KvPrecision::Fp8 => 1u32,
                KvPrecision::Nvfp4 => 2u32,
            };
            let k_scale_ptr = kv_layer.k_scales.as_ref().map(Region::device_ptr);
            let v_scale_ptr = kv_layer.v_scales.as_ref().map(Region::device_ptr);
            // SAFETY: `mtp_pool.layer` and scratch projections are sized for `count` tokens.
            unsafe {
                self.linear.forward(
                    &self.stream,
                    &qsa_w.k_proj,
                    self.scratch.x_norm.device_ptr(),
                    self.scratch.k.device_ptr(),
                    count,
                )?;
                self.linear.forward(
                    &self.stream,
                    &qsa_w.v_proj,
                    self.scratch.x_norm.device_ptr(),
                    self.scratch.v.device_ptr(),
                    count,
                )?;
                self.ops.head_rmsnorm_rope(
                    &self.stream,
                    HeadNormRopeArgs {
                        x: self.scratch.k.device_ptr(),
                        weight: qsa_w.k_norm,
                        pos_ptr: None,
                        tokens: c_u32,
                        start_pos: mtp_start_pos as u32,
                        heads: *kv_heads,
                        head_dim: *head_dim,
                        rope_dim: *rope_dim,
                        eps: self.config.rms_norm_eps,
                        rope_theta: self.config.rope_theta as f32,
                    },
                )?;
                self.linear.forward(
                    &self.stream,
                    &qsa_w.index_k_proj,
                    self.scratch.x_norm.device_ptr(),
                    self.scratch.idx_k.device_ptr(),
                    count,
                )?;
                if kv_mode == 0 {
                    self.ops.kv_cache_append(
                        &self.stream,
                        KvAppendArgs {
                            k_in: self.scratch.k.device_ptr(),
                            v_in: self.scratch.v.device_ptr(),
                            idx_k_in: self.scratch.idx_k.device_ptr(),
                            k_cache: kv_layer.k_cache.device_ptr(),
                            v_cache: kv_layer.v_cache.device_ptr(),
                            idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                            cold_k_cache: None,
                            cold_v_cache: None,
                            hot_vram_tokens: u32::MAX,
                            pos_ptr: None,
                            block_table,
                            tokens: c_u32,
                            start_pos: mtp_start_pos as u32,
                            kv_dim: *kv_heads * *head_dim,
                            idx_dim: indexer.head_dim,
                        },
                    )?;
                } else {
                    self.ops.kv_cache_append_quant(
                        &self.stream,
                        KvAppendQuantArgs {
                            k_in: self.scratch.k.device_ptr(),
                            v_in: self.scratch.v.device_ptr(),
                            idx_k_in: self.scratch.idx_k.device_ptr(),
                            k_cache: kv_layer.k_cache.device_ptr(),
                            v_cache: kv_layer.v_cache.device_ptr(),
                            k_scales: k_scale_ptr.expect("quantized KV scales"),
                            v_scales: v_scale_ptr.expect("quantized KV scales"),
                            idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                            cold_k_cache: None,
                            cold_v_cache: None,
                            cold_k_scales: None,
                            cold_v_scales: None,
                            hot_vram_tokens: u32::MAX,
                            pos_ptr: None,
                            block_table,
                            tokens: c_u32,
                            start_pos: mtp_start_pos as u32,
                            kv_heads: *kv_heads,
                            head_dim: *head_dim,
                            idx_dim: indexer.head_dim,
                            kv_mode,
                        },
                    )?;
                }
            }
        }
        Ok(())
    }
}
