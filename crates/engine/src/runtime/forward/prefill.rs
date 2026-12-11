use super::capture::{MoeCaptureCallback, capture_bf16};
use super::hyperconn::run_final_norm_rows;
use super::{CapturedTensor, Qwen4Runtime};

use crate::error::{EngineError, Result};
use crate::scheduler::{SamplingParams, SequenceId};

use super::super::dflash::{Dflash, WINDOW};

enum PrefillOutput {
    State,
    LastLogits,
    AllHidden,
    AllLogits,
}

impl Qwen4Runtime {
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        self.forward_tokens_slot(0, tokens, PrefillOutput::LastLogits)
    }

    pub fn forward_tokens_seq(&mut self, id: SequenceId, tokens: &[u32]) -> Result<()> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        self.forward_tokens_slot(slot, tokens, PrefillOutput::LastLogits)
    }

    pub(crate) fn forward_prefill_state_seq(
        &mut self,
        id: SequenceId,
        tokens: &[u32],
    ) -> Result<()> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        self.forward_tokens_slot(slot, tokens, PrefillOutput::State)
    }

    fn forward_tokens_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        last_output: PrefillOutput,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.validate_input_tokens_slot(slot, tokens)?;
        let chunk_size = self.scratch.max_tokens;
        let discard = tokens.len().saturating_sub(WINDOW);
        let draft_skip = |rows, offset| Dflash::prefill_skip(rows, discard.saturating_sub(offset));
        let mut chunks = tokens.chunks(chunk_size);
        let last = chunks.next_back().expect("nonempty tokens");
        for (index, chunk) in chunks.enumerate() {
            self.forward_prefill_chunk(
                slot,
                chunk,
                PrefillOutput::State,
                draft_skip(chunk.len(), index * chunk_size),
                None,
                None,
            )?;
        }
        self.forward_prefill_chunk(
            slot,
            last,
            last_output,
            draft_skip(last.len(), tokens.len() - last.len()),
            None,
            None,
        )
    }

    pub fn prefill_and_sample(&mut self, prompt: &[u32], params: &SamplingParams) -> Result<u32> {
        self.forward_tokens_slot(0, prompt, PrefillOutput::LastLogits)?;
        self.sample_next(params)
    }

    pub fn prefill_and_sample_seq(
        &mut self,
        id: SequenceId,
        prompt: &[u32],
        params: &SamplingParams,
    ) -> Result<u32> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        self.forward_tokens_slot(slot, prompt, PrefillOutput::LastLogits)?;
        if self.last_logits_rows == 0 {
            return Err(EngineError::NoLogitsAvailable);
        }
        let row_idx = self.last_logits_rows - 1;
        let mut counter = self.slot_draw_counters[slot];
        let tok = self.sample_logits_row(row_idx, params, &mut counter)?;
        self.slot_draw_counters[slot] = counter;
        self.flush_tiered_expert_log(true)?;
        Ok(tok)
    }

    pub(super) fn validate_input_tokens_slot(&self, slot: usize, tokens: &[u32]) -> Result<()> {
        let end_len = self.slots[slot].pos() + tokens.len();
        let cap = self.max_context.min(self.slots[slot].kv_capacity_tokens());
        if end_len > cap {
            return Err(EngineError::SequenceOverflow {
                len: end_len,
                max: cap,
            });
        }
        for &tok in tokens {
            if tok >= self.config.vocab_size {
                return Err(EngineError::InvalidTokenId {
                    token: tok,
                    vocab_size: self.config.vocab_size,
                });
            }
        }
        Ok(())
    }

    pub(super) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        capture: Option<&mut Vec<CapturedTensor>>,
        moe_capture: Option<MoeCaptureCallback<'_>>,
    ) -> Result<()> {
        let output = if capture.is_some() {
            PrefillOutput::AllLogits
        } else {
            PrefillOutput::AllHidden
        };
        self.forward_prefill_chunk(slot, tokens, output, 0, capture, moe_capture)
    }

    pub(super) fn upload_prefill_inputs(&mut self, tokens: &[u32]) -> Result<()> {
        self.prefill_inputs[self.prefill_input_index].copy_to(
            tokens,
            &self.scratch.token_ids,
            &self.stream,
        )?;
        self.prefill_input_index ^= 1;
        Ok(())
    }

    fn forward_prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        output: PrefillOutput,
        draft_skip: usize,
        mut capture: Option<&mut Vec<CapturedTensor>>,
        mut moe_capture: Option<MoeCaptureCallback<'_>>,
    ) -> Result<()> {
        let _fp4_prefill = self
            .linear
            .shared_gemm
            .scope_fp4_prefill(matches!(output, PrefillOutput::State));
        let t = tokens.len();
        let t_u32 = t as u32;
        let h = self.config.hidden_size;
        let b = self.config.hyper_branches;
        let start_pos = self.slots[slot].pos();
        self.prepare_tiered_step_prefill(t >= 4)?;

        self.last_logits_rows = 0;
        self.upload_prefill_inputs(tokens)?;
        self.slots[slot].token_history.extend_from_slice(tokens);

        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                t_u32,
                h,
            )?;
        }
        if let Some(sink) = capture.as_deref_mut() {
            capture_bf16(
                &self.stream,
                &self.scratch.embed,
                "embed",
                &[t as u64, u64::from(h)],
                sink,
            )?;
        }

        unsafe {
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                t_u32,
                b,
                h,
            )?;
        }

        self.enqueue_ple_prefetch_slot(slot, t, start_pos, false)?;

        if let Some(draft) = &mut self.dflash {
            draft.prefill_skip = draft_skip;
        }
        let layers_result = (|| -> Result<()> {
            for layer_idx in 0..self.config.layers.len() {
                let is_ple_layer = self.weights.layers[layer_idx].ple.is_some();
                if is_ple_layer && let Some(ring) = &self.ple_ring {
                    self.stream.wait_event(&ring.ple_ready)?;
                }
                self.record_layer_ops(
                    slot,
                    layer_idx,
                    t,
                    start_pos,
                    None,
                    false,
                    self.slots[slot].all_kv_hot(start_pos + t),
                    self.expert_cache.as_ref(),
                    capture.as_deref_mut(),
                    match moe_capture.as_mut() {
                        Some(f) => Some(&mut **f),
                        None => None,
                    },
                )?;
                if is_ple_layer && let Some(ring) = &mut self.ple_ring {
                    ring.ple_consumed.record(&self.stream)?;
                    ring.has_consumed = true;
                }
            }
            Ok(())
        })();
        if let Some(draft) = &mut self.dflash {
            draft.prefill_skip = 0;
        }
        layers_result?;
        self.mark_tiered_step_logged(t)?;
        if draft_skip < t {
            self.commit_dflash(slot, start_pos + draft_skip, draft_skip, t - draft_skip)?;
        }

        let (norm_rows, logits_rows) = match output {
            PrefillOutput::State => (0, 0),
            PrefillOutput::LastLogits => (1, 1),
            PrefillOutput::AllHidden => (t, 1),
            PrefillOutput::AllLogits => (t, t),
        };
        if norm_rows > 0 {
            run_final_norm_rows(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.final_norm,
                &self.scratch,
                &self.config,
                t - norm_rows..t,
            )?;
        }
        if let Some(sink) = moe_capture {
            let fn_bytes_len = t * h as usize * 2;
            let mut fn_buf = vec![0u8; fn_bytes_len];
            self.scratch
                .final_norm
                .subregion(0, fn_bytes_len)?
                .read_to_host_on_stream(&mut fn_buf, &self.stream)?;
            self.stream.synchronize()?;
            sink(self.config.layers.len(), &fn_buf, &[], &[])?;
        }
        if let Some(sink) = capture.as_deref_mut() {
            capture_bf16(
                &self.stream,
                &self.scratch.final_norm,
                "final_norm",
                &[t as u64, u64::from(h)],
                sink,
            )?;
        }

        let mut pending_mtp_sync: Option<(usize, usize)> = None;
        unsafe {
            if self.weights.mtp.is_some() && t > 0 {
                let h_bytes = h as usize * 2;
                let bh_bytes = b as usize * h_bytes;
                if self.mtp_kv_pool.is_some() {
                    if start_pos > 0 {
                        self.scratch
                            .ple_conv_out
                            .device_ptr()
                            .copy_from_device_async(
                                self.slots[slot].last_hidden_stream.device_ptr(),
                                bh_bytes,
                                &self.stream,
                            )?;
                        if t > 1 {
                            self.scratch
                                .ple_conv_out
                                .device_ptr()
                                .offset(bh_bytes)
                                .copy_from_device_async(
                                    self.scratch.residual_stream.device_ptr(),
                                    (t - 1) * bh_bytes,
                                    &self.stream,
                                )?;
                        }
                        pending_mtp_sync = Some((start_pos - 1, 0));
                    } else if t > 1 {
                        self.scratch
                            .ple_conv_out
                            .device_ptr()
                            .copy_from_device_async(
                                self.scratch.residual_stream.device_ptr(),
                                (t - 1) * bh_bytes,
                                &self.stream,
                            )?;
                        pending_mtp_sync = Some((0, 1));
                    }
                }
                if norm_rows > 0 {
                    self.slots[slot]
                        .last_hidden
                        .device_ptr()
                        .copy_from_device_async(
                            self.scratch
                                .final_norm
                                .device_ptr()
                                .offset((norm_rows - 1) * h_bytes),
                            h_bytes,
                            &self.stream,
                        )?;
                }
                self.slots[slot]
                    .last_hidden_stream
                    .device_ptr()
                    .copy_from_device_async(
                        self.scratch
                            .residual_stream
                            .device_ptr()
                            .offset((t - 1) * bh_bytes),
                        bh_bytes,
                        &self.stream,
                    )?;
            }
            if logits_rows > 0 {
                self.linear.forward(
                    &self.stream,
                    &self.weights.lm_head,
                    self.scratch
                        .final_norm
                        .device_ptr()
                        .offset((norm_rows - logits_rows) * h as usize * 2),
                    self.scratch.logits.device_ptr(),
                    logits_rows,
                )?;
            }
        }
        self.last_logits_rows = logits_rows;
        if let Some(sink) = capture {
            capture_bf16(
                &self.stream,
                &self.scratch.logits,
                "logits",
                &[t as u64, u64::from(self.config.vocab_size)],
                sink,
            )?;
        }
        if let Some((mtp_start_pos, tok_offset)) = pending_mtp_sync {
            self.sync_official_mtp_kv_from_device(
                slot,
                mtp_start_pos,
                self.scratch
                    .token_ids
                    .device_ptr()
                    .offset(tok_offset * size_of::<u32>()),
                t - tok_offset,
                self.scratch.ple_conv_out.device_ptr(),
            )?;
        }
        Ok(())
    }
}
