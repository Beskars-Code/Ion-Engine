use std::ops::Range;

use ion_hal::{CudaGraph, GraphCapture};
use ion_model::MixerSpec;

use super::super::dflash::{Dflash, WINDOW};
use super::capture::{CalibrationCapture, capture_bf16, capture_dense_input};
use super::hyperconn::run_final_norm_rows;
use super::{CapturedTensor, Qwen4Runtime};

use crate::error::{EngineError, Result};
use crate::scheduler::{SamplingParams, SequenceId};

enum PrefillOutput {
    State,
    LastLogits,
    AllHidden,
    AllLogits,
}

struct PrefillChunk {
    output: PrefillOutput,
    draft_skip: usize,
    replay_layers: bool,
}

#[derive(Default)]
enum PrefillLayerGraph {
    #[default]
    Pending,
    Unsupported,
    Ready(CudaGraph),
}

pub(super) struct PrefillGraphs {
    rows: usize,
    layers: Vec<PrefillLayerGraph>,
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
        let replay_layers = tokens.len() >= 16384 && slot == 0 && self.expert_cache.is_none();
        let mut chunks = tokens.chunks(chunk_size);
        let last = chunks.next_back().expect("nonempty tokens");
        for (index, chunk) in chunks.enumerate() {
            let skip = draft_skip(chunk.len(), index * chunk_size);
            self.forward_prefill_chunk(
                slot,
                chunk,
                PrefillChunk {
                    output: PrefillOutput::State,
                    draft_skip: skip,
                    replay_layers: replay_layers
                        && chunk.len() == chunk_size
                        && (self.dflash.is_none() || skip == chunk.len()),
                },
                None,
                None,
            )?;
        }
        self.forward_prefill_chunk(
            slot,
            last,
            PrefillChunk {
                output: last_output,
                draft_skip: draft_skip(last.len(), tokens.len() - last.len()),
                replay_layers: false,
            },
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
        calibration: Option<&mut CalibrationCapture<'_>>,
    ) -> Result<()> {
        let output = if capture.is_some() {
            PrefillOutput::AllLogits
        } else {
            PrefillOutput::AllHidden
        };
        self.forward_prefill_chunk(
            slot,
            tokens,
            PrefillChunk {
                output,
                draft_skip: 0,
                replay_layers: false,
            },
            capture,
            calibration,
        )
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

    fn record_prefill_layers(
        &mut self,
        layers: Range<usize>,
        slot: usize,
        rows: usize,
        start_pos: usize,
        capture: &mut Option<&mut Vec<CapturedTensor>>,
        calibration: &mut Option<&mut CalibrationCapture<'_>>,
    ) -> Result<()> {
        let all_hot = self.slots[slot].all_kv_hot(start_pos + rows);
        for layer in layers {
            let is_ple_layer = self.weights.layers[layer].ple.is_some();
            if is_ple_layer && let Some(ring) = &self.ple_ring {
                self.stream.wait_event(&ring.ple_ready)?;
            }
            self.record_layer_ops(
                slot,
                layer,
                rows,
                start_pos,
                None,
                false,
                all_hot,
                self.expert_cache.as_ref(),
                capture.as_deref_mut(),
                calibration.as_deref_mut(),
            )?;
            if is_ple_layer && let Some(ring) = &mut self.ple_ring {
                ring.ple_consumed.record(&self.stream)?;
                ring.has_consumed = true;
            }
        }
        Ok(())
    }

    fn capture_prefill_gdn(&self, layers: Range<usize>, rows: usize) -> Result<CudaGraph> {
        let capture = GraphCapture::begin(&self.stream)?;
        for layer in layers {
            self.record_layer_ops(0, layer, rows, 0, None, false, true, None, None, None)?;
        }
        capture.finish().map_err(Into::into)
    }

    fn record_prefill_graphs(&mut self, rows: usize, start_pos: usize) -> Result<()> {
        let layer_count = self.config.layers.len();
        let Some(mut graphs) = self
            .graphs
            .prefill
            .take()
            .filter(|cached| cached.rows == rows)
        else {
            self.record_prefill_layers(0..layer_count, 0, rows, start_pos, &mut None, &mut None)?;
            self.graphs.prefill = Some(PrefillGraphs {
                rows,
                layers: (0..layer_count)
                    .map(|_| PrefillLayerGraph::Pending)
                    .collect(),
            });
            return Ok(());
        };

        let result = (|| -> Result<()> {
            let mut layer = 0;
            while layer < layer_count {
                let gdn_layers = self.config.layers[layer..]
                    .iter()
                    .take_while(|spec| matches!(spec.mixer, MixerSpec::GatedDeltaNet { .. }))
                    .count();
                let end = layer + gdn_layers.max(1);
                let range = layer..end;
                if gdn_layers > 0 && matches!(graphs.layers[layer], PrefillLayerGraph::Pending) {
                    graphs.layers[layer] = match self.capture_prefill_gdn(range.clone(), rows) {
                        Ok(graph) => PrefillLayerGraph::Ready(graph),
                        Err(_) => PrefillLayerGraph::Unsupported,
                    };
                }
                if let PrefillLayerGraph::Ready(graph) = &graphs.layers[layer] {
                    let touches_ple = self.weights.layers[range]
                        .iter()
                        .any(|weights| weights.ple.is_some());
                    let ple = self.ple_ring.as_mut().filter(|_| touches_ple);
                    if let Some(ring) = &ple {
                        self.stream.wait_event(&ring.ple_ready)?;
                    }
                    graph.replay(&self.stream)?;
                    if let Some(ring) = ple {
                        ring.ple_consumed.record(&self.stream)?;
                        ring.has_consumed = true;
                    }
                } else {
                    self.record_prefill_layers(range, 0, rows, start_pos, &mut None, &mut None)?;
                }
                layer = end;
            }
            Ok(())
        })();
        self.graphs.prefill = Some(graphs);
        result
    }

    fn forward_prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        chunk: PrefillChunk,
        mut capture: Option<&mut Vec<CapturedTensor>>,
        mut calibration: Option<&mut CalibrationCapture<'_>>,
    ) -> Result<()> {
        let PrefillChunk {
            output,
            draft_skip,
            replay_layers,
        } = chunk;
        let t = tokens.len();
        let fp4_rows = match output {
            PrefillOutput::State => t,
            PrefillOutput::LastLogits => t.saturating_sub(1),
            PrefillOutput::AllHidden | PrefillOutput::AllLogits => 0,
        };
        let _fp4_prefill = self.linear.shared_gemm.scope_fp4_prefill(fp4_rows);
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
        let layers_result = if replay_layers && capture.is_none() && calibration.is_none() {
            self.record_prefill_graphs(t, start_pos)
        } else {
            self.record_prefill_layers(
                0..self.config.layers.len(),
                slot,
                t,
                start_pos,
                &mut capture,
                &mut calibration,
            )
        };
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
        match calibration {
            Some(CalibrationCapture::Moe(sink)) => {
                let mut fn_buf = vec![0u8; t * h as usize * 2];
                self.scratch
                    .final_norm
                    .read_to_host_on_stream(&mut fn_buf, &self.stream)?;
                sink(self.config.layers.len(), &fn_buf, &[], &[])?;
            }
            Some(CalibrationCapture::Dense(sink)) => capture_dense_input(
                &self.stream,
                &self.scratch.final_norm,
                "lm_head",
                t,
                h as usize,
                sink,
            )?,
            None => {}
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
