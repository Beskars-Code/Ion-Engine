use ion_hal::GraphCapture;
use ion_kernels::linear::WeightFormat;
use ion_kernels::ops::LmHeadArgmaxArgs;

use super::super::scratch::LM_ARGMAX_BLOCKS;
use super::hyperconn::run_final_norm;
use super::{CapturedDecodeGraph, Qwen4Runtime};

use crate::error::{EngineError, Result};
use crate::scheduler::{SamplingParams, SequenceId};

impl Qwen4Runtime {
    /// Runs one steady-state decode token on slot 0 using a captured CUDA Graph
    /// (including zero-sync tiered expert caching when offloaded) and returns the
    /// next sampled token.
    pub fn decode_one(&mut self, token: u32, params: &SamplingParams) -> Result<u32> {
        self.validate_input_tokens_slot(0, &[token])?;
        if self.mtp_kv_pool.is_some() {
            self.forward_chunk_slot(0, &[token], None, None)?;
            return self.sample_next(params);
        }

        let pos = self.slots[0].pos();
        self.slots[0].token_history.push(token);

        let greedy = params.temperature <= 0.0 || params.top_k == 1;
        let fused_greedy = greedy && self.weights.lm_head.format == WeightFormat::Bf16;
        let kv_staged = !self.slots[0].all_kv_hot(pos + 1);
        let stage_idx = usize::from(kv_staged);
        self.ensure_decode_graph(fused_greedy, kv_staged)?;
        self.prepare_tiered_step()?;

        self.decode_inputs.upload_async(
            &token.to_le_bytes(),
            pos as u32,
            &self.scratch.token_ids,
            &self.scratch.decode_pos,
            &self.stream,
        )?;

        let has_ple = self.ple_ring.is_some();
        if has_ple {
            let graph = if fused_greedy {
                self.graphs.greedy[stage_idx]
                    .as_ref()
                    .expect("just captured")
            } else {
                self.graphs.logits[stage_idx]
                    .as_ref()
                    .expect("just captured")
            };
            match graph {
                CapturedDecodeGraph::SplitPle { pre_ple, .. } => {
                    pre_ple.replay(&self.stream)?;
                }
                CapturedDecodeGraph::Single(_) => unreachable!("PLE uses SplitPle graph"),
            }
            self.enqueue_ple_prefetch_slot(0, 1, pos, true)?;
            let graph = if fused_greedy {
                self.graphs.greedy[stage_idx]
                    .as_ref()
                    .expect("just captured")
            } else {
                self.graphs.logits[stage_idx]
                    .as_ref()
                    .expect("just captured")
            };
            match graph {
                CapturedDecodeGraph::SplitPle { post_ple, .. } => {
                    post_ple.replay(&self.stream)?;
                }
                CapturedDecodeGraph::Single(_) => unreachable!("PLE uses SplitPle graph"),
            }
            if let Some(ring) = &mut self.ple_ring {
                ring.ple_consumed.record(&self.stream)?;
                ring.has_consumed = true;
            }
        } else {
            // In unified-memory mode, PLE lives in `UnifiedCoherentArena` and gathers
            // directly on `self.stream` right before replaying the single decode graph (F4).
            if self.weights.unified_ple.is_some() {
                self.enqueue_ple_prefetch_slot(0, 1, pos, false)?;
            }
            let graph = if fused_greedy {
                self.graphs.greedy[stage_idx]
                    .as_ref()
                    .expect("just captured")
            } else {
                self.graphs.logits[stage_idx]
                    .as_ref()
                    .expect("just captured")
            };
            match graph {
                CapturedDecodeGraph::Single(g) => g.replay(&self.stream)?,
                CapturedDecodeGraph::SplitPle { .. } => unreachable!("no PLE uses Single graph"),
            }
        }

        self.commit_dflash(0, pos, 0, 1)?;
        self.mark_tiered_step_logged(1)?;
        if fused_greedy {
            self.last_logits_rows = 0;
            let mut out_bytes = [0u8; 4];
            self.scratch
                .sampled_token
                .read_to_host_on_stream(&mut out_bytes, &self.stream)?;
            self.flush_tiered_expert_log(true)?;
            Ok(u32::from_le_bytes(out_bytes))
        } else {
            self.last_logits_rows = 1;
            self.sample_next(params)
        }
    }

    /// Batched multi-sequence decode step (M4): shares every dense, MoE, and
    /// LM-head weight read across all `requests.len()` active sequences while
    /// updating each sequence's own GDN recurrent state and QSA KV cache slot.
    pub fn decode_batch(
        &mut self,
        requests: &[(SequenceId, u32, SamplingParams)],
    ) -> Result<Vec<(SequenceId, u32)>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        // Single active sequence in slot 0 uses the captured CUDA Graph fast path.
        if requests.len() == 1
            && let Some(&slot) = self.slot_map.get(&requests[0].0)
            && slot == 0
        {
            let mut counter = self.slot_draw_counters[0];
            let prev = self.seq_draw_counter;
            self.seq_draw_counter = counter;
            let res = self.decode_one(requests[0].1, &requests[0].2);
            counter = self.seq_draw_counter;
            self.seq_draw_counter = prev;
            self.slot_draw_counters[0] = counter;
            return Ok(vec![(requests[0].0, res?)]);
        }

        let batch = requests.len();
        let mut slot_indices = Vec::with_capacity(batch);
        let mut start_positions = Vec::with_capacity(batch);
        let mut token_bytes = Vec::with_capacity(batch * 4);
        for (id, tok, _) in requests {
            let slot = *self
                .slot_map
                .get(id)
                .ok_or(EngineError::InvalidSequence(id.0))?;
            self.validate_input_tokens_slot(slot, &[*tok])?;
            let pos = self.slots[slot].pos();
            self.slots[slot].token_history.push(*tok);
            slot_indices.push(slot);
            start_positions.push(pos);
            token_bytes.extend_from_slice(&tok.to_le_bytes());
        }

        let b_u32 = batch as u32;
        let h = self.config.hidden_size;
        let br = self.config.hyper_branches;
        self.prepare_tiered_step()?;

        self.scratch
            .token_ids
            .write_from_host_on_stream(&token_bytes, &self.stream)?;
        // SAFETY: `batch <= scratch.max_tokens` and all token ids were validated.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                b_u32,
                h,
            )?;
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                b_u32,
                br,
                h,
            )?;
        }

        self.enqueue_ple_prefetch_batch(&slot_indices, &start_positions)?;

        for layer_idx in 0..self.config.layers.len() {
            let is_ple_layer = self.weights.layers[layer_idx].ple.is_some();
            if is_ple_layer && let Some(ring) = &self.ple_ring {
                self.stream.wait_event(&ring.ple_ready)?;
            }
            self.run_batched_decode_layer(layer_idx, &slot_indices, &start_positions, false)?;
            if is_ple_layer && let Some(ring) = &mut self.ple_ring {
                ring.ple_consumed.record(&self.stream)?;
                ring.has_consumed = true;
            }
        }

        run_final_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.final_norm,
            &self.scratch,
            &self.config,
            batch,
        )?;
        // SAFETY: batched head buffers are sized for `batch <= scratch.max_tokens`.
        unsafe {
            self.linear.forward(
                &self.stream,
                &self.weights.lm_head,
                self.scratch.final_norm.device_ptr(),
                self.scratch.logits.device_ptr(),
                batch,
            )?;
        }
        self.last_logits_rows = batch;
        self.mark_tiered_step_logged(batch)?;

        let mut out = Vec::with_capacity(batch);
        let h_bytes = self.config.hidden_size as usize * 2;
        let bh_bytes = self.config.hyper_branches as usize * h_bytes;
        let sync_mtp = self.mtp_kv_pool.is_some();
        for (row_idx, (id, _, params)) in requests.iter().enumerate() {
            let slot = slot_indices[row_idx];
            self.commit_dflash(slot, start_positions[row_idx], row_idx, 1)?;
            if self.weights.mtp.is_some() {
                // SAFETY: `scratch.final_norm` / `residual_stream` / `ple_conv_out` hold `batch` rows.
                unsafe {
                    if sync_mtp && start_positions[row_idx] > 0 {
                        self.scratch
                            .ple_conv_out
                            .device_ptr()
                            .offset(row_idx * bh_bytes)
                            .copy_from_device_async(
                                self.slots[slot].last_hidden_stream.device_ptr(),
                                bh_bytes,
                                &self.stream,
                            )?;
                    }
                    self.slots[slot]
                        .last_hidden
                        .device_ptr()
                        .copy_from_device_async(
                            self.scratch
                                .final_norm
                                .device_ptr()
                                .offset(row_idx * h_bytes),
                            h_bytes,
                            &self.stream,
                        )?;
                    self.slots[slot]
                        .last_hidden_stream
                        .device_ptr()
                        .copy_from_device_async(
                            self.scratch
                                .residual_stream
                                .device_ptr()
                                .offset(row_idx * bh_bytes),
                            bh_bytes,
                            &self.stream,
                        )?;
                }
            }
            let mut counter = self.slot_draw_counters[slot];
            let tok = self.sample_logits_row(row_idx, params, &mut counter)?;
            self.slot_draw_counters[slot] = counter;
            out.push((*id, tok));
        }
        if sync_mtp {
            for (row_idx, (_, in_tok, _)) in requests.iter().enumerate() {
                let pos = start_positions[row_idx];
                if pos > 0 {
                    let slot = slot_indices[row_idx];
                    self.sync_official_mtp_kv(
                        slot,
                        pos - 1,
                        &[*in_tok],
                        self.scratch
                            .ple_conv_out
                            .device_ptr()
                            .offset(row_idx * bh_bytes),
                    )?;
                }
            }
        }
        self.flush_tiered_expert_log(true)?;
        Ok(out)
    }

    fn ensure_decode_graph(&mut self, fused_greedy: bool, kv_staged: bool) -> Result<()> {
        let stage_idx = usize::from(kv_staged);
        let present = if fused_greedy {
            self.graphs.greedy[stage_idx].is_some()
        } else {
            self.graphs.logits[stage_idx].is_some()
        };
        if present {
            return Ok(());
        }
        self.stream.synchronize()?;
        let captured = self.capture_decode_graph(fused_greedy, kv_staged)?;
        if fused_greedy {
            self.graphs.greedy[stage_idx] = Some(captured);
        } else {
            self.graphs.logits[stage_idx] = Some(captured);
        }
        Ok(())
    }

    fn capture_decode_graph(
        &self,
        fused_greedy: bool,
        kv_staged: bool,
    ) -> Result<CapturedDecodeGraph> {
        let pos_ptr = Some(self.scratch.decode_pos.device_ptr());
        let all_hot = !kv_staged;
        let ple_layer = self
            .ple_ring
            .as_ref()
            .and_then(|_| self.config.ple.as_ref().map(|p| p.layer as usize));

        if let Some(split_at) = ple_layer {
            let cap_pre = GraphCapture::begin(&self.stream)?;
            self.record_decode_stem()?;
            for layer_idx in 0..split_at {
                self.record_layer_ops(
                    0,
                    layer_idx,
                    1,
                    0,
                    pos_ptr,
                    true,
                    all_hot,
                    self.expert_cache.as_ref(),
                    None,
                    None,
                )?;
            }
            let pre_ple = cap_pre.finish()?;

            let cap_post = GraphCapture::begin(&self.stream)?;
            for layer_idx in split_at..self.config.layers.len() {
                self.record_layer_ops(
                    0,
                    layer_idx,
                    1,
                    0,
                    pos_ptr,
                    true,
                    all_hot,
                    self.expert_cache.as_ref(),
                    None,
                    None,
                )?;
            }
            self.record_decode_head(fused_greedy)?;
            let post_ple = cap_post.finish()?;

            Ok(CapturedDecodeGraph::SplitPle { pre_ple, post_ple })
        } else {
            let cap = GraphCapture::begin(&self.stream)?;
            self.record_decode_stem()?;
            for layer_idx in 0..self.config.layers.len() {
                self.record_layer_ops(
                    0,
                    layer_idx,
                    1,
                    0,
                    pos_ptr,
                    true,
                    all_hot,
                    self.expert_cache.as_ref(),
                    None,
                    None,
                )?;
            }
            self.record_decode_head(fused_greedy)?;
            Ok(CapturedDecodeGraph::Single(cap.finish()?))
        }
    }

    fn record_decode_stem(&self) -> Result<()> {
        let h = self.config.hidden_size;
        let b = self.config.hyper_branches;
        // SAFETY: `token_ids`, `embed`, and `residual_stream` are sized for >= 1 token.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                1,
                h,
            )?;
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                1,
                b,
                h,
            )?;
        }
        Ok(())
    }

    fn record_decode_head(&self, fused_greedy: bool) -> Result<()> {
        let h = self.config.hidden_size;
        run_final_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.final_norm,
            &self.scratch,
            &self.config,
            1,
        )?;
        // SAFETY: head buffers remain live for the lifetime of the captured graph.
        unsafe {
            if fused_greedy {
                let blocks = self
                    .config
                    .vocab_size
                    .div_ceil(8)
                    .min(LM_ARGMAX_BLOCKS as u32)
                    .max(1);
                self.ops.lm_head_argmax(
                    &self.stream,
                    LmHeadArgmaxArgs {
                        weight: self.weights.lm_head.data,
                        x: self.scratch.final_norm.device_ptr(),
                        partial_val: self.scratch.lm_argmax_val.device_ptr(),
                        partial_idx: self.scratch.lm_argmax_idx.device_ptr(),
                        out_token: self.scratch.sampled_token.device_ptr(),
                        vocab_size: self.config.vocab_size,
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
            }
        }
        Ok(())
    }
}
