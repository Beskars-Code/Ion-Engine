use ion_hal::{DevicePtr, GraphCapture};
use ion_kernels::linear::WeightFormat;
use ion_kernels::ops::{GdnRollbackArgs, LmHeadArgmaxArgs, TreeMaskArgs};

use super::super::ple::bf16_bytes_to_f32;
use super::super::scratch::LM_ARGMAX_BLOCKS;
use super::hyperconn::run_final_norm;
use super::{MAX_VERIFY_TOKENS, Qwen4Runtime, SpeculativeVerifyResult};

use crate::error::{EngineError, Result};
use crate::scheduler::SequenceId;

impl Qwen4Runtime {
    /// Applies the CUDA speculative tree-attention visibility mask (`ion_tree_attention_mask`).
    ///
    /// # Safety
    /// `scores` must point to a live `[heads, parent_idx.len(), parent_idx.len()]` FP32 buffer.
    pub unsafe fn apply_tree_attention_mask(
        &self,
        scores: DevicePtr,
        parent_idx: &[i32],
        heads: u32,
    ) -> Result<()> {
        let n = parent_idx.len();
        if n == 0 {
            return Ok(());
        }
        if n > MAX_VERIFY_TOKENS {
            return Err(EngineError::DoesNotFit {
                what: "speculative tree mask nodes",
                needed: n as u64,
                available: MAX_VERIFY_TOKENS as u64,
            });
        }
        for &p in parent_idx {
            if p < -1 || p >= n as i32 {
                return Err(EngineError::InvalidWeight {
                    name: "tree_attention_mask.parent_idx".to_owned(),
                    detail: format!("parent index {p} out of range -1..{n}"),
                });
            }
        }
        let bytes: Vec<u8> = parent_idx.iter().flat_map(|p| p.to_le_bytes()).collect();
        self.scratch
            .tree_parents
            .write_from_host_on_stream(&bytes, &self.stream)?;
        unsafe {
            self.ops.tree_attention_mask(
                &self.stream,
                TreeMaskArgs {
                    scores,
                    parent_idx: self.scratch.tree_parents.device_ptr(),
                    heads,
                    tree_size: n as u32,
                },
            )?;
        }
        Ok(())
    }

    /// Runs one batched target verification pass over `tokens = [last_token, d_0, ..., d_{k-1}]`
    /// on `id`'s slot (M5). Every dense, MoE, and LM-head weight is read once across all
    /// `tokens.len()` candidates. The rollback ring retains GDN update factors or
    /// snapshots so the accepted prefix can be committed without another model forward.
    pub fn verify_speculative_tokens(
        &mut self,
        id: SequenceId,
        tokens: &[u32],
        greedy_only: bool,
    ) -> Result<SpeculativeVerifyResult> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        if tokens.is_empty() {
            return Ok(SpeculativeVerifyResult {
                argmax_tokens: Vec::new(),
                logits_f32: None,
                base_pos: self.slots[slot].pos(),
            });
        }
        let n = tokens.len();
        let base_pos = self.forward_verify_rows(slot, tokens, greedy_only)?;
        let vocab = self.config.vocab_size;
        let mut raw_argmax = vec![0u8; n * 4];
        self.scratch
            .sampled_token
            .read_to_host_on_stream(&mut raw_argmax, &self.stream)?;
        self.flush_tiered_expert_log(true)?;
        let argmax_tokens: Vec<u32> = raw_argmax
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let logits_f32 = if greedy_only {
            None
        } else {
            let bytes = n * vocab as usize * 2;
            let mut host_bf16 = vec![0u8; bytes];
            self.scratch
                .logits
                .read_to_host_on_stream(&mut host_bf16, &self.stream)?;
            Some(bf16_bytes_to_f32(&host_bf16))
        };

        Ok(SpeculativeVerifyResult {
            argmax_tokens,
            logits_f32,
            base_pos,
        })
    }

    pub(super) fn forward_verify_rows(
        &mut self,
        slot: usize,
        tokens: &[u32],
        greedy_only: bool,
    ) -> Result<usize> {
        self.validate_input_tokens_slot(slot, tokens)?;
        let n = tokens.len();
        if n > MAX_VERIFY_TOKENS {
            return Err(EngineError::DoesNotFit {
                what: "speculative verification token buffer",
                needed: n as u64,
                available: MAX_VERIFY_TOKENS as u64,
            });
        }
        if let Some(ring) = &self.spec_ring
            && n > ring.steps.len()
        {
            return Err(EngineError::DoesNotFit {
                what: "speculative rollback steps",
                needed: n as u64,
                available: ring.steps.len() as u64,
            });
        }

        let base_pos = self.slots[slot].pos();
        self.slots[slot].token_history.extend_from_slice(tokens);
        let slot_indices = vec![slot; n];
        let start_positions: Vec<usize> = (0..n).map(|i| base_pos + i).collect();
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.prepare_tiered_step()?;
        self.decode_inputs.upload_async(
            &token_bytes,
            base_pos as u32,
            &self.scratch.token_ids,
            &self.scratch.decode_pos,
            &self.stream,
        )?;
        self.enqueue_ple_prefetch_batch(&slot_indices, &start_positions)?;
        if let Some(ring) = &self.ple_ring {
            self.stream.wait_event(&ring.ple_ready)?;
        }

        // The ring has one row per configured proposal plus the anchor. Warm
        // this fixed shape before capture. Replays read the position and page
        // table on device; shorter proposals at request boundaries stay eager.
        let full_dflash_block = self.dflash.is_some()
            && slot == 0
            && greedy_only
            && self
                .spec_ring
                .as_ref()
                .is_some_and(|ring| ring.steps.len() == n);
        let kv_staged = !self.slots[slot].all_kv_hot(base_pos + n);
        let stage_idx = usize::from(kv_staged);
        if full_dflash_block && self.graphs.verify_warmed {
            if self.graphs.verify[stage_idx].is_none() {
                self.stream.synchronize()?;
                let capture = GraphCapture::begin(&self.stream)?;
                self.record_verify(&slot_indices, &start_positions, greedy_only)?;
                self.graphs.verify[stage_idx] = Some(capture.finish()?);
            }
            self.graphs.verify[stage_idx]
                .as_ref()
                .expect("captured verification")
                .replay(&self.stream)?;
        } else {
            self.record_verify(&slot_indices, &start_positions, greedy_only)?;
            if full_dflash_block {
                self.graphs.verify_warmed = true;
            }
        }
        if let Some(ring) = &mut self.ple_ring {
            ring.ple_consumed.record(&self.stream)?;
            ring.has_consumed = true;
        }
        self.last_logits_rows = n;
        self.mark_tiered_step_logged(n)?;
        Ok(base_pos)
    }

    fn record_verify(
        &self,
        slot_indices: &[usize],
        start_positions: &[usize],
        greedy_only: bool,
    ) -> Result<()> {
        let n = slot_indices.len();
        let n_u32 = n as u32;
        let h = self.config.hidden_size;
        let br = self.config.hyper_branches;
        // SAFETY: `n <= scratch.max_tokens` and all token ids were validated.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                n_u32,
                h,
            )?;
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                n_u32,
                br,
                h,
            )?;
        }

        for layer_idx in 0..self.config.layers.len() {
            self.run_batched_decode_layer(layer_idx, slot_indices, start_positions, true)?;
        }
        run_final_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.final_norm,
            &self.scratch,
            &self.config,
            n,
        )?;
        let greedy_bf16 = greedy_only && self.weights.lm_head.format == WeightFormat::Bf16;
        let tiled_head = greedy_bf16 && n > 1 && h % 8 == 0;
        // SAFETY: head buffers hold `n <= scratch.max_tokens` rows and are aligned.
        unsafe {
            if tiled_head {
                self.ops.lm_head_verify(
                    &self.stream,
                    self.weights.lm_head.data,
                    self.scratch.final_norm.device_ptr(),
                    self.scratch.logits.device_ptr(),
                    n_u32,
                    self.config.vocab_size,
                    h,
                )?;
            } else if !greedy_bf16 {
                self.linear.forward(
                    &self.stream,
                    &self.weights.lm_head,
                    self.scratch.final_norm.device_ptr(),
                    self.scratch.logits.device_ptr(),
                    n,
                )?;
            }
        }

        // Compute all N target argmax tokens asynchronously into `scratch.sampled_token[0..N]`
        // and read them back in ONE host sync (zero per-row round trips).
        let vocab = self.config.vocab_size;
        let fused_bf16 = greedy_bf16 && !tiled_head;
        let blocks = vocab.div_ceil(8).min(LM_ARGMAX_BLOCKS as u32).max(1);
        if !fused_bf16 {
            let tiles = (self.scratch.lm_argmax_val.bytes() / 4 / n)
                .min(LM_ARGMAX_BLOCKS)
                .min(vocab.div_ceil(256) as usize)
                .max(1);
            unsafe {
                self.ops.logits_argmax_rows(
                    &self.stream,
                    self.scratch.logits.device_ptr(),
                    self.scratch.lm_argmax_val.device_ptr(),
                    self.scratch.lm_argmax_idx.device_ptr(),
                    self.scratch.sampled_token.device_ptr(),
                    n_u32,
                    vocab,
                    tiles as u32,
                )?;
            }
            return Ok(());
        }
        for row_idx in 0..n {
            let out_tok_ptr = self.scratch.sampled_token.device_ptr().offset(row_idx * 4);
            // SAFETY: final_norm holds a hidden vector per row, output holds n u32s.
            unsafe {
                self.ops.lm_head_argmax(
                    &self.stream,
                    LmHeadArgmaxArgs {
                        weight: self.weights.lm_head.data,
                        x: self
                            .scratch
                            .final_norm
                            .device_ptr()
                            .offset(row_idx * h as usize * 2),
                        partial_val: self.scratch.lm_argmax_val.device_ptr(),
                        partial_idx: self.scratch.lm_argmax_idx.device_ptr(),
                        out_token: out_tok_ptr,
                        vocab_size: vocab,
                        hidden: h,
                        num_blocks: blocks,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Commits the accepted prefix (`0..=accepted_idx`) after `verify_speculative_tokens`:
    /// saves `final_norm[accepted_idx]` into `last_hidden` for the next MTP draft, and
    /// updates the recurrent state and restores any speculative tail past that prefix.
    pub fn commit_speculative_prefix(
        &mut self,
        id: SequenceId,
        accepted_idx: usize,
        keep_history_len: usize,
        need_rollback: bool,
    ) -> Result<()> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        let h_bytes = self.config.hidden_size as usize * 2;
        let bh_bytes = self.config.hyper_branches as usize * h_bytes;
        let mut pending_mtp_sync: Option<(usize, Vec<u32>)> = None;
        if let Some(ring) = &self.spec_ring
            && !ring.replay.is_empty()
        {
            let rows = accepted_idx
                .checked_add(1)
                .filter(|&n| {
                    n <= ring.steps.len() && n <= self.last_logits_rows && n <= keep_history_len
                })
                .ok_or(EngineError::NoLogitsAvailable)?;
            let layers: Vec<_> = ring
                .replay
                .iter()
                .zip(&self.slots[slot].layers)
                .filter_map(|(replay, state)| {
                    let replay = replay.as_ref()?;
                    let state = state.as_ref().expect("GDN layer state");
                    Some(ion_kernels::ops::GdnCommitLayer {
                        state: state.rec_state.device_ptr().0,
                        tail: state.conv_tail.device_ptr().0,
                        updates: replay.updates.device_ptr().0,
                        raw: replay.raw_qkv.device_ptr().0,
                        heads: replay.heads,
                        channels: replay.channels,
                        kernel: replay.conv_kernel,
                        reserved: 0,
                    })
                })
                .collect();
            // Each layer owns disjoint state. The prefix fits all saved verification
            // records and this stream orders their reuse by the next verification.
            unsafe {
                self.ops
                    .gdn_commit_layers(&self.stream, &layers, rows as u32)?
            };
        }
        if self.dflash.is_some() {
            let count = accepted_idx
                .checked_add(1)
                .filter(|&n| n <= self.last_logits_rows && n <= keep_history_len)
                .ok_or(EngineError::NoLogitsAvailable)?;
            self.commit_dflash(slot, keep_history_len - count, 0, count)?;
        }
        if self.weights.mtp.is_some() && accepted_idx < self.last_logits_rows {
            // Prepare official MTP KV sync BEFORE overwriting `last_hidden_stream` (F20).
            if self.mtp_kv_pool.is_some() {
                let base_pos = keep_history_len.saturating_sub(accepted_idx + 1);
                if keep_history_len <= self.slots[slot].token_history.len() {
                    let accepted_tokens =
                        self.slots[slot].token_history[base_pos..keep_history_len].to_vec();
                    // SAFETY: `ple_conv_out` holds `max_tokens` rows and `residual_stream` holds `last_logits_rows`.
                    unsafe {
                        if base_pos > 0 {
                            self.scratch
                                .ple_conv_out
                                .device_ptr()
                                .copy_from_device_async(
                                    self.slots[slot].last_hidden_stream.device_ptr(),
                                    bh_bytes,
                                    &self.stream,
                                )?;
                            if accepted_idx > 0 {
                                self.scratch
                                    .ple_conv_out
                                    .device_ptr()
                                    .offset(bh_bytes)
                                    .copy_from_device_async(
                                        self.scratch.residual_stream.device_ptr(),
                                        accepted_idx * bh_bytes,
                                        &self.stream,
                                    )?;
                            }
                            pending_mtp_sync = Some((base_pos - 1, accepted_tokens));
                        } else if accepted_idx > 0 {
                            self.scratch
                                .ple_conv_out
                                .device_ptr()
                                .copy_from_device_async(
                                    self.scratch.residual_stream.device_ptr(),
                                    accepted_idx * bh_bytes,
                                    &self.stream,
                                )?;
                            pending_mtp_sync = Some((0, accepted_tokens[1..].to_vec()));
                        }
                    }
                }
            }
            // SAFETY: `scratch.final_norm` / `residual_stream` hold `last_logits_rows` rows.
            unsafe {
                self.slots[slot]
                    .last_hidden
                    .device_ptr()
                    .copy_from_device_async(
                        self.scratch
                            .final_norm
                            .device_ptr()
                            .offset(accepted_idx * h_bytes),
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
                            .offset(accepted_idx * bh_bytes),
                        bh_bytes,
                        &self.stream,
                    )?;
            }
        }
        if let Some((mtp_start_pos, mtp_tokens)) = pending_mtp_sync {
            self.sync_official_mtp_kv(
                slot,
                mtp_start_pos,
                &mtp_tokens,
                self.scratch.ple_conv_out.device_ptr(),
            )?;
        }
        if need_rollback {
            if let Some(ring) = &self.spec_ring {
                if let Some(step_backups) = ring.steps.get(accepted_idx) {
                    for backup in step_backups {
                        if let Some(rec) = &self.slots[slot].layers[backup.layer_idx] {
                            // SAFETY: live slot buffers and backup ring buffers are disjoint and identically sized.
                            unsafe {
                                self.ops.gdn_rollback(
                                    &self.stream,
                                    GdnRollbackArgs {
                                        dst_rec_state: rec.rec_state.device_ptr(),
                                        src_rec_state: backup.rec_state.device_ptr(),
                                        rec_f32_count: backup.rec_f32_count,
                                        dst_conv_tail: rec.conv_tail.device_ptr(),
                                        src_conv_tail: backup.conv_tail.device_ptr(),
                                        conv_bf16_count: backup.conv_bf16_count,
                                    },
                                )?;
                            }
                        }
                    }
                }
                if let Some(Some(ple_backup)) = ring.ple_conv_tails.get(accepted_idx)
                    && let Some(ple_dst) = &self.slots[slot].ple_conv_tail
                {
                    // SAFETY: live PLE conv tail and rollback backup are disjoint and identically sized.
                    unsafe {
                        ple_dst.device_ptr().copy_from_device_async(
                            ple_backup.device_ptr(),
                            ple_dst.bytes(),
                            &self.stream,
                        )?;
                    }
                }
                if let Some(idx_backups) = ring.qsa_idx_tails.get(accepted_idx) {
                    for (layer_idx, backup) in idx_backups {
                        if let Some(dst) = &self.slots[slot].qsa_idx_tails[*layer_idx] {
                            // SAFETY: live QSA indexer tail and rollback backup are disjoint.
                            unsafe {
                                dst.device_ptr().copy_from_device_async(
                                    backup.device_ptr(),
                                    dst.bytes(),
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                }
            }
            self.slots[slot].token_history.truncate(keep_history_len);
        }
        Ok(())
    }
}
