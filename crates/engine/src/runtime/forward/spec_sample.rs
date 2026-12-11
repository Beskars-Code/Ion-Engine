use ion_kernels::ops::SampleArgs;
use ion_kernels::ops::SparseProposal;

use super::Qwen4Runtime;

use crate::error::{EngineError, Result};
use crate::scheduler::{SamplingParams, SequenceId};

pub(super) const DRAW_SEED_STRIDE: u64 = 0xBF58_476D_1CE4_E5B9;

pub(super) fn sampling_seed(params: &SamplingParams, draw: u64) -> u64 {
    params
        .seed
        .unwrap_or(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(draw.wrapping_mul(DRAW_SEED_STRIDE))
}

impl Qwen4Runtime {
    /// Verifies deterministic proposals by drawing from each target row on the GPU.
    /// Only draws up to the first mismatch (or the bonus row) advance the sequence RNG.
    pub(crate) fn verify_point_proposals(
        &mut self,
        id: SequenceId,
        tokens: &[u32],
        params: &SamplingParams,
    ) -> Result<(usize, Vec<u32>)> {
        self.verify_sampled_rows(id, tokens, params, &[])
    }

    /// Verify target rows against the actual conditional sparse draft distribution.
    pub(crate) fn verify_sparse_proposals(
        &mut self,
        id: SequenceId,
        anchor: u32,
        drafts: &[SparseProposal],
        params: &SamplingParams,
    ) -> Result<(usize, Vec<u32>)> {
        let mut tokens = Vec::with_capacity(1 + drafts.len());
        tokens.push(anchor);
        tokens.extend(drafts.iter().map(|draft| draft.token));
        self.verify_sampled_rows(id, &tokens, params, drafts)
    }

    fn verify_sampled_rows(
        &mut self,
        id: SequenceId,
        tokens: &[u32],
        params: &SamplingParams,
        drafts: &[SparseProposal],
    ) -> Result<(usize, Vec<u32>)> {
        let (&anchor, proposals) = tokens.split_first().ok_or(EngineError::NoLogitsAvailable)?;
        if proposals.is_empty() {
            let next = self.decode_batch(&[(id, anchor, params.clone())])?[0].1;
            return Ok((0, vec![next]));
        }
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        // DFlash's multi-row BF16 head materializes the logits in the greedy verify graph.
        // A quantized target head also writes the complete logits matrix.
        let base_pos = self.forward_verify_rows(slot, tokens, true)?;
        let first_draw = self.slot_draw_counters[slot].wrapping_add(1);
        let vocab = self.config.vocab_size;
        let args = SampleArgs {
            logits: self.scratch.logits.device_ptr(),
            scratch_probs: self.scratch.sample_probs.device_ptr(),
            out_token: self.scratch.sampled_token.device_ptr(),
            vocab_size: vocab,
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            seed: sampling_seed(params, first_draw),
        };
        // All GDN projections have finished on this stream. Their temporary can
        // now hold independent sampler rows, including the nonfinite-logit fallback.
        let workspace = &self.scratch.qkv_conv;
        let row_args = SampleArgs {
            scratch_probs: workspace.device_ptr(),
            ..args
        };
        let batched = unsafe {
            if drafts.is_empty() {
                self.ops.try_sample_logits_rows(
                    &self.stream,
                    row_args,
                    tokens.len() as u32,
                    workspace.bytes(),
                    DRAW_SEED_STRIDE,
                )?
            } else {
                self.ops.try_verify_sparse_logits_rows(
                    &self.stream,
                    row_args,
                    drafts,
                    workspace.bytes(),
                    DRAW_SEED_STRIDE,
                )?
            }
        };
        if !batched {
            for row in 0..tokens.len() {
                let args = SampleArgs {
                    logits: args.logits.offset(row * vocab as usize * 2),
                    out_token: args.out_token.offset(row * 4),
                    seed: sampling_seed(params, first_draw.wrapping_add(row as u64)),
                    ..args
                };
                unsafe {
                    if let Some(q) = drafts.get(row) {
                        self.ops.verify_sparse_logits(&self.stream, args, q)?;
                    } else {
                        self.ops.sample_logits(&self.stream, args)?;
                    }
                }
            }
        }
        let mut bytes = vec![0; tokens.len() * 4];
        self.scratch
            .sampled_token
            .read_to_host_on_stream(&mut bytes, &self.stream)?;
        self.flush_tiered_expert_log(true)?;
        let mut draws: Vec<_> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let accepted = proposals
            .iter()
            .zip(&draws)
            .take_while(|(a, b)| a == b)
            .count();
        draws.truncate(accepted + 1);
        self.commit_speculative_prefix(
            id,
            accepted,
            base_pos + draws.len(),
            accepted < proposals.len(),
        )?;
        self.slot_draw_counters[slot] =
            self.slot_draw_counters[slot].wrapping_add(draws.len() as u64);
        Ok((accepted, draws))
    }
}
