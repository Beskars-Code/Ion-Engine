//! The `DecodeStrategy` seam: how one engine step turns a scheduled batch into
//! tokens. Standard decode emits one token per sequence per step; speculative
//! MTP decode (M5) drafts several and verifies them in one pass, plugging in
//! through [`strategy_for`] without touching the scheduler or server.

use std::collections::HashMap;

use crate::cache::{KvBlockId, PrefixHit, StateSnapshotId};
use crate::error::{EngineError, Result};
use crate::plan::ExecutionPlan;
use crate::runtime::{ExpertCacheStats, Qwen4Runtime};
use crate::scheduler::{GenerationRequest, SamplingParams, ScheduledBatch, SequenceId};
use crate::speculative::{
    HybridDraftSource, SmallDraftModelSource, SpeculativeMtpDecode, SpeculativeStats,
};

/// Tokens accepted this step, per sequence. Speculative strategies may accept
/// several per sequence.
#[derive(Clone, Debug, Default)]
pub struct StepOutput {
    pub tokens: Vec<(SequenceId, Vec<u32>)>,
}

pub trait DecodeStrategy {
    fn name(&self) -> &'static str;
    /// Most tokens one sequence can gain in a single step.
    fn max_tokens_per_step(&self) -> u32;
    fn register_sequence(&mut self, request: GenerationRequest) -> Result<()>;
    /// Registers a sequence and restores its GPU hybrid state from a cached
    /// prefix snapshot when `prefix` is `Some`.
    fn register_sequence_with_prefix(
        &mut self,
        request: GenerationRequest,
        prefix: Option<&PrefixHit>,
    ) -> Result<()> {
        let _ = prefix;
        self.register_sequence(request)
    }
    /// Captures the current hybrid GPU state of `id` into `snapshot` so later
    /// requests sharing the same prefix skip prefill.
    fn save_prefix_snapshot(&mut self, id: SequenceId, snapshot: StateSnapshotId) -> Result<()> {
        let _ = (id, snapshot);
        Ok(())
    }
    /// Uploads the physical paged KV block table for `id` into GPU memory (F21).
    fn set_sequence_kv_blocks(&mut self, id: SequenceId, blocks: &[KvBlockId]) -> Result<()> {
        let _ = (id, blocks);
        Ok(())
    }
    /// Copies the partial tail KV page for an exact end-of-turn prefix hit.
    fn copy_kv_tail_page(
        &mut self,
        src: KvBlockId,
        dst: KvBlockId,
        rem_tokens: usize,
    ) -> Result<()> {
        let _ = (src, dst, rem_tokens);
        Ok(())
    }
    /// Exact token history currently committed in GPU state for `id`.
    fn committed_tokens(&self, id: SequenceId) -> Option<&[u32]> {
        let _ = id;
        None
    }
    fn total_kv_blocks(&self) -> usize {
        0
    }
    fn max_snapshots(&self) -> usize {
        0
    }
    fn max_batch(&self) -> usize {
        1
    }
    fn release_sequence(&mut self, id: SequenceId);
    fn step(&mut self, batch: &ScheduledBatch) -> Result<StepOutput>;
    fn vram_used_bytes(&self) -> usize;
    fn host_pinned_bytes(&self) -> usize;
    fn decode_step_bytes(&self, seq_len: u32) -> u64;
    fn decode_step_dense_bytes(&self) -> u64 {
        0
    }
    fn decode_step_modeled_expert_bytes(&self) -> u64 {
        0
    }
    fn decode_step_state_bytes(&self, seq_len: u32) -> u64 {
        self.decode_step_bytes(seq_len)
    }
    fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        None
    }
    fn reset_expert_cache_stats(&mut self) {}
    fn speculative_stats(&self) -> Option<SpeculativeStats> {
        None
    }
    fn reset_speculative_stats(&mut self) {}
}

struct ActiveSequence {
    prompt: Vec<u32>,
    prefilled: usize,
    sampling: SamplingParams,
    last_token: Option<u32>,
}

/// One token per sequence per step, replaying a captured CUDA Graph for
/// batch-1 steady-state decode and running batched multi-sequence decode when
/// multiple sequences are active concurrently.
pub struct StandardGraphDecode {
    buckets: Vec<u32>,
    runtime: Qwen4Runtime,
    sequences: HashMap<SequenceId, ActiveSequence>,
}

impl StandardGraphDecode {
    pub fn new(plan: &ExecutionPlan, runtime: Qwen4Runtime) -> Self {
        Self {
            buckets: plan.graph_buckets.clone(),
            runtime,
            sequences: HashMap::new(),
        }
    }

    /// The captured graph size a batch of `sequences` pads up to.
    pub fn bucket_for(&self, sequences: usize) -> Option<u32> {
        self.buckets
            .iter()
            .copied()
            .find(|&bucket| bucket as usize >= sequences)
    }
}

impl DecodeStrategy for StandardGraphDecode {
    fn name(&self) -> &'static str {
        "standard-graph"
    }

    fn max_tokens_per_step(&self) -> u32 {
        1
    }

    fn register_sequence(&mut self, request: GenerationRequest) -> Result<()> {
        self.register_sequence_with_prefix(request, None)
    }

    fn register_sequence_with_prefix(
        &mut self,
        request: GenerationRequest,
        prefix: Option<&PrefixHit>,
    ) -> Result<()> {
        let id = request.id;
        self.runtime.allocate_sequence(id)?;
        let prefilled = if let Some(hit) = prefix {
            self.runtime
                .restore_prefix_snapshot(id, hit.snapshot, hit.tokens)?;
            hit.tokens
        } else {
            0
        };
        self.sequences.insert(
            id,
            ActiveSequence {
                prompt: request.prompt,
                prefilled,
                sampling: request.sampling,
                last_token: None,
            },
        );
        Ok(())
    }

    fn save_prefix_snapshot(&mut self, id: SequenceId, snapshot: StateSnapshotId) -> Result<()> {
        self.runtime.save_prefix_snapshot(id, snapshot)
    }

    fn set_sequence_kv_blocks(&mut self, id: SequenceId, blocks: &[KvBlockId]) -> Result<()> {
        self.runtime.set_sequence_kv_blocks(id, blocks)
    }

    fn copy_kv_tail_page(
        &mut self,
        src: KvBlockId,
        dst: KvBlockId,
        rem_tokens: usize,
    ) -> Result<()> {
        self.runtime.copy_kv_tail_page(src, dst, rem_tokens)
    }

    fn committed_tokens(&self, id: SequenceId) -> Option<&[u32]> {
        self.runtime.committed_tokens(id)
    }

    fn total_kv_blocks(&self) -> usize {
        self.runtime.total_kv_blocks()
    }

    fn max_snapshots(&self) -> usize {
        self.runtime.max_snapshots()
    }

    fn max_batch(&self) -> usize {
        self.runtime.max_batch()
    }

    fn release_sequence(&mut self, id: SequenceId) {
        self.sequences.remove(&id);
        self.runtime.release_sequence(id);
    }

    fn step(&mut self, batch: &ScheduledBatch) -> Result<StepOutput> {
        let mut tokens = Vec::new();
        for chunk in &batch.prefill {
            let seq = self
                .sequences
                .get_mut(&chunk.id)
                .ok_or(EngineError::InvalidSequence(chunk.id.0))?;
            let start = chunk.tokens.start;
            let end = chunk.tokens.end;
            if start != seq.prefilled || start >= end || end > seq.prompt.len() {
                return Err(EngineError::InvalidPrefillRange {
                    start,
                    end,
                    expected_start: seq.prefilled,
                    prompt_len: seq.prompt.len(),
                });
            }
            let slice = &seq.prompt[start..end];
            if end == seq.prompt.len() {
                let next = self
                    .runtime
                    .prefill_and_sample_seq(chunk.id, slice, &seq.sampling)?;
                seq.prefilled = end;
                seq.last_token = Some(next);
                tokens.push((chunk.id, vec![next]));
            } else {
                self.runtime.forward_prefill_state_seq(chunk.id, slice)?;
                seq.prefilled = end;
            }
        }

        if !batch.decode.is_empty() {
            let mut decode_reqs = Vec::with_capacity(batch.decode.len());
            for &id in &batch.decode {
                let seq = self
                    .sequences
                    .get(&id)
                    .ok_or(EngineError::InvalidSequence(id.0))?;
                let prev = seq.last_token.ok_or(EngineError::InvalidSequence(id.0))?;
                decode_reqs.push((id, prev, seq.sampling.clone()));
            }
            let emitted = self.runtime.decode_batch(&decode_reqs)?;
            for (id, next) in emitted {
                if let Some(seq) = self.sequences.get_mut(&id) {
                    seq.last_token = Some(next);
                }
                tokens.push((id, vec![next]));
            }
        }

        Ok(StepOutput { tokens })
    }

    fn vram_used_bytes(&self) -> usize {
        self.runtime.vram_used_bytes()
    }

    fn host_pinned_bytes(&self) -> usize {
        self.runtime.host_pinned_bytes()
    }

    fn decode_step_bytes(&self, seq_len: u32) -> u64 {
        self.runtime.decode_step_bytes(seq_len)
    }

    fn decode_step_dense_bytes(&self) -> u64 {
        self.runtime.decode_step_dense_bytes()
    }

    fn decode_step_modeled_expert_bytes(&self) -> u64 {
        self.runtime.decode_step_modeled_expert_bytes()
    }

    fn decode_step_state_bytes(&self, seq_len: u32) -> u64 {
        self.runtime.decode_step_state_bytes(seq_len)
    }

    fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.runtime.expert_cache_stats()
    }

    fn reset_expert_cache_stats(&mut self) {
        self.runtime.reset_expert_cache_stats();
    }
}

/// Picks the strategy the plan calls for (`SpeculativeMtpDecode` when
/// `plan.speculation_depth > 0`, otherwise `StandardGraphDecode`).
pub fn strategy_for(plan: &ExecutionPlan, runtime: Qwen4Runtime) -> Box<dyn DecodeStrategy> {
    if plan.speculation_depth > 0 {
        Box::new(SpeculativeMtpDecode::with_default_source(plan, runtime))
    } else {
        Box::new(StandardGraphDecode::new(plan, runtime))
    }
}

/// Picks the strategy with an optional auxiliary smaller draft model for
/// speculative decoding (M5).
pub fn strategy_for_with_draft(
    plan: &ExecutionPlan,
    runtime: Qwen4Runtime,
    draft_runtime: Option<Qwen4Runtime>,
) -> Box<dyn DecodeStrategy> {
    if plan.speculation_depth > 0 {
        let small = draft_runtime.map(SmallDraftModelSource::new);
        Box::new(SpeculativeMtpDecode::new(
            plan,
            runtime,
            Box::new(HybridDraftSource::new(small)),
        ))
    } else {
        Box::new(StandardGraphDecode::new(plan, runtime))
    }
}
