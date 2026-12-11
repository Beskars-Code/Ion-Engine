//! Speculative decoding behind [`DecodeStrategy`] (M5): drafts candidate tokens
//! from [`DraftSource`] (native MTP head, prompt n-gram lookup, or a small draft
//! model), verifies them in one batched target pass, and rolls back rejected
//! Gated DeltaNet recurrent states on GPU via `ion_gdn_rollback`.

mod sam;
mod sources;
mod tree;

pub use ion_kernels::ops::SparseProposal;

pub use sam::SamDraftSource;
pub use sources::{
    DraftContext, DraftSource, DraftToken, HybridDraftSource, MtpDraftSource, NgramDraftSource,
    SmallDraftModelSource,
};
pub use tree::{AcceptancePolicy, DraftTree};

use std::collections::HashMap;

use crate::cache::{KvBlockId, PrefixHit, StateSnapshotId};
use crate::decode::{DecodeStrategy, StepOutput};
use crate::error::{EngineError, Result};
use crate::plan::ExecutionPlan;
use crate::runtime::{
    ExpertCacheStats, Qwen4Runtime, filtered_probs, sample_from_probs, uniform_f32,
};
use crate::scheduler::{GenerationRequest, SamplingParams, ScheduledBatch, SequenceId};

/// Speculative decoding telemetry reported by `ion bench` and `DecodeStrategy`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpeculativeStats {
    pub steps: u64,
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub emitted_tokens: u64,
}

/// A draft source can return linear tokens, sparse conditional distributions, a dynamic tree,
/// or a zero-sync fused DFlash2 tree request handled directly on the runtime stream.
pub enum DraftBlock {
    Tokens(Vec<DraftToken>),
    Sparse(Vec<SparseProposal>),
    Tree(DraftTree),
    FusedDflashTree {
        sam_tokens: Vec<u32>,
        tree_temp: f32,
    },
}

impl SpeculativeStats {
    /// Mean accepted draft tokens per verification step (excluding the guaranteed bonus/correction token).
    pub fn mean_accepted_per_step(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.steps as f64
        }
    }

    /// Mean total tokens emitted per verification step (`1 + mean_accepted_per_step`).
    pub fn mean_tokens_per_step(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.emitted_tokens as f64 / self.steps as f64
        }
    }

    /// Fraction of drafted tokens accepted by target verification.
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.drafted_tokens as f64
        }
    }
}

struct ActiveSequence {
    prompt: Vec<u32>,
    prefilled: usize,
    max_new_tokens: u32,
    generated: u32,
    sampling: SamplingParams,
    last_token: Option<u32>,
    draw_counter: u64,
}

/// Speculative decode strategy plugging cleanly into [`crate::decode::strategy_for`]
/// whenever `plan.speculation_depth > 0`.
pub struct SpeculativeMtpDecode {
    depth: usize,
    runtime: Qwen4Runtime,
    draft_source: Box<dyn DraftSource>,
    sequences: HashMap<SequenceId, ActiveSequence>,
    stats: SpeculativeStats,
}

impl SpeculativeMtpDecode {
    pub fn new(
        plan: &ExecutionPlan,
        runtime: Qwen4Runtime,
        draft_source: Box<dyn DraftSource>,
    ) -> Self {
        let max_depth = 63usize;
        Self {
            depth: (plan.speculation_depth.max(1) as usize).min(max_depth),
            runtime,
            draft_source,
            sequences: HashMap::new(),
            stats: SpeculativeStats::default(),
        }
    }

    pub fn with_default_source(plan: &ExecutionPlan, runtime: Qwen4Runtime) -> Self {
        Self::new(plan, runtime, Box::new(HybridDraftSource::new(None)))
    }
}

impl DecodeStrategy for SpeculativeMtpDecode {
    fn name(&self) -> &'static str {
        if self.runtime.has_dflash() {
            "speculative-dflash2"
        } else {
            "speculative-mtp"
        }
    }

    fn max_tokens_per_step(&self) -> u32 {
        (self.depth as u32) + 1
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
                max_new_tokens: request.max_new_tokens,
                generated: 0,
                sampling: request.sampling,
                last_token: None,
                draw_counter: 0,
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
        self.draft_source.on_release(id);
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
                self.draft_source.on_prefill(chunk.id, slice)?;
                seq.prefilled = end;
                seq.last_token = Some(next);
                seq.generated += 1;
                tokens.push((chunk.id, vec![next]));
            } else {
                self.runtime.forward_prefill_state_seq(chunk.id, slice)?;
                self.draft_source.on_prefill(chunk.id, slice)?;
                seq.prefilled = end;
            }
        }

        if batch.decode.is_empty() {
            return Ok(StepOutput { tokens });
        }

        // Concurrent multi-sequence decode batches are already compute-rich; use batched decode.
        if batch.decode.len() > 1 {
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
                    seq.generated += 1;
                }
                tokens.push((id, vec![next]));
            }
            return Ok(StepOutput { tokens });
        }

        // Single-sequence speculative decode step: draft -> batched verify -> exact accept/rollback.
        let id = batch.decode[0];
        let (last_token, sampling, draft_cap) = {
            let seq = self
                .sequences
                .get(&id)
                .ok_or(EngineError::InvalidSequence(id.0))?;
            let prev = seq.last_token.ok_or(EngineError::InvalidSequence(id.0))?;
            let remaining_gen = seq.max_new_tokens.saturating_sub(seq.generated) as usize;
            let hist_len = self.runtime.token_history(id).map_or(0, <[u32]>::len);
            let max_ctx = self.runtime.max_context();
            let remaining_ctx = max_ctx.saturating_sub(hist_len + 1);
            let cap = self
                .depth
                .min(remaining_gen.saturating_sub(1))
                .min(remaining_ctx);
            (prev, seq.sampling.clone(), cap)
        };

        let drafts = if draft_cap > 0 {
            let mut ctx = DraftContext {
                runtime: &mut self.runtime,
                seq_id: id,
                last_token,
                sampling: &sampling,
            };
            self.draft_source.draft_block(&mut ctx, draft_cap)?
        } else {
            DraftBlock::Tokens(Vec::new())
        };

        if let DraftBlock::FusedDflashTree {
            sam_tokens,
            tree_temp,
        } = drafts
        {
            let (max_depth, committed_tokens, emitted) = self
                .runtime
                .draft_and_verify_dflash_tree(id, last_token, &sam_tokens, tree_temp, &sampling)?;
            let accepted = committed_tokens.len().saturating_sub(1);
            self.draft_source.on_commit(id, &committed_tokens)?;
            if let Some(seq) = self.sequences.get_mut(&id) {
                seq.last_token = emitted.last().copied();
                seq.generated += emitted.len() as u32;
            }
            self.stats.steps += 1;
            self.stats.drafted_tokens += max_depth as u64;
            self.stats.accepted_tokens += accepted as u64;
            self.stats.emitted_tokens += emitted.len() as u64;
            tokens.push((id, emitted));
            return Ok(StepOutput { tokens });
        }

        if let DraftBlock::Tree(tree) = drafts {
            let max_depth = tree.depths.iter().copied().max().unwrap_or(0) as usize;
            let (committed_tokens, emitted) = self.runtime.verify_tree(id, &tree, &sampling)?;
            let accepted = committed_tokens.len().saturating_sub(1);
            self.draft_source.on_commit(id, &committed_tokens)?;
            if let Some(seq) = self.sequences.get_mut(&id) {
                seq.last_token = emitted.last().copied();
                seq.generated += emitted.len() as u32;
            }
            self.stats.steps += 1;
            self.stats.drafted_tokens += max_depth as u64;
            self.stats.accepted_tokens += accepted as u64;
            self.stats.emitted_tokens += emitted.len() as u64;
            tokens.push((id, emitted));
            return Ok(StepOutput { tokens });
        }

        let mut verify_tokens = vec![last_token];
        match &drafts {
            DraftBlock::Tokens(rows) => verify_tokens.extend(rows.iter().map(|d| d.token)),
            DraftBlock::Sparse(rows) => verify_tokens.extend(rows.iter().map(|d| d.token)),
            DraftBlock::Tree(_) | DraftBlock::FusedDflashTree { .. } => {
                unreachable!("handled above")
            }
        }
        let m = verify_tokens.len() - 1;
        if m == 0 {
            // No drafts available or only 1 token left: run a single standard decode step.
            let res = self.runtime.decode_batch(&[(id, last_token, sampling)])?;
            if let Some(&(_, next)) = res.first() {
                if let Some(seq) = self.sequences.get_mut(&id) {
                    seq.last_token = Some(next);
                    seq.generated += 1;
                }
                self.stats.steps += 1;
                self.stats.emitted_tokens += 1;
                tokens.push((id, vec![next]));
            }
            return Ok(StepOutput { tokens });
        }

        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let (accepted, emitted) = match drafts {
            DraftBlock::Tree(_) | DraftBlock::FusedDflashTree { .. } => {
                unreachable!("handled above")
            }
            DraftBlock::Sparse(rows) => self
                .runtime
                .verify_sparse_proposals(id, last_token, &rows, &sampling)?,
            DraftBlock::Tokens(drafts)
                if !greedy
                    && self.runtime.has_dflash()
                    && drafts.iter().all(|d| d.probs.is_none()) =>
            {
                self.runtime
                    .verify_point_proposals(id, &verify_tokens, &sampling)?
            }
            DraftBlock::Tokens(drafts) => {
                let verify = self
                    .runtime
                    .verify_speculative_tokens(id, &verify_tokens, greedy)?;

                let (accepted, emitted) = if greedy {
                    verify_greedy(&drafts, &verify.argmax_tokens)
                } else {
                    let seq = self
                        .sequences
                        .get_mut(&id)
                        .ok_or(EngineError::InvalidSequence(id.0))?;
                    let vocab = self.runtime.vocab_size() as usize;
                    let logits = verify
                        .logits_f32
                        .as_deref()
                        .expect("stochastic verify populates logits_f32");
                    verify_stochastic(&drafts, logits, vocab, &sampling, &mut seq.draw_counter)
                };

                let need_rollback = accepted < m;
                let keep_history_len = verify.base_pos + accepted + 1;
                self.runtime.commit_speculative_prefix(
                    id,
                    accepted,
                    keep_history_len,
                    need_rollback,
                )?;
                (accepted, emitted)
            }
        };
        self.draft_source
            .on_commit(id, &verify_tokens[..=accepted])?;

        if let Some(seq) = self.sequences.get_mut(&id) {
            seq.last_token = emitted.last().copied();
            seq.generated += emitted.len() as u32;
        }
        self.stats.steps += 1;
        self.stats.drafted_tokens += m as u64;
        self.stats.accepted_tokens += accepted as u64;
        self.stats.emitted_tokens += emitted.len() as u64;
        tokens.push((id, emitted));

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

    fn speculative_stats(&self) -> Option<SpeculativeStats> {
        Some(self.stats)
    }

    fn reset_speculative_stats(&mut self) {
        self.stats = SpeculativeStats::default();
    }
}

/// Lossless greedy speculative verification: 100% token-identical to standard
/// greedy autoregressive decode.
fn verify_greedy(drafts: &[DraftToken], target_argmax: &[u32]) -> (usize, Vec<u32>) {
    let m = drafts.len();
    let mut accepted = 0usize;
    let mut emitted = Vec::with_capacity(m + 1);
    for i in 0..m {
        let target_tok = target_argmax[i];
        if target_tok == drafts[i].token {
            emitted.push(target_tok);
            accepted += 1;
        } else {
            emitted.push(target_tok);
            break;
        }
    }
    if accepted == m {
        emitted.push(target_argmax[m]);
    }
    (accepted, emitted)
}

/// Distinct RNG domain tag so verification draws never alias MTP draft draws (F6).
const VERIFY_RNG_DOMAIN: u64 = 0xA076_1D64_78BD_642F;

/// Exact lossless stochastic rejection sampling (Leviathan et al. / Chen et al.):
/// accepts draft `d_i` with probability `min(1, p_target(d_i) / p_draft(d_i))`
/// and draws from the normalized residual `max(0, p_target - p_draft)` on first rejection.
/// When `draft.probs` is `None` (deterministic one-hot proposal `q(d_i) = 1`),
/// rejection zeroes `residual[d_i]` so the emitted distribution equals `p_target` exactly.
fn verify_stochastic(
    drafts: &[DraftToken],
    logits_f32: &[f32],
    vocab: usize,
    sampling: &SamplingParams,
    draw_counter: &mut u64,
) -> (usize, Vec<u32>) {
    let m = drafts.len();
    let mut accepted = 0usize;
    let mut emitted = Vec::with_capacity(m + 1);
    let verify_seed = Some(sampling.seed.unwrap_or(0x9E37_79B9_7F4A_7C15) ^ VERIFY_RNG_DOMAIN);

    for (i, draft) in drafts.iter().enumerate() {
        let row = &logits_f32[i * vocab..(i + 1) * vocab];
        let p_target = filtered_probs(row, sampling);
        let tok_idx = draft.token as usize;
        let p = p_target.get(tok_idx).copied().unwrap_or(0.0);
        let q = match &draft.probs {
            Some(dp) => dp.get(tok_idx).copied().unwrap_or(0.0),
            None => 1.0,
        };
        *draw_counter = draw_counter.wrapping_add(1);
        let u = uniform_f32(verify_seed, *draw_counter);
        let accept_prob = if q <= 0.0 {
            if p > 0.0 { 1.0 } else { 0.0 }
        } else {
            (p / q).min(1.0)
        };
        if u < accept_prob {
            emitted.push(draft.token);
            accepted += 1;
        } else {
            let residual = match &draft.probs {
                Some(dp) => {
                    let mut res: Vec<f32> = p_target
                        .iter()
                        .zip(dp.iter())
                        .map(|(&pt, &pd)| (pt - pd).max(0.0))
                        .collect();
                    let sum: f32 = res.iter().sum();
                    if sum > 0.0 {
                        for r in &mut res {
                            *r /= sum;
                        }
                        res
                    } else {
                        p_target
                    }
                }
                None => {
                    // Deterministic one-hot proposal `q(d_i) = 1`: `max(0, p_target - q)`
                    // zeroes `d_i` and renormalizes the remaining mass (`1 - p_target(d_i)`).
                    let mut res = p_target.clone();
                    if tok_idx < res.len() {
                        res[tok_idx] = 0.0;
                    }
                    let sum: f32 = res.iter().sum();
                    if sum > 0.0 {
                        for r in &mut res {
                            *r /= sum;
                        }
                        res
                    } else {
                        p_target
                    }
                }
            };
            *draw_counter = draw_counter.wrapping_add(1);
            emitted.push(sample_from_probs(&residual, verify_seed, *draw_counter));
            break;
        }
    }

    if accepted == m {
        let row = &logits_f32[m * vocab..(m + 1) * vocab];
        let p_bonus = filtered_probs(row, sampling);
        *draw_counter = draw_counter.wrapping_add(1);
        emitted.push(sample_from_probs(&p_bonus, verify_seed, *draw_counter));
    }
    (accepted, emitted)
}
