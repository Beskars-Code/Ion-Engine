//! Continuous-batching scheduler (`Scheduler` + concrete `ContinuousScheduler`, M4).
//!
//! Each engine step the scheduler admits new requests, reuses cached hybrid
//! prefixes through [`HybridCacheManager`], splits long prompts into chunked
//! prefills bounded by `chunk_token_budget`, and keeps active decode sequences
//! moving in the same [`ScheduledBatch`].

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;

use crate::cache::{HybridCacheManager, KV_PAGE_TOKENS, PrefixHit};
use crate::decode::StepOutput;
use crate::error::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SequenceId(pub u64);

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerationRequest {
    pub id: SequenceId,
    pub prompt: Vec<u32>,
    pub max_new_tokens: u32,
    pub sampling: SamplingParams,
    pub stop_tokens: Vec<u32>,
}

/// A slice of one prompt to prefill this step.
#[derive(Clone, Debug)]
pub struct PrefillChunk {
    pub id: SequenceId,
    /// Prompt token range to process now.
    pub tokens: Range<usize>,
}

/// Work for one engine step: prefill chunks and decoding sequences together.
#[derive(Clone, Debug, Default)]
pub struct ScheduledBatch {
    pub prefill: Vec<PrefillChunk>,
    pub decode: Vec<SequenceId>,
}

/// Admitted request along with any matched hybrid prefix hit so the runtime can
/// restore the snapshot before prefilling the remainder.
#[derive(Clone, Debug)]
pub struct AdmittedSequence {
    pub request: GenerationRequest,
    pub prefix_hit: Option<PrefixHit>,
}

pub trait Scheduler {
    fn submit(&mut self, request: GenerationRequest) -> Result<()>;
    /// The next step's batch, or `None` when idle. Reuses cached prefixes and
    /// allocates cache space through `cache` before returning.
    fn next_batch(&mut self, cache: &mut dyn HybridCacheManager) -> Option<ScheduledBatch>;
    /// Records accepted tokens; finished sequences release their cache.
    fn complete(&mut self, output: &StepOutput, cache: &mut dyn HybridCacheManager);
    fn cancel(&mut self, id: SequenceId, cache: &mut dyn HybridCacheManager);
}

struct ActiveSequence {
    prompt_len: usize,
    prefilled: usize,
    generated: u32,
    max_new_tokens: u32,
    stop_tokens: Vec<u32>,
}

/// Continuous-batching scheduler mixing chunked prefill with active decode
/// sequences under a per-step token budget.
pub struct ContinuousScheduler {
    max_batch: usize,
    chunk_token_budget: usize,
    waiting: VecDeque<GenerationRequest>,
    active: BTreeMap<SequenceId, ActiveSequence>,
    newly_admitted: Vec<AdmittedSequence>,
    recently_finished: Vec<SequenceId>,
}

impl ContinuousScheduler {
    pub fn new(max_batch: u32, chunk_token_budget: usize) -> Self {
        Self {
            max_batch: max_batch.max(1) as usize,
            chunk_token_budget: chunk_token_budget.max(KV_PAGE_TOKENS),
            waiting: VecDeque::new(),
            active: BTreeMap::new(),
            newly_admitted: Vec::new(),
            recently_finished: Vec::new(),
        }
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    pub fn is_idle(&self) -> bool {
        self.active.is_empty() && self.waiting.is_empty()
    }

    /// Drains sequences admitted during the last `next_batch` call so the runtime
    /// can register them and restore any matched prefix snapshot.
    pub fn take_admitted(&mut self) -> Vec<AdmittedSequence> {
        std::mem::take(&mut self.newly_admitted)
    }

    /// Drains sequences finished during the last `complete` call.
    pub fn take_finished(&mut self) -> Vec<SequenceId> {
        std::mem::take(&mut self.recently_finished)
    }

    /// Admits waiting requests up to `max_batch` while KV blocks allow,
    /// returning newly admitted sequences BEFORE any prefill cursor advances (F10).
    pub fn admit_waiting(&mut self, cache: &mut dyn HybridCacheManager) -> Vec<AdmittedSequence> {
        while self.active.len() < self.max_batch {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let prefix_hit = cache.lookup_prefix(&front.prompt);
            let total_needed = front.prompt.len() + front.max_new_tokens as usize;
            if cache
                .reserve(front.id, total_needed, prefix_hit.as_ref())
                .is_err()
            {
                break;
            }
            let req = self.waiting.pop_front().expect("checked front");
            let prefilled = prefix_hit.as_ref().map_or(0, |hit| hit.tokens);
            self.active.insert(
                req.id,
                ActiveSequence {
                    prompt_len: req.prompt.len(),
                    prefilled,
                    generated: 0,
                    max_new_tokens: req.max_new_tokens,
                    stop_tokens: req.stop_tokens.clone(),
                },
            );
            self.newly_admitted.push(AdmittedSequence {
                request: req,
                prefix_hit,
            });
        }
        std::mem::take(&mut self.newly_admitted)
    }

    /// Builds the next step's batch from already-admitted active sequences.
    pub fn schedule_active(&mut self) -> Option<ScheduledBatch> {
        if self.active.is_empty() {
            return None;
        }

        let mut batch = ScheduledBatch::default();
        let mut budget = self.chunk_token_budget;

        // Prioritize all active decoding sequences so chunked prefill never stalls decode.
        for (&id, seq) in &self.active {
            if seq.prefilled >= seq.prompt_len {
                batch.decode.push(id);
                budget = budget.saturating_sub(1);
            }
        }

        // Fill remaining token budget with chunked prefill slices aligned to KV page boundaries.
        for (&id, seq) in &mut self.active {
            if seq.prefilled >= seq.prompt_len {
                continue;
            }
            if budget == 0 && !batch.decode.is_empty() {
                break;
            }
            let avail = budget.max(KV_PAGE_TOKENS);
            let rem = seq.prompt_len - seq.prefilled;
            let last_page_boundary = ((seq.prompt_len - 1) / KV_PAGE_TOKENS) * KV_PAGE_TOKENS;
            let take = if seq.prefilled < last_page_boundary {
                let to_boundary = last_page_boundary - seq.prefilled;
                let snapped_avail = ((avail / KV_PAGE_TOKENS) * KV_PAGE_TOKENS).max(KV_PAGE_TOKENS);
                to_boundary.min(snapped_avail)
            } else if rem <= avail {
                rem
            } else {
                let snapped = (avail / KV_PAGE_TOKENS) * KV_PAGE_TOKENS;
                snapped.max(1).min(rem)
            };
            let start = seq.prefilled;
            let end = start + take;
            seq.prefilled = end;
            batch.prefill.push(PrefillChunk {
                id,
                tokens: start..end,
            });
            budget = budget.saturating_sub(take);
            if budget == 0 {
                break;
            }
        }

        if batch.prefill.is_empty() && batch.decode.is_empty() {
            None
        } else {
            Some(batch)
        }
    }
}

impl Scheduler for ContinuousScheduler {
    fn submit(&mut self, request: GenerationRequest) -> Result<()> {
        self.waiting.push_back(request);
        Ok(())
    }

    fn next_batch(&mut self, cache: &mut dyn HybridCacheManager) -> Option<ScheduledBatch> {
        let admitted = self.admit_waiting(cache);
        self.newly_admitted.extend(admitted);
        self.schedule_active()
    }

    fn complete(&mut self, output: &StepOutput, cache: &mut dyn HybridCacheManager) {
        for (id, emitted) in &output.tokens {
            let done = if let Some(seq) = self.active.get_mut(id) {
                let mut hit_stop = false;
                for &tok in emitted {
                    if seq.stop_tokens.contains(&tok) {
                        hit_stop = true;
                        break;
                    }
                    seq.generated += 1;
                }
                hit_stop || seq.generated >= seq.max_new_tokens
            } else {
                false
            };
            if done {
                self.active.remove(id);
                cache.release(*id);
                self.recently_finished.push(*id);
            }
        }
    }

    fn cancel(&mut self, id: SequenceId, cache: &mut dyn HybridCacheManager) {
        if let Some(pos) = self.waiting.iter().position(|req| req.id == id) {
            self.waiting.remove(pos);
            return;
        }
        if self.active.remove(&id).is_some() {
            cache.release(id);
        }
    }
}
