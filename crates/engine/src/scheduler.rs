use std::collections::{BTreeMap, VecDeque};
use std::ops::Bound::{Excluded, Unbounded};
use std::ops::Range;
use std::sync::Arc;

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
    pub logit_options: Option<Arc<LogitOptions>>,
}

#[derive(Clone, Debug)]
pub struct LogitOptions {
    pub logit_bias: BTreeMap<u32, f32>,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl LogitOptions {
    pub fn has_history_penalties(&self) -> bool {
        self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: None,
            logit_options: None,
        }
    }

    pub fn has_logit_adjustments(&self) -> bool {
        self.logit_options
            .as_ref()
            .is_some_and(|options| !options.logit_bias.is_empty() || options.min_p > 0.0)
    }

    pub fn requires_native_decode(&self) -> bool {
        self.logit_options
            .as_ref()
            .is_some_and(|options| options.has_history_penalties())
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

#[derive(Clone, Debug)]
pub struct PrefillChunk {
    pub id: SequenceId,
    pub tokens: Range<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct ScheduledBatch {
    pub prefill: Vec<PrefillChunk>,
    pub decode: Vec<SequenceId>,
}

#[derive(Clone, Debug)]
pub struct AdmittedSequence {
    pub request: GenerationRequest,
    pub prefix_hit: Option<PrefixHit>,
}

pub trait Scheduler {
    fn submit(&mut self, request: GenerationRequest) -> Result<()>;
    fn next_batch(&mut self, cache: &mut dyn HybridCacheManager) -> Option<ScheduledBatch>;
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

impl ActiveSequence {
    fn take_prefill_chunk(&mut self, id: SequenceId, budget: usize) -> PrefillChunk {
        let avail = budget.max(KV_PAGE_TOKENS);
        let remaining = self.prompt_len - self.prefilled;
        let last_page_boundary = ((self.prompt_len - 1) / KV_PAGE_TOKENS) * KV_PAGE_TOKENS;
        let take = if self.prefilled < last_page_boundary {
            let to_boundary = last_page_boundary - self.prefilled;
            let snapped_avail = (avail / KV_PAGE_TOKENS) * KV_PAGE_TOKENS;
            to_boundary.min(snapped_avail)
        } else {
            remaining
        };
        let start = self.prefilled;
        self.prefilled += take;
        PrefillChunk {
            id,
            tokens: start..self.prefilled,
        }
    }
}

pub struct ContinuousScheduler {
    max_batch: usize,
    chunk_token_budget: usize,
    single_sequence_chunk_budget: usize,
    interleave_steps: bool,
    last_scheduled: Option<SequenceId>,
    waiting: VecDeque<GenerationRequest>,
    active: BTreeMap<SequenceId, ActiveSequence>,
    newly_admitted: Vec<AdmittedSequence>,
    recently_finished: Vec<SequenceId>,
}

impl ContinuousScheduler {
    pub fn new(max_batch: u32, chunk_token_budget: usize) -> Self {
        let chunk_token_budget = chunk_token_budget.max(KV_PAGE_TOKENS);
        Self {
            max_batch: max_batch.max(1) as usize,
            chunk_token_budget,
            single_sequence_chunk_budget: chunk_token_budget,
            interleave_steps: false,
            last_scheduled: None,
            waiting: VecDeque::new(),
            active: BTreeMap::new(),
            newly_admitted: Vec::new(),
            recently_finished: Vec::new(),
        }
    }

    pub fn with_single_sequence_chunk_budget(mut self, budget: usize) -> Self {
        self.single_sequence_chunk_budget = budget.max(KV_PAGE_TOKENS);
        self
    }

    pub fn with_interleaved_steps(mut self, enabled: bool) -> Self {
        self.interleave_steps = enabled;
        self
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

    pub fn take_admitted(&mut self) -> Vec<AdmittedSequence> {
        std::mem::take(&mut self.newly_admitted)
    }

    pub fn take_finished(&mut self) -> Vec<SequenceId> {
        std::mem::take(&mut self.recently_finished)
    }

    pub fn admit_waiting(&mut self, cache: &mut dyn HybridCacheManager) -> Vec<AdmittedSequence> {
        while self.active.len() < self.max_batch {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let prefix_hit = if front.sampling.requires_native_decode() {
                None
            } else {
                cache.lookup_prefix(&front.prompt)
            };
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

    pub fn schedule_active(&mut self) -> Option<ScheduledBatch> {
        if self.active.is_empty() {
            return None;
        }
        if self.interleave_steps && self.active.len() > 1 {
            let after_last = self
                .last_scheduled
                .and_then(|last| self.active.range((Excluded(last), Unbounded)).next());
            let (&id, _) = after_last.or_else(|| self.active.first_key_value())?;
            let seq = self.active.get_mut(&id).expect("active sequence selected");
            self.last_scheduled = Some(id);
            let mut batch = ScheduledBatch::default();
            if seq.prefilled >= seq.prompt_len {
                batch.decode.push(id);
            } else {
                batch
                    .prefill
                    .push(seq.take_prefill_chunk(id, self.chunk_token_budget));
            }
            return Some(batch);
        }

        let mut batch = ScheduledBatch::default();
        let mut budget = if self.active.len() == 1 {
            self.single_sequence_chunk_budget
        } else {
            self.chunk_token_budget
        };

        for (&id, seq) in &self.active {
            if seq.prefilled >= seq.prompt_len {
                batch.decode.push(id);
                budget = budget.saturating_sub(1);
            }
        }

        for (&id, seq) in &mut self.active {
            if seq.prefilled >= seq.prompt_len {
                continue;
            }
            if budget == 0 && !batch.decode.is_empty() {
                break;
            }
            let chunk = seq.take_prefill_chunk(id, budget);
            budget = budget.saturating_sub(chunk.tokens.len());
            batch.prefill.push(chunk);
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
