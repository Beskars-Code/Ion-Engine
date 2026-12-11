use std::collections::HashMap;

use ion_engine::{HybridCacheManager, KV_PAGE_TOKENS, ScheduledBatch, SequenceId};

use super::engine::WorkerState;
use super::stream::LiveJob;

pub(super) fn snapshot_completed_turns(
    state: &mut WorkerState,
    live_jobs: &HashMap<SequenceId, LiveJob>,
    to_close: &[SequenceId],
) {
    for &id in to_close {
        let Some(job) = live_jobs.get(&id) else {
            continue;
        };
        if job.is_disconnected() {
            continue;
        }
        let Some(committed) = state.strategy.committed_tokens(id) else {
            continue;
        };
        if committed.is_empty() || state.cache.contains_prefix_snapshot(committed) {
            continue;
        }
        if let Ok(snap) = state.cache.snapshot(id) {
            let tokens = if state.strategy.save_prefix_snapshot(id, snap).is_ok() {
                state.strategy.committed_tokens(id).unwrap_or_default()
            } else {
                &[]
            };
            state.cache.register_prefix_snapshot(id, tokens, snap);
        }
    }
}

pub(super) fn snapshot_prefill_boundaries(
    state: &mut WorkerState,
    live_jobs: &HashMap<SequenceId, LiveJob>,
    batch: &ScheduledBatch,
) {
    for chunk in &batch.prefill {
        let end = chunk.tokens.end;
        if end == 0 || end % KV_PAGE_TOKENS != 0 {
            continue;
        }
        let Some(job) = live_jobs.get(&chunk.id) else {
            continue;
        };
        if job.is_disconnected() || end >= job.prompt_tokens.len() {
            continue;
        }
        if state
            .cache
            .contains_prefix_snapshot(&job.prompt_tokens[..end])
        {
            continue;
        }
        if let Ok(snap) = state.cache.snapshot(chunk.id) {
            if state.strategy.save_prefix_snapshot(chunk.id, snap).is_ok() {
                state
                    .cache
                    .register_prefix_snapshot(chunk.id, &job.prompt_tokens[..end], snap);
            } else {
                state.cache.register_prefix_snapshot(chunk.id, &[], snap);
            }
        }
    }
}
