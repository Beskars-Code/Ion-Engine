use std::collections::HashMap;

use ion_engine::{HybridCacheManager, KV_PAGE_TOKENS, ScheduledBatch, SequenceId, SnapshotKind};

use super::engine::WorkerState;
use super::stream::LiveJob;

mod disk;
pub(super) use disk::DiskPrefixCache;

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
        if let Ok(snap) = state.cache.snapshot(SnapshotKind::Turn) {
            let tokens = if state.strategy.save_prefix_snapshot(id, snap).is_ok() {
                state.strategy.committed_tokens(id).unwrap_or_default()
            } else {
                &[]
            };
            state
                .cache
                .register_prefix_snapshot(id, tokens, snap, SnapshotKind::Turn);
        }
    }
}

pub(super) fn snapshot_prefill_boundaries(
    state: &mut WorkerState,
    live_jobs: &HashMap<SequenceId, LiveJob>,
    batch: &ScheduledBatch,
) {
    for chunk in &batch.prefill {
        let Some(job) = live_jobs.get(&chunk.id) else {
            continue;
        };
        let end = chunk.tokens.end;
        if job.is_disconnected()
            || !is_prefill_checkpoint(chunk.tokens.start, end, job.prompt_tokens.len())
        {
            continue;
        }
        if state
            .cache
            .contains_prefix_snapshot(&job.prompt_tokens[..end])
        {
            continue;
        }
        if let Ok(snap) = state.cache.snapshot(SnapshotKind::Rewind) {
            let tokens = if state.strategy.save_prefix_snapshot(chunk.id, snap).is_ok() {
                &job.prompt_tokens[..end]
            } else {
                &[]
            };
            state
                .cache
                .register_prefix_snapshot(chunk.id, tokens, snap, SnapshotKind::Rewind);
        }
    }
}

fn is_prefill_checkpoint(start: usize, end: usize, prompt_len: usize) -> bool {
    if end == 0 || end % KV_PAGE_TOKENS != 0 || end >= prompt_len {
        return false;
    }
    let last_page = (prompt_len - 1) / KV_PAGE_TOKENS * KV_PAGE_TOKENS;
    let exponent = 10 + 3 * (end.ilog2().saturating_sub(10) / 3);
    let checkpoint = 1 << exponent;
    end == last_page || (start < checkpoint && end >= checkpoint)
}
