//! Online Suffix Automaton (SAM) draft source (`SamDraftSource`, Stage 2a).
//!
//! Indexes each active sequence's full token history (prompt + multi-turn context +
//! generated tokens) in O(1) amortized time per token with zero VRAM overhead,
//! finding the longest exact suffix match of arbitrary length and its most recent
//! continuation. Replaces the narrow fixed-length n-gram scan behind `DraftSource`.

use std::collections::HashMap;

use super::sources::{DraftContext, DraftSource, DraftToken};
use crate::error::Result;
use crate::scheduler::SequenceId;

const MAX_QUERY_WINDOW: usize = 64;
const MAX_POS_PROPAGATION: usize = 16;

#[derive(Clone, Debug)]
struct SamState {
    len: usize,
    link: i32,
    /// Earliest end index (never overwritten, guarantees fallback if `last_pos` hits the tail).
    first_pos: usize,
    /// Most recent end index in `SequenceSam::tokens` for this equivalence class.
    last_pos: usize,
    /// Outgoing transitions `(token_id, next_state)`. Average out-degree in a
    /// suffix automaton is < 1.5, so a compact linear vec beats a per-state map.
    edges: Vec<(u32, u32)>,
}

impl SamState {
    fn new(len: usize, link: i32, pos: usize) -> Self {
        Self {
            len,
            link,
            first_pos: pos,
            last_pos: pos,
            edges: Vec::new(),
        }
    }

    #[inline]
    fn get(&self, token: u32) -> Option<usize> {
        self.edges
            .iter()
            .find_map(|&(t, s)| (t == token).then_some(s as usize))
    }

    #[inline]
    fn set(&mut self, token: u32, next: usize) {
        let next_u32 = next as u32;
        for (t, s) in &mut self.edges {
            if *t == token {
                *s = next_u32;
                return;
            }
        }
        self.edges.push((token, next_u32));
    }
}

struct SequenceSam {
    states: Vec<SamState>,
    last_state: usize,
    tokens: Vec<u32>,
}

impl SequenceSam {
    fn new() -> Self {
        Self {
            states: vec![SamState::new(0, -1, 0)],
            last_state: 0,
            tokens: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.states.clear();
        self.states.push(SamState::new(0, -1, 0));
        self.last_state = 0;
        self.tokens.clear();
    }

    fn extend(&mut self, token: u32) {
        let pos = self.tokens.len();
        self.tokens.push(token);

        let cur = self.states.len();
        self.states
            .push(SamState::new(self.states[self.last_state].len + 1, 0, pos));

        let mut p = self.last_state as i32;
        while p != -1 && self.states[p as usize].get(token).is_none() {
            self.states[p as usize].set(token, cur);
            p = self.states[p as usize].link;
        }

        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let p_idx = p as usize;
            let q = self.states[p_idx].get(token).expect("edge checked above");
            if self.states[p_idx].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[p_idx].len + 1;
                self.states.push(cloned);
                while p != -1 && self.states[p as usize].get(token) == Some(q) {
                    self.states[p as usize].set(token, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last_state = cur;

        // Propagate the most recent end position up a bounded number of suffix links
        // so longer recurring phrases favor their latest occurrence in chat/code.
        let mut link = self.states[cur].link;
        let mut hops = 0usize;
        while link > 0 && hops < MAX_POS_PROPAGATION {
            self.states[link as usize].last_pos = pos;
            link = self.states[link as usize].link;
            hops += 1;
        }
    }

    /// Synchronizes the automaton with `prefix` (all committed tokens strictly
    /// before `last_token`). Handles incremental appends in O(new tokens) and
    /// cleanly rebuilds if a prefix restore or rollback shortened/changed history.
    fn sync_prefix(&mut self, prefix: &[u32]) {
        if self.tokens.len() <= prefix.len()
            && self.tokens.as_slice() == &prefix[..self.tokens.len()]
        {
            for &tok in &prefix[self.tokens.len()..] {
                self.extend(tok);
            }
            return;
        }
        self.reset();
        self.states.reserve(prefix.len().saturating_mul(2));
        self.tokens.reserve(prefix.len());
        for &tok in prefix {
            self.extend(tok);
        }
    }

    /// Finds the longest suffix of `query` (ending with `last_token`) that appeared
    /// earlier in `self.tokens`, returning `(match_len, continuation_tokens)`.
    fn match_suffix(&self, query: &[u32], depth: usize) -> (usize, Vec<u32>) {
        if self.tokens.is_empty() || query.is_empty() || depth == 0 {
            return (0, Vec::new());
        }
        let mut state = 0usize;
        let mut matched = 0usize;
        for &tok in query {
            while state != 0 && self.states[state].get(tok).is_none() {
                state = self.states[state].link as usize;
                matched = self.states[state].len;
            }
            if let Some(next) = self.states[state].get(tok) {
                state = next;
                matched += 1;
            } else {
                state = 0;
                matched = 0;
            }
        }
        if matched == 0 {
            return (0, Vec::new());
        }
        let st = &self.states[state];
        let mut cont_start = st.last_pos + 1;
        if cont_start >= self.tokens.len() && st.first_pos + 1 < self.tokens.len() {
            cont_start = st.first_pos + 1;
        }
        if cont_start >= self.tokens.len() {
            return (0, Vec::new());
        }
        let cont_end = (cont_start + depth).min(self.tokens.len());
        (matched, self.tokens[cont_start..cont_end].to_vec())
    }
}

/// Suffix-Automaton speculative draft source (O(1) incremental indexing, zero VRAM).
pub struct SamDraftSource {
    sequences: HashMap<SequenceId, SequenceSam>,
    min_match: usize,
}

impl Default for SamDraftSource {
    fn default() -> Self {
        Self::new(3)
    }
}

impl SamDraftSource {
    pub fn new(min_match: usize) -> Self {
        Self {
            sequences: HashMap::new(),
            min_match: min_match.max(1),
        }
    }

    /// Queries the sequence's suffix automaton for `(match_len, continuation)`.
    pub fn query(&mut self, ctx: &DraftContext<'_>, depth: usize) -> (usize, Vec<DraftToken>) {
        if depth == 0 {
            return (0, Vec::new());
        }
        let Some(history) = ctx.runtime.token_history(ctx.seq_id) else {
            return (0, Vec::new());
        };
        if history.len() < self.min_match {
            return (0, Vec::new());
        }
        let vocab = ctx.runtime.vocab_size();
        let sam = self
            .sequences
            .entry(ctx.seq_id)
            .or_insert_with(SequenceSam::new);
        // Index `history` (strictly before `last_token`) so any match in `sam` is
        // guaranteed to have at least one earlier occurrence before the current tail.
        sam.sync_prefix(history);

        let prefix_tail = history.len().saturating_sub(MAX_QUERY_WINDOW - 1);
        let mut query = Vec::with_capacity(history.len() - prefix_tail + 1);
        query.extend_from_slice(&history[prefix_tail..]);
        query.push(ctx.last_token);

        let (matched, cont) = sam.match_suffix(&query, depth);
        if matched < self.min_match || cont.is_empty() {
            return (0, Vec::new());
        }
        let tokens = cont
            .into_iter()
            .take_while(|&tok| tok < vocab)
            .map(|token| DraftToken { token, probs: None })
            .collect();
        (matched, tokens)
    }
}

impl DraftSource for SamDraftSource {
    fn name(&self) -> &'static str {
        "sam"
    }

    fn draft(&mut self, ctx: &mut DraftContext<'_>, depth: usize) -> Result<Vec<DraftToken>> {
        let (_matched, tokens) = self.query(ctx, depth);
        Ok(tokens)
    }

    fn on_prefill(&mut self, id: SequenceId, tokens: &[u32]) -> Result<()> {
        let sam = self.sequences.entry(id).or_insert_with(SequenceSam::new);
        for &tok in tokens {
            sam.extend(tok);
        }
        Ok(())
    }

    fn on_release(&mut self, id: SequenceId) {
        self.sequences.remove(&id);
    }
}
