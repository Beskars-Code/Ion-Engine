//! Draft sources for speculative decoding (M5):
//! - [`MtpDraftSource`]: native Qwen4 Multi-Token Prediction GPU head.
//! - [`NgramDraftSource`]: zero-weight prompt + history n-gram suffix lookup.
//! - [`SmallDraftModelSource`]: auxiliary smaller [`Qwen4Runtime`] draft model.
//! - [`HybridDraftSource`]: composes n-gram lookup, optional draft model, and MTP head.

use super::DraftBlock;
use super::sam::SamDraftSource;
use crate::error::Result;
use crate::runtime::Qwen4Runtime;
use crate::scheduler::{SamplingParams, SequenceId};

/// One proposed candidate token from a [`DraftSource`].
#[derive(Clone, Debug)]
pub struct DraftToken {
    pub token: u32,
    /// Full draft probability distribution over `vocab_size` when stochastic
    /// rejection sampling (`temperature > 0`) is active; `None` for greedy.
    pub probs: Option<Vec<f32>>,
}

/// Context passed into [`DraftSource::draft`] for one sequence.
pub struct DraftContext<'a> {
    pub runtime: &'a mut Qwen4Runtime,
    pub seq_id: SequenceId,
    pub last_token: u32,
    pub sampling: &'a SamplingParams,
}

/// Named extension seam for candidate token generators feeding
/// [`super::SpeculativeMtpDecode`].
pub trait DraftSource {
    fn name(&self) -> &'static str;
    fn draft(&mut self, ctx: &mut DraftContext<'_>, depth: usize) -> Result<Vec<DraftToken>>;
    fn draft_block(&mut self, ctx: &mut DraftContext<'_>, depth: usize) -> Result<DraftBlock> {
        self.draft(ctx, depth).map(DraftBlock::Tokens)
    }
    fn on_prefill(&mut self, _id: SequenceId, _tokens: &[u32]) -> Result<()> {
        Ok(())
    }
    fn on_commit(&mut self, _id: SequenceId, _committed_tokens: &[u32]) -> Result<()> {
        Ok(())
    }
    fn on_release(&mut self, _id: SequenceId) {}
}

/// Native Qwen4 Multi-Token Prediction (MTP) head running directly on GPU.
#[derive(Default)]
pub struct MtpDraftSource;

impl DraftSource for MtpDraftSource {
    fn name(&self) -> &'static str {
        "mtp"
    }

    fn draft(&mut self, ctx: &mut DraftContext<'_>, depth: usize) -> Result<Vec<DraftToken>> {
        if depth == 0 || !ctx.runtime.has_mtp_weights() {
            return Ok(Vec::new());
        }
        let raw = ctx
            .runtime
            .draft_mtp_tokens(ctx.seq_id, ctx.last_token, depth, ctx.sampling)?;
        Ok(raw
            .into_iter()
            .map(|(token, probs)| DraftToken { token, probs })
            .collect())
    }
}

/// Prompt + generated-history n-gram suffix lookup (zero extra weights or GPU ops).
pub struct NgramDraftSource {
    max_ngram: usize,
    min_ngram: usize,
}

impl Default for NgramDraftSource {
    fn default() -> Self {
        Self {
            max_ngram: 4,
            min_ngram: 2,
        }
    }
}

impl NgramDraftSource {
    pub fn new(min_ngram: usize, max_ngram: usize) -> Self {
        Self {
            max_ngram: max_ngram.max(1),
            min_ngram: min_ngram.max(1).min(max_ngram.max(1)),
        }
    }
}

impl DraftSource for NgramDraftSource {
    fn name(&self) -> &'static str {
        "ngram"
    }

    fn draft(&mut self, ctx: &mut DraftContext<'_>, depth: usize) -> Result<Vec<DraftToken>> {
        if depth == 0 {
            return Ok(Vec::new());
        }
        let Some(history) = ctx.runtime.token_history(ctx.seq_id) else {
            return Ok(Vec::new());
        };
        let vocab = ctx.runtime.vocab_size();
        // Combined history including `last_token` at the tail.
        let mut full = Vec::with_capacity(history.len() + 1);
        full.extend_from_slice(history);
        full.push(ctx.last_token);
        let len = full.len();
        if len < self.min_ngram + 1 {
            return Ok(Vec::new());
        }

        for n in (self.min_ngram..=self.max_ngram.min(len - 1)).rev() {
            let needle = &full[len - n..];
            // Scan backwards so the most recent matching context wins.
            let max_start = len - n - 1;
            for start in (0..=max_start).rev() {
                if &full[start..start + n] == needle {
                    let cont_start = start + n;
                    let cont_end = (cont_start + depth).min(len);
                    let mut out = Vec::with_capacity(cont_end - cont_start);
                    for &tok in &full[cont_start..cont_end] {
                        if tok < vocab {
                            out.push(DraftToken {
                                token: tok,
                                probs: None,
                            });
                        }
                    }
                    if !out.is_empty() {
                        return Ok(out);
                    }
                }
            }
        }
        Ok(Vec::new())
    }
}

/// Auxiliary smaller [`Qwen4Runtime`] used as an independent draft model.
pub struct SmallDraftModelSource {
    draft_runtime: Qwen4Runtime,
}

impl SmallDraftModelSource {
    pub fn new(draft_runtime: Qwen4Runtime) -> Self {
        Self { draft_runtime }
    }
}

impl DraftSource for SmallDraftModelSource {
    fn name(&self) -> &'static str {
        "small-draft-model"
    }

    fn on_prefill(&mut self, _id: SequenceId, _tokens: &[u32]) -> Result<()> {
        // Allocate draft slots lazily only during single-sequence `draft()` so
        // concurrent non-speculative requests never exhaust draft slots (F11).
        Ok(())
    }

    fn on_commit(&mut self, _id: SequenceId, _committed_tokens: &[u32]) -> Result<()> {
        Ok(())
    }

    fn on_release(&mut self, id: SequenceId) {
        self.draft_runtime.release_sequence(id);
    }

    fn draft(&mut self, ctx: &mut DraftContext<'_>, depth: usize) -> Result<Vec<DraftToken>> {
        if depth == 0 {
            return Ok(Vec::new());
        }
        let target_vocab = ctx.runtime.vocab_size();
        let draft_vocab = self.draft_runtime.vocab_size();
        let Some(target_hist) = ctx.runtime.token_history(ctx.seq_id) else {
            return Ok(Vec::new());
        };
        self.draft_runtime.release_sequence(ctx.seq_id);
        if self.draft_runtime.allocate_sequence(ctx.seq_id).is_err() {
            return Ok(Vec::new());
        }
        let mut full = Vec::with_capacity(target_hist.len() + 1);
        full.extend_from_slice(target_hist);
        full.push(ctx.last_token);
        if full.iter().any(|&t| t >= draft_vocab) {
            self.draft_runtime.release_sequence(ctx.seq_id);
            return Ok(Vec::new());
        }
        let first = self
            .draft_runtime
            .prefill_and_sample_seq(ctx.seq_id, &full, ctx.sampling)?;
        let mut out = Vec::with_capacity(depth);
        if first < target_vocab {
            out.push(DraftToken {
                token: first,
                probs: None,
            });
        } else {
            self.draft_runtime.release_sequence(ctx.seq_id);
            return Ok(out);
        }
        let mut cur = first;
        for _ in 1..depth {
            if cur >= draft_vocab {
                break;
            }
            let res =
                self.draft_runtime
                    .decode_batch(&[(ctx.seq_id, cur, ctx.sampling.clone())])?;
            let Some(&(_, next)) = res.first() else {
                break;
            };
            if next >= target_vocab {
                break;
            }
            out.push(DraftToken {
                token: next,
                probs: None,
            });
            cur = next;
        }
        self.draft_runtime.release_sequence(ctx.seq_id);
        Ok(out)
    }
}

/// Default composed draft source: checks the O(1) suffix automaton first (free on exact
/// multi-turn/code/prompt matches), then delegates to DFlash2 dynamic trees / linear drafts,
/// an attached [`SmallDraftModelSource`], or the native [`MtpDraftSource`].
pub struct HybridDraftSource {
    sam: SamDraftSource,
    mtp: MtpDraftSource,
    small_draft: Option<SmallDraftModelSource>,
}

impl HybridDraftSource {
    fn dflash_sam(&mut self, ctx: &DraftContext<'_>, depth: usize) -> Option<Vec<DraftToken>> {
        // Prefer the trained drafter unless an exact >=4-token suffix yields a full continuation.
        let (matched, rows) = self.sam.query(ctx, depth);
        (matched >= 4 && rows.len() >= depth.min(4)).then_some(rows)
    }

    pub fn new(small_draft: Option<SmallDraftModelSource>) -> Self {
        Self {
            sam: SamDraftSource::new(3),
            mtp: MtpDraftSource,
            small_draft,
        }
    }
}

impl DraftSource for HybridDraftSource {
    fn draft_block(&mut self, ctx: &mut DraftContext<'_>, depth: usize) -> Result<DraftBlock> {
        if ctx.runtime.has_dflash() {
            let sam_rows = self.dflash_sam(ctx, depth);
            if ctx.runtime.tree_verify_enabled()
                && depth >= 7
                && !(ctx.runtime.stochastic_dflash_enabled()
                    && ctx.sampling.temperature > 0.0
                    && ctx.sampling.top_k != 1)
            {
                let sam_tokens: Vec<u32> = sam_rows
                    .as_ref()
                    .map(|rows| rows.iter().map(|r| r.token).collect())
                    .unwrap_or_default();
                let tree_temp = if ctx.sampling.top_k == 1 || ctx.sampling.temperature <= 0.0 {
                    1.0
                } else {
                    ctx.sampling.temperature
                };
                if ctx.runtime.fused_dflash_tree_enabled(ctx.seq_id) {
                    return Ok(DraftBlock::FusedDflashTree {
                        sam_tokens,
                        tree_temp,
                    });
                }
                if let Some(tree) =
                    ctx.runtime
                        .draft_dflash_tree(ctx.seq_id, ctx.last_token, tree_temp)?
                {
                    let merged = if !sam_tokens.is_empty() {
                        tree.merge_branch(&sam_tokens)
                    } else {
                        tree
                    };
                    return Ok(DraftBlock::Tree(merged));
                }
            }
            if let Some(rows) = sam_rows {
                return Ok(DraftBlock::Tokens(rows));
            }
            if ctx.runtime.stochastic_dflash_enabled()
                && ctx.sampling.temperature > 0.0
                && ctx.sampling.top_k != 1
            {
                let mut rows =
                    ctx.runtime
                        .draft_dflash_sparse(ctx.seq_id, ctx.last_token, ctx.sampling)?;
                rows.truncate(depth);
                return Ok(DraftBlock::Sparse(rows));
            }
            let tokens = ctx.runtime.draft_dflash(ctx.seq_id, ctx.last_token)?;
            return Ok(DraftBlock::Tokens(
                tokens
                    .into_iter()
                    .take(depth)
                    .map(|token| DraftToken { token, probs: None })
                    .collect(),
            ));
        }
        self.draft(ctx, depth).map(DraftBlock::Tokens)
    }

    fn name(&self) -> &'static str {
        if self.small_draft.is_some() {
            "hybrid-sam-draft-model"
        } else {
            "hybrid-sam-mtp"
        }
    }

    fn on_prefill(&mut self, id: SequenceId, tokens: &[u32]) -> Result<()> {
        self.sam.on_prefill(id, tokens)?;
        if let Some(sd) = &mut self.small_draft {
            sd.on_prefill(id, tokens)?;
        }
        Ok(())
    }

    fn on_commit(&mut self, id: SequenceId, committed_tokens: &[u32]) -> Result<()> {
        self.sam.on_commit(id, committed_tokens)?;
        if let Some(sd) = &mut self.small_draft {
            sd.on_commit(id, committed_tokens)?;
        }
        Ok(())
    }

    fn on_release(&mut self, id: SequenceId) {
        self.sam.on_release(id);
        if let Some(sd) = &mut self.small_draft {
            sd.on_release(id);
        }
    }

    fn draft(&mut self, ctx: &mut DraftContext<'_>, depth: usize) -> Result<Vec<DraftToken>> {
        // 1. Zero-compute suffix automaton lookup when an exact suffix matches.
        if ctx.runtime.has_dflash() {
            if let Some(rows) = self.dflash_sam(ctx, depth) {
                return Ok(rows);
            }
            let tokens = ctx.runtime.draft_dflash(ctx.seq_id, ctx.last_token)?;
            return Ok(tokens
                .into_iter()
                .take(depth)
                .map(|token| DraftToken { token, probs: None })
                .collect());
        }
        let sam_drafts = self.sam.draft(ctx, depth)?;
        if !sam_drafts.is_empty() {
            return Ok(sam_drafts);
        }
        // 2. Optional auxiliary small draft model.
        if let Some(sd) = &mut self.small_draft {
            let sd_drafts = sd.draft(ctx, depth)?;
            if !sd_drafts.is_empty() {
                return Ok(sd_drafts);
            }
        }
        // 3. Native GPU MTP head.
        self.mtp.draft(ctx, depth)
    }
}
