//! Paged hybrid prefix cache (`HybridCacheManager` + concrete `PagedHybridCache`, M4).
//!
//! QSA layers store KV in 64-token pages shared copy-on-write across sequences
//! with a common prefix, keyed by a rolling 64-bit hash chain. Gated DeltaNet
//! layers fold history into fixed-size recurrent state matrices, so a prefix is
//! reusable at chunk boundaries where a recurrent-state snapshot was saved.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use crate::error::{EngineError, Result};
use crate::scheduler::SequenceId;

/// Tokens per QSA KV page (16 indexer blocks of 4 tokens).
pub const KV_PAGE_TOKENS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KvBlockId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateSnapshotId(pub u32);

/// A reusable prefix: `tokens` tokens covered by shared KV pages and the
/// recurrent state captured right after the last of them.
#[derive(Clone, Debug)]
pub struct PrefixHit {
    pub tokens: usize,
    pub kv_blocks: Vec<KvBlockId>,
    pub snapshot: StateSnapshotId,
}

pub trait HybridCacheManager {
    /// Longest cached prefix of `tokens` that ends on a snapshot boundary.
    fn lookup_prefix(&self, tokens: &[u32]) -> Option<PrefixHit>;
    /// Grows `sequence` to hold `tokens` total tokens, starting from `prefix`
    /// when given. Fails when pages or state slots run out.
    fn reserve(
        &mut self,
        sequence: SequenceId,
        tokens: usize,
        prefix: Option<&PrefixHit>,
    ) -> Result<()>;
    /// Records the sequence's current prefix tokens as a reusable snapshot
    /// boundary so later requests can resume from this token.
    fn snapshot(&mut self, sequence: SequenceId) -> Result<StateSnapshotId>;
    /// Registers the exact token prefix covered by a saved `snapshot` so future
    /// `lookup_prefix` queries match it.
    fn register_prefix_snapshot(
        &mut self,
        sequence: SequenceId,
        prefix_tokens: &[u32],
        snapshot: StateSnapshotId,
    );
    fn release(&mut self, sequence: SequenceId);
    fn free_kv_blocks(&self) -> usize;
    fn prefix_hits_total(&self) -> u64 {
        0
    }
    fn prefix_tokens_saved_total(&self) -> u64 {
        0
    }
}

struct BlockMeta {
    refcount: u32,
}

struct SequenceAlloc {
    blocks: Vec<KvBlockId>,
    snapshots_pinned: Vec<StateSnapshotId>,
    pending_tail_copy: Option<(KvBlockId, KvBlockId, usize)>,
}

struct PrefixNode {
    tokens: usize,
    token_ids: Vec<u32>,
    kv_blocks: Vec<KvBlockId>,
    snapshot: StateSnapshotId,
    last_used: u64,
    snapshot_bytes: u64,
    block_bytes: u64,
}

/// Concrete refcounted paged KV + recurrent-state prefix cache with LRU eviction
/// weighing recurrent snapshot bytes against unlocked KV pages.
pub struct PagedHybridCache {
    blocks: Vec<BlockMeta>,
    /// Min-heap of free physical KV block IDs so low-index hot VRAM pages always allocate first.
    free_blocks: BinaryHeap<Reverse<u32>>,
    free_snapshots: Vec<StateSnapshotId>,
    sequences: HashMap<SequenceId, SequenceAlloc>,
    /// Keyed by `(hash_chain, prefix_len)` with exact `token_ids` verification
    /// inside each bucket so hash collisions can never alias distinct prompts (F13).
    prefix_tree: BTreeMap<(u64, usize), Vec<PrefixNode>>,
    /// Active cached prefix node count per token length (supports both 64-token
    /// chunk boundaries and exact end-of-turn lengths).
    length_counts: HashMap<usize, usize>,
    snapshot_refcounts: HashMap<StateSnapshotId, u32>,
    clock: u64,
    snapshot_bytes: u64,
    block_bytes: u64,
    hits_total: u64,
    tokens_saved_total: u64,
}

impl PagedHybridCache {
    pub fn new(
        total_kv_blocks: usize,
        max_snapshots: usize,
        snapshot_bytes: u64,
        block_bytes: u64,
    ) -> Self {
        let total = total_kv_blocks.max(1);
        let blocks = (0..total).map(|_| BlockMeta { refcount: 0 }).collect();
        let free_blocks: BinaryHeap<Reverse<u32>> = (0..total).map(|i| Reverse(i as u32)).collect();
        let free_snapshots = (0..max_snapshots)
            .rev()
            .map(|i| StateSnapshotId(i as u32))
            .collect();
        Self {
            blocks,
            free_blocks,
            free_snapshots,
            sequences: HashMap::new(),
            prefix_tree: BTreeMap::new(),
            length_counts: HashMap::new(),
            snapshot_refcounts: HashMap::new(),
            clock: 0,
            snapshot_bytes: snapshot_bytes.max(1),
            block_bytes: block_bytes.max(1),
            hits_total: 0,
            tokens_saved_total: 0,
        }
    }

    pub fn total_kv_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn cached_prefix_count(&self) -> usize {
        self.prefix_tree.values().map(Vec::len).sum()
    }

    /// Checks whether an exact token prefix already has a snapshot.
    pub fn contains_prefix_snapshot(&self, tokens: &[u32]) -> bool {
        self.length_counts.contains_key(&tokens.len())
            && self.prefix_node(hash_tokens(tokens), tokens).is_some()
    }

    fn prefix_node(&self, hash: u64, tokens: &[u32]) -> Option<&PrefixNode> {
        self.prefix_tree
            .get(&(hash, tokens.len()))?
            .iter()
            .find(|node| node.token_ids.as_slice() == tokens)
    }

    /// Returns the physical KV block ids currently assigned to `sequence`.
    pub fn sequence_blocks(&self, sequence: SequenceId) -> Option<&[KvBlockId]> {
        self.sequences.get(&sequence).map(|s| s.blocks.as_slice())
    }

    /// Takes any pending copy-on-write partial tail-page transfer `(src, dst, rem_tokens)`
    /// produced when `sequence` matched an exact non-page-aligned end-of-turn prefix.
    pub fn take_pending_tail_copy(
        &mut self,
        sequence: SequenceId,
    ) -> Option<(KvBlockId, KvBlockId, usize)> {
        self.sequences
            .get_mut(&sequence)
            .and_then(|s| s.pending_tail_copy.take())
    }

    fn alloc_blocks(&mut self, count: usize) -> Result<Vec<KvBlockId>> {
        while self.free_blocks.len() < count {
            if !self.evict_one_prefix() {
                return Err(EngineError::DoesNotFit {
                    what: "KV cache blocks",
                    needed: count as u64,
                    available: self.free_blocks.len() as u64,
                });
            }
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let Reverse(raw) = self.free_blocks.pop().expect("checked length above");
            let id = KvBlockId(raw);
            self.blocks[id.0 as usize].refcount = 1;
            out.push(id);
        }
        Ok(out)
    }

    fn decref_block(&mut self, id: KvBlockId) {
        let meta = &mut self.blocks[id.0 as usize];
        if meta.refcount > 0 {
            meta.refcount -= 1;
            if meta.refcount == 0 {
                self.free_blocks.push(Reverse(id.0));
            }
        }
    }

    fn decref_snapshot(&mut self, id: StateSnapshotId) {
        if let Some(rc) = self.snapshot_refcounts.get_mut(&id)
            && *rc > 0
        {
            *rc -= 1;
            if *rc == 0 {
                self.snapshot_refcounts.remove(&id);
                self.free_snapshots.push(id);
            }
        }
    }

    /// Evicts one unpinned prefix node chosen by LRU weighted by
    /// `snapshot_bytes / freed_kv_bytes` (preferring heavy snapshots with few
    /// uniquely held pages when under memory pressure).
    fn evict_one_prefix(&mut self) -> bool {
        let victim = self
            .prefix_tree
            .iter()
            .flat_map(|(&key, bucket)| {
                bucket
                    .iter()
                    .enumerate()
                    .map(move |(idx, node)| (key, idx, node))
            })
            .filter(|(_, _, node)| {
                self.snapshot_refcounts
                    .get(&node.snapshot)
                    .copied()
                    .unwrap_or(0)
                    <= 1
            })
            .min_by_key(|(_, _, node)| {
                let unique_blocks = node
                    .kv_blocks
                    .iter()
                    .filter(|b| self.blocks[b.0 as usize].refcount <= 1)
                    .count() as u64;
                let freed_kv = unique_blocks.saturating_mul(node.block_bytes).max(1);
                // Older `last_used` and higher snapshot-to-KV ratio evict first.
                let weight_penalty = node.snapshot_bytes / freed_kv;
                (
                    node.last_used
                        .saturating_sub(weight_penalty.min(node.last_used)),
                    node.last_used,
                )
            })
            .map(|(k, idx, _)| (k, idx));

        let Some((key, idx)) = victim else {
            return false;
        };
        let mut remove_bucket = false;
        let removed_node = if let Some(bucket) = self.prefix_tree.get_mut(&key) {
            let node = bucket.swap_remove(idx);
            remove_bucket = bucket.is_empty();
            Some(node)
        } else {
            None
        };
        if remove_bucket {
            self.prefix_tree.remove(&key);
        }
        if let Some(node) = removed_node {
            if let Some(cnt) = self.length_counts.get_mut(&node.tokens) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.length_counts.remove(&node.tokens);
                }
            }
            for b in node.kv_blocks {
                self.decref_block(b);
            }
            self.decref_snapshot(node.snapshot);
            true
        } else {
            false
        }
    }
}

impl HybridCacheManager for PagedHybridCache {
    fn lookup_prefix(&self, tokens: &[u32]) -> Option<PrefixHit> {
        if tokens.len() <= 1 || self.length_counts.is_empty() {
            return None;
        }
        // Leave at least 1 trailing token uncached so prefill always produces logits.
        let max_prefix = tokens.len() - 1;
        let mut h = HASH_BASIS;
        let mut best: Option<&PrefixNode> = None;
        for len in 1..=max_prefix {
            h = hash_token(h, tokens[len - 1]);
            if !self.length_counts.contains_key(&len) {
                continue;
            }
            if let Some(node) = self.prefix_node(h, &tokens[..len]) {
                best = Some(node);
            }
        }
        best.map(|node| PrefixHit {
            tokens: node.tokens,
            kv_blocks: node.kv_blocks.clone(),
            snapshot: node.snapshot,
        })
    }

    fn reserve(
        &mut self,
        sequence: SequenceId,
        tokens: usize,
        prefix: Option<&PrefixHit>,
    ) -> Result<()> {
        let needed_blocks = tokens.div_ceil(KV_PAGE_TOKENS).max(1);
        if let Some(existing) = self.sequences.get(&sequence) {
            let have = existing.blocks.len();
            if needed_blocks <= have {
                return Ok(());
            }
            let extra = self.alloc_blocks(needed_blocks - have)?;
            self.sequences
                .get_mut(&sequence)
                .expect("checked above")
                .blocks
                .extend(extra);
            return Ok(());
        }

        let mut seq_blocks = Vec::with_capacity(needed_blocks);
        let mut snapshots_pinned = Vec::new();
        let mut pending_tail_copy = None;
        if let Some(hit) = prefix {
            let full_pages = (hit.tokens / KV_PAGE_TOKENS)
                .min(hit.kv_blocks.len())
                .min(needed_blocks);
            for &b in &hit.kv_blocks[..full_pages] {
                self.blocks[b.0 as usize].refcount += 1;
                seq_blocks.push(b);
            }
            *self.snapshot_refcounts.entry(hit.snapshot).or_insert(0) += 1;
            snapshots_pinned.push(hit.snapshot);

            // Copy-on-write partial tail page when an exact end-of-turn prefix is not
            // aligned to a 64-token KV page boundary.
            let rem_tokens = hit.tokens % KV_PAGE_TOKENS;
            if rem_tokens > 0 && full_pages < needed_blocks && hit.kv_blocks.len() > full_pages {
                match self.alloc_blocks(1) {
                    Ok(dst) => {
                        let dst_block = dst[0];
                        seq_blocks.push(dst_block);
                        pending_tail_copy =
                            Some((hit.kv_blocks[full_pages], dst_block, rem_tokens));
                    }
                    Err(err) => {
                        for b in seq_blocks {
                            self.decref_block(b);
                        }
                        for s in snapshots_pinned {
                            self.decref_snapshot(s);
                        }
                        return Err(err);
                    }
                }
            }

            self.hits_total += 1;
            self.tokens_saved_total += hit.tokens as u64;
            self.clock += 1;
            for bucket in self.prefix_tree.values_mut() {
                for node in bucket {
                    if node.snapshot == hit.snapshot {
                        node.last_used = self.clock;
                    }
                }
            }
        }

        let rem = needed_blocks.saturating_sub(seq_blocks.len());
        if rem > 0 {
            match self.alloc_blocks(rem) {
                Ok(new_blocks) => seq_blocks.extend(new_blocks),
                Err(err) => {
                    for b in seq_blocks {
                        self.decref_block(b);
                    }
                    for s in snapshots_pinned {
                        self.decref_snapshot(s);
                    }
                    return Err(err);
                }
            }
        }

        self.sequences.insert(
            sequence,
            SequenceAlloc {
                blocks: seq_blocks,
                snapshots_pinned,
                pending_tail_copy,
            },
        );
        Ok(())
    }

    fn snapshot(&mut self, _sequence: SequenceId) -> Result<StateSnapshotId> {
        while self.free_snapshots.is_empty() {
            if !self.evict_one_prefix() {
                return Err(EngineError::DoesNotFit {
                    what: "recurrent state snapshots",
                    needed: 1,
                    available: 0,
                });
            }
        }
        let id = self.free_snapshots.pop().expect("checked non-empty");
        self.snapshot_refcounts.insert(id, 1);
        Ok(id)
    }

    fn register_prefix_snapshot(
        &mut self,
        sequence: SequenceId,
        prefix_tokens: &[u32],
        snapshot: StateSnapshotId,
    ) {
        if prefix_tokens.is_empty() {
            self.decref_snapshot(snapshot);
            return;
        }
        let Some(seq) = self.sequences.get(&sequence) else {
            self.decref_snapshot(snapshot);
            return;
        };
        let pages = prefix_tokens.len().div_ceil(KV_PAGE_TOKENS);
        if seq.blocks.len() < pages {
            self.decref_snapshot(snapshot);
            return;
        }
        let hash = hash_tokens(prefix_tokens);
        if self.prefix_node(hash, prefix_tokens).is_some() {
            self.decref_snapshot(snapshot);
            return;
        }
        let kv_blocks: Vec<KvBlockId> = seq.blocks[..pages].to_vec();
        for &b in &kv_blocks {
            self.blocks[b.0 as usize].refcount += 1;
        }
        self.clock += 1;
        *self.length_counts.entry(prefix_tokens.len()).or_insert(0) += 1;
        let key = (hash, prefix_tokens.len());
        self.prefix_tree.entry(key).or_default().push(PrefixNode {
            tokens: prefix_tokens.len(),
            token_ids: prefix_tokens.to_vec(),
            kv_blocks,
            snapshot,
            last_used: self.clock,
            snapshot_bytes: self.snapshot_bytes,
            block_bytes: self.block_bytes,
        });
    }

    fn release(&mut self, sequence: SequenceId) {
        if let Some(alloc) = self.sequences.remove(&sequence) {
            for b in alloc.blocks {
                self.decref_block(b);
            }
            for s in alloc.snapshots_pinned {
                self.decref_snapshot(s);
            }
        }
    }

    fn free_kv_blocks(&self) -> usize {
        self.free_blocks.len()
    }

    fn prefix_hits_total(&self) -> u64 {
        self.hits_total
    }

    fn prefix_tokens_saved_total(&self) -> u64 {
        self.tokens_saved_total
    }
}

const HASH_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const HASH_PRIME: u64 = 0x0100_0000_01b3;

fn hash_token(mut acc: u64, tok: u32) -> u64 {
    for b in tok.to_le_bytes() {
        acc ^= u64::from(b);
        acc = acc.wrapping_mul(HASH_PRIME);
    }
    acc
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h = HASH_BASIS;
    for &tok in tokens {
        h = hash_token(h, tok);
    }
    h
}
