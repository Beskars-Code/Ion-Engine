use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::io::{Read, Write};

use crate::error::{EngineError, Result};
use crate::scheduler::SequenceId;

pub const KV_PAGE_TOKENS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KvBlockId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateSnapshotId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotKind {
    Rewind,
    Turn,
}

#[derive(Clone, Debug)]
pub struct PrefixHit {
    pub tokens: usize,
    pub kv_blocks: Vec<KvBlockId>,
    pub snapshot: StateSnapshotId,
}

pub trait PrefixSnapshotStorage {
    fn prefix_snapshot_bytes(&self, pages: usize) -> usize;
    fn write_prefix_snapshot(&self, hit: &PrefixHit, output: &mut dyn Write) -> Result<()>;
    fn read_prefix_snapshot(
        &mut self,
        hit: &PrefixHit,
        tokens: &[u32],
        input: &mut dyn Read,
    ) -> Result<()>;
}

pub trait HybridCacheManager {
    fn lookup_prefix(&self, tokens: &[u32]) -> Option<PrefixHit>;
    fn reserve(
        &mut self,
        sequence: SequenceId,
        tokens: usize,
        prefix: Option<&PrefixHit>,
    ) -> Result<()>;
    fn snapshot(&mut self, kind: SnapshotKind) -> Result<StateSnapshotId>;
    fn register_prefix_snapshot(
        &mut self,
        sequence: SequenceId,
        prefix_tokens: &[u32],
        snapshot: StateSnapshotId,
        kind: SnapshotKind,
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
    kind: SnapshotKind,
    last_used: u64,
    snapshot_bytes: u64,
    block_bytes: u64,
}

pub struct PagedHybridCache {
    blocks: Vec<BlockMeta>,
    free_blocks: BinaryHeap<Reverse<u32>>,
    free_snapshots: Vec<StateSnapshotId>,
    rewind_slots: usize,
    sequences: HashMap<SequenceId, SequenceAlloc>,
    prefix_tree: BTreeMap<(u64, usize), Vec<PrefixNode>>,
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
            rewind_slots: max_snapshots.div_ceil(2),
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

    pub fn contains_prefix_snapshot(&self, tokens: &[u32]) -> bool {
        self.length_counts.contains_key(&tokens.len())
            && self.prefix_node(hash_tokens(tokens), tokens).is_some()
    }

    pub fn lookup_page_aligned_prefix(
        &self,
        tokens: &[u32],
        max_tokens: usize,
    ) -> Option<PrefixHit> {
        self.lookup_matching_prefix(tokens, max_tokens, true)
    }

    pub fn import_prefix(
        &mut self,
        tokens: &[u32],
        read: impl FnOnce(&PrefixHit) -> Result<()>,
    ) -> Result<()> {
        if tokens.is_empty()
            || tokens.len() % KV_PAGE_TOKENS != 0
            || self.contains_prefix_snapshot(tokens)
        {
            return Err(EngineError::InvalidPrefixSnapshot);
        }
        let kind = SnapshotKind::Rewind;
        let snapshot = self.snapshot(kind)?;
        let result = self
            .alloc_blocks(tokens.len() / KV_PAGE_TOKENS)
            .and_then(|kv_blocks| {
                let hit = PrefixHit {
                    tokens: tokens.len(),
                    kv_blocks,
                    snapshot,
                };
                if let Err(error) = read(&hit) {
                    for block in hit.kv_blocks {
                        self.decref_block(block);
                    }
                    return Err(error);
                }
                self.insert_prefix(tokens, hit.kv_blocks, snapshot, kind);
                Ok(())
            });
        if result.is_err() {
            self.decref_snapshot(snapshot);
        }
        result
    }

    fn prefix_node(&self, hash: u64, tokens: &[u32]) -> Option<&PrefixNode> {
        self.prefix_tree
            .get(&(hash, tokens.len()))?
            .iter()
            .find(|node| node.token_ids.as_slice() == tokens)
    }

    pub fn sequence_blocks(&self, sequence: SequenceId) -> Option<&[KvBlockId]> {
        self.sequences.get(&sequence).map(|s| s.blocks.as_slice())
    }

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
            if !self.evict_one_prefix(None) {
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

    fn evict_one_prefix(&mut self, kind: Option<SnapshotKind>) -> bool {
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
                kind.is_none_or(|kind| node.kind == kind)
                    && self
                        .snapshot_refcounts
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
                let weight_penalty = node.snapshot_bytes / freed_kv;
                (
                    kind.is_none() && unique_blocks == 0,
                    node.kind == SnapshotKind::Turn,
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
    fn lookup_matching_prefix(
        &self,
        tokens: &[u32],
        max_tokens: usize,
        page_aligned: bool,
    ) -> Option<PrefixHit> {
        if tokens.len() <= 1 || self.length_counts.is_empty() {
            return None;
        }
        let max_prefix = max_tokens.min(tokens.len() - 1);
        let mut h = HASH_BASIS;
        let mut best: Option<&PrefixNode> = None;
        for len in 1..=max_prefix {
            h = hash_token(h, tokens[len - 1]);
            if (page_aligned && len % KV_PAGE_TOKENS != 0) || !self.length_counts.contains_key(&len)
            {
                continue;
            }
            if let Some(node) = self.prefix_node(h, &tokens[..len])
                && (!page_aligned || node.kind == SnapshotKind::Rewind)
            {
                best = Some(node);
            }
        }
        best.map(|node| PrefixHit {
            tokens: node.tokens,
            kv_blocks: node.kv_blocks.clone(),
            snapshot: node.snapshot,
        })
    }

    fn insert_prefix(
        &mut self,
        tokens: &[u32],
        kv_blocks: Vec<KvBlockId>,
        snapshot: StateSnapshotId,
        kind: SnapshotKind,
    ) {
        self.clock += 1;
        *self.length_counts.entry(tokens.len()).or_insert(0) += 1;
        let key = (hash_tokens(tokens), tokens.len());
        self.prefix_tree.entry(key).or_default().push(PrefixNode {
            tokens: tokens.len(),
            token_ids: tokens.to_vec(),
            kv_blocks,
            snapshot,
            kind,
            last_used: self.clock,
            snapshot_bytes: self.snapshot_bytes,
            block_bytes: self.block_bytes,
        });
    }
}

impl HybridCacheManager for PagedHybridCache {
    fn lookup_prefix(&self, tokens: &[u32]) -> Option<PrefixHit> {
        self.lookup_matching_prefix(tokens, usize::MAX, false)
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

    fn snapshot(&mut self, kind: SnapshotKind) -> Result<StateSnapshotId> {
        let rewinds = self
            .prefix_tree
            .values()
            .flatten()
            .filter(|node| node.kind == SnapshotKind::Rewind)
            .count();
        let room = if kind == SnapshotKind::Rewind
            && (rewinds >= self.rewind_slots || self.free_snapshots.is_empty())
        {
            self.evict_one_prefix(Some(SnapshotKind::Rewind))
        } else if self.free_snapshots.is_empty() {
            (rewinds > 2 && self.evict_one_prefix(Some(SnapshotKind::Rewind)))
                || self.evict_one_prefix(Some(SnapshotKind::Turn))
                || self.evict_one_prefix(Some(SnapshotKind::Rewind))
        } else {
            true
        };
        if !room {
            return Err(EngineError::DoesNotFit {
                what: "recurrent state snapshots",
                needed: 1,
                available: 0,
            });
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
        kind: SnapshotKind,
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
        self.insert_prefix(prefix_tokens, kv_blocks, snapshot, kind);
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
