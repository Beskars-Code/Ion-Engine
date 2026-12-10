//! Per-sequence hybrid runtime state (Gated DeltaNet recurrent matrices +
//! shared GPU paged QSA KV/indexer pool, M0-M5 + F21).

use ion_hal::{
    DevicePtr, DiscreteVramArena, MemoryBackend, Region, Residency, Stream, TieredHostOffload,
    UnifiedCoherentArena,
};
use ion_model::{ModelConfig, state::HybridLayerState};

use crate::cache::KV_PAGE_TOKENS;
use crate::error::{EngineError, Result};
use crate::plan::{KvPrecision, MAX_SPECULATION_DEPTH, snapshot_slot_count};

const ALIGN: usize = 256;
/// Maximum extra prefix-snapshot KV pages per active batch slot (512 pages = 32K tokens).
/// Keeps normal multi-turn prefix caching intact without multiplying 1M-context KV by 3x.
const MAX_SNAPSHOT_KV_PAGES_PER_BATCH: usize = 512;

/// Where QSA K/V tensors and scales live inside [`PagedKvPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvResidency {
    /// K/V + scales + indexer keys all live in discrete VRAM.
    Vram,
    /// K/V + scales live in `DEVICEMAP` pinned host RAM (`TieredHostOffload`),
    /// while compressed QSA indexer keys stay resident in discrete VRAM.
    PinnedHostWithVramIndexer,
    /// The first `vram_layers` QSA layers keep K/V and scales in VRAM, as do all indexers.
    SplitWithVramIndexer { vram_layers: usize },
    /// Unified coherent memory (DGX Spark / GB10).
    Unified,
}

impl KvResidency {
    pub(crate) fn has_pinned_kv(self) -> bool {
        matches!(
            self,
            Self::PinnedHostWithVramIndexer | Self::SplitWithVramIndexer { .. }
        )
    }
}

/// True when every QSA layer's compression group size cleanly divides `KV_PAGE_TOKENS` (`64`).
pub fn config_supports_compressed_indexer(config: &ModelConfig) -> bool {
    let mut saw_qsa = false;
    for layer in &config.layers {
        if let ion_model::MixerSpec::SparseAttention { indexer, .. } = &layer.mixer {
            saw_qsa = true;
            let b = indexer.block_tokens as usize;
            if b <= 1 || !KV_PAGE_TOKENS.rem_euclid(b).eq(&0) {
                return false;
            }
        }
    }
    saw_qsa
}

/// Shared exact GPU state memory sizing used by both [`crate::HardwarePlanner`]
/// and [`crate::Qwen4Runtime`] so planned capacities match runtime arenas byte-for-byte (F12).
#[derive(Clone, Debug)]
pub struct StateMemoryLayout {
    pub max_batch: usize,
    pub pages_per_seq: usize,
    pub snapshot_count: usize,
    pub total_kv_blocks: usize,
    pub effective_spec_depth: usize,
    pub replay_gdn: bool,
    pub compressed_indexer: bool,
    pub per_seq_slot_bytes: u64,
    pub per_snapshot_bytes: u64,
    paged_kv: PagedKvMemoryLayout,
    pub mtp_kv_pool_bytes: u64,
    pub rollback_ring_bytes: u64,
}

impl StateMemoryLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        config: &ModelConfig,
        max_batch: usize,
        context_tokens: u64,
        kv_precision: KvPrecision,
        raw_spec_depth: u32,
        include_mtp_kv_pool: bool,
        dflash: bool,
        compressed_indexer: bool,
    ) -> Self {
        let max_batch = max_batch.max(1);
        let max_context = context_tokens.min(config.max_context).max(1) as usize;
        let pages_per_seq = max_context.div_ceil(KV_PAGE_TOKENS).max(1);
        let effective_spec_depth = raw_spec_depth.min(MAX_SPECULATION_DEPTH) as usize;
        let compressed_indexer = compressed_indexer && config_supports_compressed_indexer(config);

        let per_seq_slot_bytes = sequence_state_arena_bytes(config, pages_per_seq) as u64;
        let per_snapshot_bytes = recurrent_snapshot_arena_bytes(config) as u64;
        let snapshot_count = snapshot_slot_count(per_snapshot_bytes);
        // Reserve full prefix snapshots up to 32K tokens per active sequence (at least 1 CoW tail
        // page per active slot) without eagerly multiplying 1M-context pools by 3x.
        let snapshot_extra_pages = (snapshot_count.min(2) * pages_per_seq)
            .min(MAX_SNAPSHOT_KV_PAGES_PER_BATCH * max_batch)
            .max(max_batch);
        let total_kv_blocks = max_batch * pages_per_seq + snapshot_extra_pages;
        let paged_kv =
            PagedKvMemoryLayout::compute(config, total_kv_blocks, kv_precision, compressed_indexer);
        let mtp_kv_pool_bytes = if include_mtp_kv_pool {
            mtp_kv_pool_arena_bytes(
                config,
                max_batch,
                snapshot_count,
                pages_per_seq,
                kv_precision,
            ) as u64
        } else {
            0
        };
        let replay_gdn = dflash
            && effective_spec_depth <= 7
            && config.layers.iter().all(|layer| {
                !matches!(layer.mixer,
                ion_model::MixerSpec::GatedDeltaNet { head_dim, .. } if head_dim != 128)
            });
        let rollback_ring_bytes = if effective_spec_depth > 0 {
            rollback_ring_arena_bytes(config, effective_spec_depth + 1, replay_gdn) as u64
        } else {
            0
        };

        Self {
            max_batch,
            pages_per_seq,
            snapshot_count,
            total_kv_blocks,
            effective_spec_depth,
            replay_gdn,
            compressed_indexer,
            per_seq_slot_bytes,
            per_snapshot_bytes,
            paged_kv,
            mtp_kv_pool_bytes,
            rollback_ring_bytes,
        }
    }

    /// `(vram_bytes, host_pinned_bytes)` for the KV + indexer + MTP KV pools under `residency`.
    pub fn kv_bytes_for(&self, residency: KvResidency) -> (u64, u64) {
        let (device_bytes, pinned_bytes) = self.paged_kv.arena_bytes(residency);
        (
            (device_bytes as u64).saturating_add(self.mtp_kv_pool_bytes),
            pinned_bytes as u64,
        )
    }

    /// Use the available VRAM above the all-host plan for whole QSA K/V layers.
    pub fn split_kv_residency(&self, extra_vram: u64) -> KvResidency {
        let vram_layers = self
            .paged_kv
            .kv_prefix_bytes
            .partition_point(|&bytes| bytes as u64 <= extra_vram)
            - 1;
        if vram_layers > 0 {
            KvResidency::SplitWithVramIndexer { vram_layers }
        } else {
            KvResidency::PinnedHostWithVramIndexer
        }
    }

    pub fn total_recurrent_bytes(&self) -> u64 {
        self.per_seq_slot_bytes
            .saturating_mul(self.max_batch as u64)
            .saturating_add(
                self.per_snapshot_bytes
                    .saturating_mul(self.snapshot_count as u64),
            )
            .saturating_add(self.rollback_ring_bytes)
    }
}

/// Per-layer Gated DeltaNet recurrent buffers owned by a sequence or prefix snapshot.
pub struct RecurrentLayerState {
    pub conv_tail: Region,
    pub rec_state: Region,
}

/// Shared physical GPU KV + indexer cache buffers for one QSA layer inside [`PagedKvPool`].
pub struct PagedKvLayer {
    pub k_cache: Region,
    pub v_cache: Region,
    pub k_scales: Option<Region>,
    pub v_scales: Option<Region>,
    pub idx_k_cache: Region,
    pub kv_precision: KvPrecision,
    /// When `> 0`, `idx_k_cache` stores 1 pre-compressed BF16 key per `compressed_block_size`
    /// tokens (`KV_PAGE_TOKENS / compressed_block_size` groups per physical page).
    pub compressed_block_size: u32,
}

impl PagedKvLayer {
    pub(crate) fn kv_on_pinned_host(&self) -> bool {
        self.k_cache.residency() == Residency::PinnedHostMapped
    }
}

enum StateArena {
    Discrete(DiscreteVramArena),
    PinnedHost(TieredHostOffload),
    Unified(UnifiedCoherentArena),
}

impl StateArena {
    fn new(capacity: usize, unified: bool) -> Result<Self> {
        let cap = capacity.max(ALIGN);
        if unified {
            Ok(Self::Unified(UnifiedCoherentArena::new(cap)?))
        } else {
            Ok(Self::Discrete(DiscreteVramArena::new(cap)?))
        }
    }

    fn new_pinned_host(capacity: usize) -> Result<Self> {
        Ok(Self::PinnedHost(TieredHostOffload::new(
            capacity.max(ALIGN),
        )?))
    }

    fn reserve(&mut self, bytes: usize) -> Result<Region> {
        let len = bytes.max(ALIGN);
        match self {
            Self::Discrete(a) => Ok(a.reserve(len, ALIGN)?),
            Self::PinnedHost(a) => Ok(a.reserve(len, ALIGN)?),
            Self::Unified(a) => Ok(a.reserve(len, ALIGN)?),
        }
    }

    fn used_bytes(&self) -> usize {
        match self {
            Self::Discrete(a) => a.used_bytes(),
            Self::PinnedHost(a) => a.used_bytes(),
            Self::Unified(a) => a.used_bytes(),
        }
    }
}

/// Shared physical GPU KV + indexer cache pool indexed by 64-token page IDs (F21).
///
/// Sequences map logical page `pos >> 6` through their per-slot `kv_block_table`
/// into this pool, so shared prefixes reuse identical physical GPU pages copy-on-write
/// with zero duplication and zero KV DtoD copies on full pages (and one fast tail-page
/// copy for exact end-of-turn prefix hits).
pub struct PagedKvPool {
    kv_arena: StateArena,
    pinned_kv_arena: Option<StateArena>,
    total_blocks: usize,
    /// Indexed by model `layer_idx` (`Some` for QSA layers, `None` for GDN layers).
    pub layers: Vec<Option<PagedKvLayer>>,
    /// Per-layer `(kv_token_stride, scale_token_stride, idx_entry_stride)` matching `layers`.
    layer_strides: Vec<Option<(usize, usize, usize)>>,
}

impl PagedKvPool {
    pub fn new(
        config: &ModelConfig,
        total_blocks: usize,
        kv_precision: KvPrecision,
        residency: KvResidency,
        compressed_indexer: bool,
    ) -> Result<Self> {
        let total_blocks = total_blocks.max(1);
        let total_tokens = total_blocks * KV_PAGE_TOKENS;
        let compressed_indexer = compressed_indexer && config_supports_compressed_indexer(config);
        let layout = config.state_layout();
        let (device_cap, pinned_cap) =
            PagedKvMemoryLayout::compute(config, total_blocks, kv_precision, compressed_indexer)
                .arena_bytes(residency);
        let mut pinned_kv_arena = if pinned_cap > 0 {
            Some(StateArena::new_pinned_host(pinned_cap)?)
        } else {
            None
        };
        let mut kv_arena = StateArena::new(device_cap, residency == KvResidency::Unified)?;
        let mut remaining_vram_layers = match residency {
            KvResidency::SplitWithVramIndexer { vram_layers } => vram_layers,
            _ => 0,
        };
        let mut layers = Vec::with_capacity(layout.layers.len());
        let mut layer_strides = Vec::with_capacity(layout.layers.len());

        for (layer_idx, layer) in layout.layers.iter().enumerate() {
            match layer {
                HybridLayerState::Recurrent(_) => {
                    layers.push(None);
                    layer_strides.push(None);
                }
                HybridLayerState::PagedKv(spec) => {
                    let compressed_block_size = if compressed_indexer {
                        match &config.layers[layer_idx].mixer {
                            ion_model::MixerSpec::SparseAttention { indexer, .. } => {
                                indexer.block_tokens
                            }
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    let idx_entries = if compressed_block_size > 0 {
                        total_tokens / compressed_block_size as usize
                    } else {
                        total_tokens
                    };
                    let (data_arena, indexer_arena) = match pinned_kv_arena.as_mut() {
                        Some(host) if remaining_vram_layers == 0 => (host, Some(&mut kv_arena)),
                        _ => (&mut kv_arena, None),
                    };
                    remaining_vram_layers = remaining_vram_layers.saturating_sub(1);
                    let kv_layer = alloc_paged_kv_layer(
                        data_arena,
                        indexer_arena,
                        total_tokens,
                        idx_entries,
                        spec.kv_heads as usize,
                        spec.head_dim as usize,
                        spec.indexer_key_dim as usize,
                        kv_precision,
                        compressed_block_size,
                    )?;
                    let (kv_stride, sc_stride) = kv_region_sizes(
                        1,
                        spec.kv_heads as usize,
                        spec.head_dim as usize,
                        kv_precision,
                    );
                    let idx_stride = spec.indexer_key_dim as usize * 2;
                    layers.push(Some(kv_layer));
                    layer_strides.push(Some((kv_stride, sc_stride, idx_stride)));
                }
            }
        }

        Ok(Self {
            kv_arena,
            pinned_kv_arena,
            total_blocks,
            layers,
            layer_strides,
        })
    }

    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    /// Bytes occupied in VRAM (or unified memory on Spark). Excludes pinned host KV pages.
    pub fn vram_used_bytes(&self) -> usize {
        self.kv_arena.used_bytes()
    }

    /// Bytes occupied by K/V pages in pinned host RAM.
    pub fn pinned_host_used_bytes(&self) -> usize {
        self.pinned_kv_arena
            .as_ref()
            .map_or(0, StateArena::used_bytes)
    }

    pub fn used_bytes(&self) -> usize {
        self.vram_used_bytes()
    }

    pub fn layer(&self, layer_idx: usize) -> &PagedKvLayer {
        self.layers[layer_idx]
            .as_ref()
            .expect("PagedKvPool::layer called on non-QSA layer")
    }

    /// Copies the first `rem_tokens` (`< KV_PAGE_TOKENS`) KV + scale + indexer slots
    /// from physical page `src_block` into freshly allocated `dst_block` for copy-on-write
    /// exact end-of-turn prefix hits.
    pub fn copy_page_prefix(
        &self,
        src_block: usize,
        dst_block: usize,
        rem_tokens: usize,
        stream: &Stream,
    ) -> Result<()> {
        let count = rem_tokens.min(KV_PAGE_TOKENS);
        if count == 0 || src_block == dst_block {
            return Ok(());
        }
        if src_block >= self.total_blocks || dst_block >= self.total_blocks {
            return Err(EngineError::DoesNotFit {
                what: "paged KV tail copy block index",
                needed: src_block.max(dst_block) as u64 + 1,
                available: self.total_blocks as u64,
            });
        }
        let src_tok = src_block * KV_PAGE_TOKENS;
        let dst_tok = dst_block * KV_PAGE_TOKENS;
        for (layer_opt, strides_opt) in self.layers.iter().zip(&self.layer_strides) {
            let (Some(layer), Some((kv_stride, sc_stride, idx_stride))) = (layer_opt, *strides_opt)
            else {
                continue;
            };
            let kv_bytes = count * kv_stride;
            // SAFETY: `src_block != dst_block` and both are in `0..total_blocks`.
            unsafe {
                layer
                    .k_cache
                    .device_ptr()
                    .offset(dst_tok * kv_stride)
                    .copy_from_device_async(
                        layer.k_cache.device_ptr().offset(src_tok * kv_stride),
                        kv_bytes,
                        stream,
                    )?;
                layer
                    .v_cache
                    .device_ptr()
                    .offset(dst_tok * kv_stride)
                    .copy_from_device_async(
                        layer.v_cache.device_ptr().offset(src_tok * kv_stride),
                        kv_bytes,
                        stream,
                    )?;
                if layer.compressed_block_size > 0 {
                    let bs = layer.compressed_block_size as usize;
                    let groups_per_page = KV_PAGE_TOKENS / bs;
                    let idx_groups = count / bs;
                    if idx_groups > 0 {
                        let idx_bytes = idx_groups * idx_stride;
                        layer
                            .idx_k_cache
                            .device_ptr()
                            .offset(dst_block * groups_per_page * idx_stride)
                            .copy_from_device_async(
                                layer
                                    .idx_k_cache
                                    .device_ptr()
                                    .offset(src_block * groups_per_page * idx_stride),
                                idx_bytes,
                                stream,
                            )?;
                    }
                } else {
                    let idx_bytes = count * idx_stride;
                    layer
                        .idx_k_cache
                        .device_ptr()
                        .offset(dst_tok * idx_stride)
                        .copy_from_device_async(
                            layer.idx_k_cache.device_ptr().offset(src_tok * idx_stride),
                            idx_bytes,
                            stream,
                        )?;
                }
                if sc_stride > 0 {
                    let sc_bytes = count * sc_stride;
                    if let Some(ks) = &layer.k_scales {
                        ks.device_ptr()
                            .offset(dst_tok * sc_stride)
                            .copy_from_device_async(
                                ks.device_ptr().offset(src_tok * sc_stride),
                                sc_bytes,
                                stream,
                            )?;
                    }
                    if let Some(vs) = &layer.v_scales {
                        vs.device_ptr()
                            .offset(dst_tok * sc_stride)
                            .copy_from_device_async(
                                vs.device_ptr().offset(src_tok * sc_stride),
                                sc_bytes,
                                stream,
                            )?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Dedicated single-QSA-layer KV + indexer pool for official `mtp.layers.0` (F20).
///
/// Gives each active sequence slot (`0..max_batch`) and each prefix snapshot slot
/// (`max_batch..max_batch + snapshot_count`) its own contiguous `pages_per_seq`
/// block range so per-sequence MTP context tracks prefill, decode, commits,
/// rollbacks, and prefix snapshots with zero cross-sequence aliasing.
pub struct MtpKvPool {
    arena: StateArena,
    pub layer: PagedKvLayer,
    slot_block_tables: Vec<Region>,
    max_batch: usize,
    tokens_per_slot: usize,
    kv_token_stride: usize,
    scale_token_stride: usize,
    idx_token_stride: usize,
}

impl MtpKvPool {
    pub fn new(
        config: &ModelConfig,
        max_batch: usize,
        snapshot_count: usize,
        pages_per_seq: usize,
        kv_precision: KvPrecision,
        unified: bool,
    ) -> Result<Option<Self>> {
        let layout = config.state_layout();
        let Some(spec) = layout.layers.iter().find_map(|l| match l {
            HybridLayerState::PagedKv(s) => Some(s),
            HybridLayerState::Recurrent(_) => None,
        }) else {
            return Ok(None);
        };
        let max_batch = max_batch.max(1);
        let pages_per_seq = pages_per_seq.max(1);
        let total_slots = max_batch + snapshot_count;
        let tokens_per_slot = pages_per_seq * KV_PAGE_TOKENS;
        let total_tokens = total_slots * tokens_per_slot;

        let capacity = mtp_kv_pool_arena_bytes(
            config,
            max_batch,
            snapshot_count,
            pages_per_seq,
            kv_precision,
        );
        let mut arena = StateArena::new(capacity, unified)?;
        let layer = alloc_paged_kv_layer(
            &mut arena,
            None,
            total_tokens,
            total_tokens,
            spec.kv_heads as usize,
            spec.head_dim as usize,
            spec.indexer_key_dim as usize,
            kv_precision,
            0,
        )?;

        let mut slot_block_tables = Vec::with_capacity(max_batch);
        for slot in 0..max_batch {
            let table = arena.reserve(pages_per_seq * size_of::<u32>())?;
            let base = slot * pages_per_seq;
            let raw: Vec<u8> = (base..base + pages_per_seq)
                .flat_map(|b| (b as u32).to_le_bytes())
                .collect();
            // SAFETY: `table` is sized for `pages_per_seq * 4` bytes and initialized once.
            unsafe {
                table.device_ptr().copy_from_host(&raw)?;
            }
            slot_block_tables.push(table);
        }

        let (kv_token_stride, scale_token_stride) = kv_region_sizes(
            1,
            spec.kv_heads as usize,
            spec.head_dim as usize,
            kv_precision,
        );
        let idx_token_stride = spec.indexer_key_dim as usize * 2;

        Ok(Some(Self {
            arena,
            layer,
            slot_block_tables,
            max_batch,
            tokens_per_slot,
            kv_token_stride,
            scale_token_stride,
            idx_token_stride,
        }))
    }

    pub fn slot_block_table(&self, slot: usize) -> DevicePtr {
        self.slot_block_tables[slot].device_ptr()
    }

    pub fn used_bytes(&self) -> usize {
        self.arena.used_bytes()
    }

    pub fn copy_slot_to_snapshot(
        &self,
        slot: usize,
        snap_idx: usize,
        tokens: usize,
        stream: &Stream,
    ) -> Result<()> {
        self.copy_range(slot, self.max_batch + snap_idx, tokens, stream)
    }

    pub fn copy_snapshot_to_slot(
        &self,
        snap_idx: usize,
        slot: usize,
        tokens: usize,
        stream: &Stream,
    ) -> Result<()> {
        self.copy_range(self.max_batch + snap_idx, slot, tokens, stream)
    }

    fn copy_range(
        &self,
        src_idx: usize,
        dst_idx: usize,
        tokens: usize,
        stream: &Stream,
    ) -> Result<()> {
        let count = tokens.min(self.tokens_per_slot);
        if count == 0 {
            return Ok(());
        }
        let src_tok = src_idx * self.tokens_per_slot;
        let dst_tok = dst_idx * self.tokens_per_slot;
        let kv_bytes = count * self.kv_token_stride;
        let idx_bytes = count * self.idx_token_stride;
        // SAFETY: source and destination ranges are disjoint slots within `self.arena`
        // and stay live while `stream` executes.
        unsafe {
            self.layer
                .k_cache
                .device_ptr()
                .offset(dst_tok * self.kv_token_stride)
                .copy_from_device_async(
                    self.layer
                        .k_cache
                        .device_ptr()
                        .offset(src_tok * self.kv_token_stride),
                    kv_bytes,
                    stream,
                )?;
            self.layer
                .v_cache
                .device_ptr()
                .offset(dst_tok * self.kv_token_stride)
                .copy_from_device_async(
                    self.layer
                        .v_cache
                        .device_ptr()
                        .offset(src_tok * self.kv_token_stride),
                    kv_bytes,
                    stream,
                )?;
            self.layer
                .idx_k_cache
                .device_ptr()
                .offset(dst_tok * self.idx_token_stride)
                .copy_from_device_async(
                    self.layer
                        .idx_k_cache
                        .device_ptr()
                        .offset(src_tok * self.idx_token_stride),
                    idx_bytes,
                    stream,
                )?;
            if self.scale_token_stride > 0 {
                let sc_bytes = count * self.scale_token_stride;
                if let Some(ks) = &self.layer.k_scales {
                    ks.device_ptr()
                        .offset(dst_tok * self.scale_token_stride)
                        .copy_from_device_async(
                            ks.device_ptr().offset(src_tok * self.scale_token_stride),
                            sc_bytes,
                            stream,
                        )?;
                }
                if let Some(vs) = &self.layer.v_scales {
                    vs.device_ptr()
                        .offset(dst_tok * self.scale_token_stride)
                        .copy_from_device_async(
                            vs.device_ptr().offset(src_tok * self.scale_token_stride),
                            sc_bytes,
                            stream,
                        )?;
                }
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn alloc_paged_kv_layer(
    kv_arena: &mut StateArena,
    idx_arena: Option<&mut StateArena>,
    total_tokens: usize,
    idx_entries: usize,
    kv_heads: usize,
    head_dim: usize,
    indexer_key_dim: usize,
    kv_precision: KvPrecision,
    compressed_block_size: u32,
) -> Result<PagedKvLayer> {
    let (kv_bytes, scale_bytes) = kv_region_sizes(total_tokens, kv_heads, head_dim, kv_precision);
    let idx_bytes = idx_entries * indexer_key_dim * 2;
    let k_cache = kv_arena.reserve(kv_bytes)?;
    let v_cache = kv_arena.reserve(kv_bytes)?;
    let k_scales = if scale_bytes > 0 {
        Some(kv_arena.reserve(scale_bytes)?)
    } else {
        None
    };
    let v_scales = if scale_bytes > 0 {
        Some(kv_arena.reserve(scale_bytes)?)
    } else {
        None
    };
    let idx_k_cache = match idx_arena {
        Some(arena) => arena.reserve(idx_bytes)?,
        None => kv_arena.reserve(idx_bytes)?,
    };
    Ok(PagedKvLayer {
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        idx_k_cache,
        kv_precision,
        compressed_block_size,
    })
}

/// Active sequence state slot: GDN recurrent layers + GPU block table indexing
/// into [`PagedKvPool`] + last hidden vector + token history.
pub struct SequenceState {
    arena: StateArena,
    /// Indexed by model `layer_idx` (`Some` for GDN layers, `None` for QSA layers).
    pub layers: Vec<Option<RecurrentLayerState>>,
    /// Per-QSA-layer rolling tail (`(block_tokens - 1) * idx_head_dim` BF16) for incomplete
    /// compressed indexer groups (`seq_len % block_tokens != 0`).
    pub qsa_idx_tails: Vec<Option<Region>>,
    /// Device-resident `u32[max_pages]` mapping logical KV page -> physical page ID.
    pub kv_block_table: Region,
    pub max_pages: usize,
    pub kv_blocks: Vec<u32>,
    /// Official Qwen4 PLE dilated short-conv rolling tail (`Some` when PLE enabled).
    pub ple_conv_tail: Option<Region>,
    pub last_hidden: Region,
    /// Final residual stream `[B * H]` before `hyper_connection_mixer` for official MTP (F20).
    pub last_hidden_stream: Region,
    pub token_history: Vec<u32>,
}

/// Prefix snapshot slot holding ONLY Gated DeltaNet recurrent state + QSA indexer tails +
/// PLE conv tail + `last_hidden` + `token_history` (QSA KV pages remain shared copy-on-write).
pub struct RecurrentSnapshot {
    arena: StateArena,
    pub layers: Vec<Option<RecurrentLayerState>>,
    pub qsa_idx_tails: Vec<Option<Region>>,
    pub ple_conv_tail: Option<Region>,
    pub last_hidden: Region,
    pub last_hidden_stream: Region,
    pub token_history: Vec<u32>,
}

/// Per-GDN-layer backup slot inside [`SpeculativeRollbackRing`].
pub struct GdnLayerBackup {
    pub layer_idx: usize,
    pub conv_tail: Region,
    pub rec_state: Region,
    pub rec_f32_count: u32,
    pub conv_bf16_count: u32,
}

/// Per-layer DFlash verification inputs kept until target acceptance is known.
pub struct GdnReplay {
    pub raw_qkv: Region,
    pub updates: Region,
    pub heads: u32,
    pub channels: u32,
    pub conv_kernel: u32,
}

fn replay_bytes(spec: &ion_model::state::RecurrentSpec, rows: usize) -> (usize, usize) {
    let raw = rows * spec.conv_channels as usize * 2;
    // One key vector, one value delta vector, and one decay per head and position.
    let factors = 2 * spec.key_dim as usize + 1;
    (raw, rows * spec.heads as usize * factors * size_of::<f32>())
}

/// Per-QSA-layer retained BF16 tree K/V/idx_k rows (`MAX_TREE_NODES`) committed after tree acceptance.
pub struct QsaTreeKv {
    pub k: Region,
    pub v: Region,
    pub idx_k: Region,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub idx_dim: u32,
}

/// Holds the PLE tail per verified row. DFlash retains GDN update factors for
/// accepted-prefix replay (and `MAX_TREE_NODES` tree verification buffers when enabled).
pub struct SpeculativeRollbackRing {
    arena: StateArena,
    pub steps: Vec<Vec<GdnLayerBackup>>,
    /// Per-step QSA compressed-indexer tail backups `(layer_idx, tail)` for linear speculative rollback.
    pub qsa_idx_tails: Vec<Vec<(usize, Region)>>,
    pub replay: Vec<Option<GdnReplay>>,
    pub ple_conv_tails: Vec<Option<Region>>,
    /// Shared GDN DFS checkpoint stack (`MAX_TREE_CHECKPOINTS` slots) for `M<=16` tree verification.
    pub tree_gdn_checkpoints: Option<Region>,
    /// Per-layer BF16 K/V/idx_k rows retained during tree verification for post-accept KV commit.
    pub tree_qsa_kv: Vec<Option<QsaTreeKv>>,
    /// Layer-0 PLE dilated conv inputs (`[MAX_TREE_NODES, B * H]` BF16) retained for post-accept tail commit.
    pub tree_ple_in: Option<Region>,
}

impl SpeculativeRollbackRing {
    pub fn new(
        config: &ModelConfig,
        max_steps: usize,
        unified: bool,
        replay_gdn: bool,
    ) -> Result<Self> {
        let layout = config.state_layout();
        let steps_n = max_steps.max(1);
        let tree_rows = if replay_gdn {
            steps_n.max(ion_kernels::ops::MAX_TREE_NODES)
        } else {
            steps_n
        };
        let ple_tail_raw = ple_conv_tail_bytes(config);
        let capacity = rollback_ring_arena_bytes(config, steps_n, replay_gdn);
        let mut arena = StateArena::new(capacity, unified)?;
        let mut steps = Vec::with_capacity(steps_n);
        let mut qsa_idx_tails = Vec::with_capacity(steps_n);
        let mut ple_conv_tails = Vec::with_capacity(steps_n);
        let mut replay = Vec::new();
        let mut tree_qsa_kv = Vec::new();
        let mut tree_gdn_checkpoints = None;
        let mut tree_ple_in = None;
        if replay_gdn {
            let mut max_gdn_state_bytes = 0usize;
            for layer in &layout.layers {
                match layer {
                    HybridLayerState::Recurrent(spec) => {
                        let (raw, factors) = replay_bytes(spec, tree_rows);
                        replay.push(Some(GdnReplay {
                            raw_qkv: arena.reserve(raw)?,
                            updates: arena.reserve(factors)?,
                            heads: spec.heads,
                            channels: spec.conv_channels,
                            conv_kernel: spec.conv_kernel,
                        }));
                        tree_qsa_kv.push(None);
                        if spec.key_dim == 128 && spec.value_dim == 128 {
                            max_gdn_state_bytes = max_gdn_state_bytes
                                .max(spec.heads as usize * 128 * 128 * size_of::<f32>());
                        }
                    }
                    HybridLayerState::PagedKv(spec) => {
                        replay.push(None);
                        let kv_bytes =
                            tree_rows * spec.kv_heads as usize * spec.head_dim as usize * 2;
                        let idx_bytes = tree_rows * spec.indexer_key_dim as usize * 2;
                        tree_qsa_kv.push(Some(QsaTreeKv {
                            k: arena.reserve(kv_bytes)?,
                            v: arena.reserve(kv_bytes)?,
                            idx_k: arena.reserve(idx_bytes)?,
                            kv_heads: spec.kv_heads,
                            head_dim: spec.head_dim,
                            idx_dim: spec.indexer_key_dim,
                        }));
                    }
                }
            }
            if max_gdn_state_bytes > 0 {
                tree_gdn_checkpoints = Some(
                    arena.reserve(ion_kernels::ops::MAX_TREE_CHECKPOINTS * max_gdn_state_bytes)?,
                );
            }
            if ple_tail_raw > 0 {
                let ple_in_bytes =
                    tree_rows * config.hyper_branches as usize * config.hidden_size as usize * 2;
                tree_ple_in = Some(arena.reserve(ple_in_bytes)?);
            }
        }
        for _ in 0..steps_n {
            let mut layer_backups = Vec::new();
            let mut idx_tail_backups = Vec::new();
            for (layer_idx, layer) in layout.layers.iter().enumerate() {
                if !replay_gdn && let HybridLayerState::Recurrent(spec) = layer {
                    let conv_bf16_count = spec.conv_channels * spec.conv_kernel.saturating_sub(1);
                    let rec_f32_count = spec.heads * spec.key_dim * spec.value_dim;
                    let conv_tail = arena.reserve(conv_bf16_count as usize * 2)?;
                    let rec_state = arena.reserve(rec_f32_count as usize * 4)?;
                    layer_backups.push(GdnLayerBackup {
                        layer_idx,
                        conv_tail,
                        rec_state,
                        rec_f32_count,
                        conv_bf16_count,
                    });
                }
                let qsa_tail = qsa_idx_tail_bytes_for_layer(&config.layers[layer_idx]);
                if qsa_tail > 0 {
                    idx_tail_backups.push((layer_idx, arena.reserve(qsa_tail)?));
                }
            }
            steps.push(layer_backups);
            qsa_idx_tails.push(idx_tail_backups);
            let ple_tail = if ple_tail_raw > 0 {
                Some(arena.reserve(ple_tail_raw)?)
            } else {
                None
            };
            ple_conv_tails.push(ple_tail);
        }
        Ok(Self {
            arena,
            steps,
            qsa_idx_tails,
            replay,
            ple_conv_tails,
            tree_gdn_checkpoints,
            tree_qsa_kv,
            tree_ple_in,
        })
    }

    pub fn used_bytes(&self) -> usize {
        self.arena.used_bytes()
    }
}

impl SequenceState {
    pub fn new(
        config: &ModelConfig,
        max_context: usize,
        max_pages: usize,
        unified: bool,
        stream: &Stream,
    ) -> Result<Self> {
        let layout = config.state_layout();
        let max_pages = max_pages.max(1);
        let ple_tail_raw = ple_conv_tail_bytes(config);
        let capacity = sequence_state_arena_bytes(config, max_pages);
        let mut arena = StateArena::new(capacity, unified)?;
        let last_hidden = arena.reserve(config.hidden_size as usize * 2)?;
        last_hidden.zero_async(stream)?;
        let last_hidden_stream =
            arena.reserve(config.hyper_branches as usize * config.hidden_size as usize * 2)?;
        last_hidden_stream.zero_async(stream)?;
        let ple_conv_tail = if ple_tail_raw > 0 {
            let r = arena.reserve(ple_tail_raw)?;
            r.zero_async(stream)?;
            Some(r)
        } else {
            None
        };
        let kv_block_table = arena.reserve(max_pages * size_of::<u32>())?;
        kv_block_table.zero_async(stream)?;
        let layers = alloc_recurrent_layers(&mut arena, &layout.layers, stream)?;
        let qsa_idx_tails = alloc_qsa_idx_tails(&mut arena, config, stream)?;

        Ok(Self {
            arena,
            layers,
            qsa_idx_tails,
            kv_block_table,
            max_pages,
            kv_blocks: Vec::with_capacity(max_pages),
            ple_conv_tail,
            last_hidden,
            last_hidden_stream,
            token_history: Vec::with_capacity(max_context.min(4096)),
        })
    }

    pub fn pos(&self) -> usize {
        self.token_history.len()
    }

    pub fn used_bytes(&self) -> usize {
        self.arena.used_bytes()
    }

    pub fn kv_capacity_tokens(&self) -> usize {
        self.kv_blocks.len() * KV_PAGE_TOKENS
    }

    /// Uploads physical KV block IDs for this sequence into `kv_block_table`.
    pub fn set_kv_blocks(&mut self, blocks: &[u32], total_pool_blocks: usize) -> Result<()> {
        if blocks.len() > self.max_pages {
            return Err(EngineError::DoesNotFit {
                what: "sequence KV block table",
                needed: blocks.len() as u64,
                available: self.max_pages as u64,
            });
        }
        for &b in blocks {
            if (b as usize) >= total_pool_blocks {
                return Err(EngineError::DoesNotFit {
                    what: "GPU paged KV pool block id",
                    needed: u64::from(b) + 1,
                    available: total_pool_blocks as u64,
                });
            }
        }
        self.kv_blocks.clear();
        self.kv_blocks.extend_from_slice(blocks);
        if !blocks.is_empty() {
            let mut raw = Vec::with_capacity(blocks.len() * 4);
            for &b in blocks {
                raw.extend_from_slice(&b.to_le_bytes());
            }
            // SAFETY: `kv_block_table` holds `max_pages * 4` bytes and `copy_from_host`
            // synchronizes across the context so non-blocking streams observe the table.
            unsafe {
                self.kv_block_table.device_ptr().copy_from_host(&raw)?;
            }
        }
        Ok(())
    }

    /// Resets recurrent state matrices, conv tails, and sequence history on `stream`.
    pub fn reset(&mut self, stream: &Stream) -> Result<()> {
        for layer in self.layers.iter().flatten() {
            layer.conv_tail.zero_async(stream)?;
            layer.rec_state.zero_async(stream)?;
        }
        for tail in self.qsa_idx_tails.iter().flatten() {
            tail.zero_async(stream)?;
        }
        if let Some(tail) = &self.ple_conv_tail {
            tail.zero_async(stream)?;
        }
        self.last_hidden.zero_async(stream)?;
        self.last_hidden_stream.zero_async(stream)?;
        self.token_history.clear();
        Ok(())
    }
}

impl RecurrentSnapshot {
    pub fn new(config: &ModelConfig, unified: bool, stream: &Stream) -> Result<Self> {
        let layout = config.state_layout();
        let ple_tail_raw = ple_conv_tail_bytes(config);
        let capacity = recurrent_snapshot_arena_bytes(config);
        let mut arena = StateArena::new(capacity, unified)?;
        let last_hidden = arena.reserve(config.hidden_size as usize * 2)?;
        last_hidden.zero_async(stream)?;
        let last_hidden_stream =
            arena.reserve(config.hyper_branches as usize * config.hidden_size as usize * 2)?;
        last_hidden_stream.zero_async(stream)?;
        let ple_conv_tail = if ple_tail_raw > 0 {
            let r = arena.reserve(ple_tail_raw)?;
            r.zero_async(stream)?;
            Some(r)
        } else {
            None
        };
        let layers = alloc_recurrent_layers(&mut arena, &layout.layers, stream)?;
        let qsa_idx_tails = alloc_qsa_idx_tails(&mut arena, config, stream)?;

        Ok(Self {
            arena,
            layers,
            qsa_idx_tails,
            ple_conv_tail,
            last_hidden,
            last_hidden_stream,
            token_history: Vec::new(),
        })
    }

    pub fn used_bytes(&self) -> usize {
        self.arena.used_bytes()
    }

    /// Captures ONLY GDN recurrent state + QSA indexer tails + PLE conv tail + `last_hidden` +
    /// `token_history` from `src`. QSA KV pages remain in place inside [`PagedKvPool`].
    pub fn save_from(&mut self, src: &SequenceState, stream: &Stream) -> Result<()> {
        copy_recurrent_layers(&self.layers, &src.layers, stream)?;
        copy_optional_regions(&self.qsa_idx_tails, &src.qsa_idx_tails, stream)?;
        // SAFETY: both arenas remain live on `stream`.
        unsafe {
            if let (Some(d), Some(s)) = (&self.ple_conv_tail, &src.ple_conv_tail) {
                d.copy_from_region_async(s, s.bytes(), stream)?;
            }
            self.last_hidden.copy_from_region_async(
                &src.last_hidden,
                src.last_hidden.bytes(),
                stream,
            )?;
            self.last_hidden_stream.copy_from_region_async(
                &src.last_hidden_stream,
                src.last_hidden_stream.bytes(),
                stream,
            )?;
        }
        self.token_history.clear();
        self.token_history.extend_from_slice(&src.token_history);
        Ok(())
    }

    /// Restores ONLY GDN recurrent state + QSA indexer tails + PLE conv tail + `last_hidden` +
    /// prefix `token_history` into `dst`. Caller binds shared physical QSA KV pages via
    /// [`SequenceState::set_kv_blocks`].
    pub fn restore_into(
        &self,
        dst: &mut SequenceState,
        prefix_len: usize,
        stream: &Stream,
    ) -> Result<()> {
        let copy_len = prefix_len.min(self.token_history.len());
        copy_recurrent_layers(&dst.layers, &self.layers, stream)?;
        copy_optional_regions(&dst.qsa_idx_tails, &self.qsa_idx_tails, stream)?;
        // SAFETY: both arenas remain live on `stream`.
        unsafe {
            if let (Some(d), Some(s)) = (&dst.ple_conv_tail, &self.ple_conv_tail) {
                d.copy_from_region_async(s, s.bytes(), stream)?;
            }
            dst.last_hidden.copy_from_region_async(
                &self.last_hidden,
                self.last_hidden.bytes(),
                stream,
            )?;
            dst.last_hidden_stream.copy_from_region_async(
                &self.last_hidden_stream,
                self.last_hidden_stream.bytes(),
                stream,
            )?;
        }
        dst.token_history.clear();
        dst.token_history
            .extend_from_slice(&self.token_history[..copy_len]);
        Ok(())
    }
}

fn qsa_idx_tail_bytes_for_layer(layer: &ion_model::LayerSpec) -> usize {
    match &layer.mixer {
        ion_model::MixerSpec::SparseAttention { indexer, .. } if indexer.block_tokens > 1 => {
            (indexer.block_tokens as usize - 1) * indexer.head_dim as usize * 2
        }
        _ => 0,
    }
}

fn estimate_qsa_idx_tail_bytes(config: &ModelConfig) -> usize {
    config
        .layers
        .iter()
        .map(qsa_idx_tail_bytes_for_layer)
        .filter(|&b| b > 0)
        .map(align_up)
        .sum()
}

fn alloc_qsa_idx_tails(
    arena: &mut StateArena,
    config: &ModelConfig,
    stream: &Stream,
) -> Result<Vec<Option<Region>>> {
    let mut out = Vec::with_capacity(config.layers.len());
    for layer in &config.layers {
        let bytes = qsa_idx_tail_bytes_for_layer(layer);
        if bytes > 0 {
            let r = arena.reserve(bytes)?;
            r.zero_async(stream)?;
            out.push(Some(r));
        } else {
            out.push(None);
        }
    }
    Ok(out)
}

fn copy_optional_regions(
    dst: &[Option<Region>],
    src: &[Option<Region>],
    stream: &Stream,
) -> Result<()> {
    for (d_opt, s_opt) in dst.iter().zip(src.iter()) {
        if let (Some(d), Some(s)) = (d_opt, s_opt) {
            // SAFETY: both arenas remain live while `stream` executes.
            unsafe {
                d.copy_from_region_async(s, s.bytes(), stream)?;
            }
        }
    }
    Ok(())
}

fn ple_conv_tail_bytes(config: &ModelConfig) -> usize {
    let Some(ple) = &config.ple else {
        return 0;
    };
    let state_len = ple.conv_kernel.saturating_sub(1) as usize * ple.ngram_size.max(1) as usize;
    state_len * config.hyper_branches as usize * config.hidden_size as usize * 2
}

fn alloc_recurrent_layers(
    arena: &mut StateArena,
    layers_spec: &[HybridLayerState],
    stream: &Stream,
) -> Result<Vec<Option<RecurrentLayerState>>> {
    let mut layers = Vec::with_capacity(layers_spec.len());
    for layer in layers_spec {
        match layer {
            HybridLayerState::Recurrent(spec) => {
                let conv_bytes =
                    spec.conv_channels as usize * (spec.conv_kernel.saturating_sub(1)) as usize * 2;
                let state_bytes =
                    spec.heads as usize * spec.key_dim as usize * spec.value_dim as usize * 4;
                let conv_tail = arena.reserve(conv_bytes)?;
                let rec_state = arena.reserve(state_bytes)?;
                conv_tail.zero_async(stream)?;
                rec_state.zero_async(stream)?;
                layers.push(Some(RecurrentLayerState {
                    conv_tail,
                    rec_state,
                }));
            }
            HybridLayerState::PagedKv(_) => layers.push(None),
        }
    }
    Ok(layers)
}

fn copy_recurrent_layers(
    dst: &[Option<RecurrentLayerState>],
    src: &[Option<RecurrentLayerState>],
    stream: &Stream,
) -> Result<()> {
    for (d_opt, s_opt) in dst.iter().zip(src.iter()) {
        if let (Some(d), Some(s)) = (d_opt, s_opt) {
            // SAFETY: both recurrent arenas remain live while `stream` executes.
            unsafe {
                d.conv_tail
                    .copy_from_region_async(&s.conv_tail, s.conv_tail.bytes(), stream)?;
                d.rec_state
                    .copy_from_region_async(&s.rec_state, s.rec_state.bytes(), stream)?;
            }
        }
    }
    Ok(())
}

fn kv_region_sizes(
    total_tokens: usize,
    kv_heads: usize,
    head_dim: usize,
    precision: KvPrecision,
) -> (usize, usize) {
    match precision {
        KvPrecision::Bf16 => (total_tokens * kv_heads * head_dim * 2, 0),
        KvPrecision::Fp8 => (
            total_tokens * kv_heads * head_dim,
            total_tokens * kv_heads * 4,
        ),
        KvPrecision::Nvfp4 => (
            total_tokens * kv_heads * head_dim.div_ceil(2),
            total_tokens * kv_heads * head_dim.div_ceil(16),
        ),
    }
}

fn align_up(bytes: usize) -> usize {
    bytes.max(ALIGN).div_ceil(ALIGN) * ALIGN
}

fn estimate_recurrent_bytes(layers: &[HybridLayerState]) -> usize {
    let mut total = 0usize;
    for layer in layers {
        if let HybridLayerState::Recurrent(spec) = layer {
            let conv =
                spec.conv_channels as usize * (spec.conv_kernel.saturating_sub(1)) as usize * 2;
            let mat = spec.heads as usize * spec.key_dim as usize * spec.value_dim as usize * 4;
            total += align_up(conv) + align_up(mat);
        }
    }
    total + 16 * ALIGN
}

fn paged_kv_layer_split_bytes(
    total_tokens: usize,
    idx_entries: usize,
    kv_heads: usize,
    head_dim: usize,
    indexer_key_dim: usize,
    kv_precision: KvPrecision,
) -> (usize, usize) {
    let (kv, sc) = kv_region_sizes(total_tokens, kv_heads, head_dim, kv_precision);
    let idx = idx_entries * indexer_key_dim * 2;
    let mut kv_total = 2 * align_up(kv);
    if sc > 0 {
        kv_total += 2 * align_up(sc);
    }
    (kv_total, align_up(idx))
}

#[derive(Clone, Debug)]
struct PagedKvMemoryLayout {
    /// Aligned K/V and scale bytes for the first N QSA layers, starting with zero.
    kv_prefix_bytes: Vec<usize>,
    indexer_bytes: usize,
}

impl PagedKvMemoryLayout {
    fn compute(
        config: &ModelConfig,
        total_blocks: usize,
        kv_precision: KvPrecision,
        compressed_indexer: bool,
    ) -> Self {
        let total_tokens = total_blocks.max(1) * KV_PAGE_TOKENS;
        let layout = config.state_layout();
        let mut kv_prefix_bytes = vec![0];
        let mut kv_total = 0;
        let mut indexer_bytes = 0;
        for (layer_idx, layer) in layout.layers.iter().enumerate() {
            if let HybridLayerState::PagedKv(spec) = layer {
                let idx_entries = if compressed_indexer {
                    match &config.layers[layer_idx].mixer {
                        ion_model::MixerSpec::SparseAttention { indexer, .. }
                            if indexer.block_tokens > 1 =>
                        {
                            total_tokens / indexer.block_tokens as usize
                        }
                        _ => total_tokens,
                    }
                } else {
                    total_tokens
                };
                let (kv_b, idx_b) = paged_kv_layer_split_bytes(
                    total_tokens,
                    idx_entries,
                    spec.kv_heads as usize,
                    spec.head_dim as usize,
                    spec.indexer_key_dim as usize,
                    kv_precision,
                );
                kv_total += kv_b;
                kv_prefix_bytes.push(kv_total);
                indexer_bytes += idx_b;
            }
        }
        Self {
            kv_prefix_bytes,
            indexer_bytes,
        }
    }

    fn arena_bytes(&self, residency: KvResidency) -> (usize, usize) {
        const POOL_PADDING: usize = 16 * ALIGN;
        let total_kv_bytes = self.kv_prefix_bytes[self.kv_prefix_bytes.len() - 1];
        let device_kv_bytes = match residency {
            KvResidency::Vram | KvResidency::Unified => {
                return (total_kv_bytes + self.indexer_bytes + 2 * POOL_PADDING, 0);
            }
            KvResidency::PinnedHostWithVramIndexer => 0,
            KvResidency::SplitWithVramIndexer { vram_layers } => self.kv_prefix_bytes[vram_layers],
        };
        (
            device_kv_bytes + self.indexer_bytes + POOL_PADDING,
            total_kv_bytes - device_kv_bytes + POOL_PADDING,
        )
    }
}

fn mtp_kv_pool_arena_bytes(
    config: &ModelConfig,
    max_batch: usize,
    snapshot_count: usize,
    pages_per_seq: usize,
    kv_precision: KvPrecision,
) -> usize {
    let layout = config.state_layout();
    let Some(spec) = layout.layers.iter().find_map(|l| match l {
        HybridLayerState::PagedKv(s) => Some(s),
        HybridLayerState::Recurrent(_) => None,
    }) else {
        return 0;
    };
    let max_batch = max_batch.max(1);
    let pages_per_seq = pages_per_seq.max(1);
    let total_tokens = (max_batch + snapshot_count) * pages_per_seq * KV_PAGE_TOKENS;
    let (kv_b, idx_b) = paged_kv_layer_split_bytes(
        total_tokens,
        total_tokens,
        spec.kv_heads as usize,
        spec.head_dim as usize,
        spec.indexer_key_dim as usize,
        kv_precision,
    );
    let table_bytes = max_batch * align_up(pages_per_seq * size_of::<u32>());
    (kv_b + idx_b + table_bytes + 16 * ALIGN).max(ALIGN)
}

fn recurrent_snapshot_arena_bytes(config: &ModelConfig) -> usize {
    let layout = config.state_layout();
    let hidden_bytes = align_up(config.hidden_size as usize * 2);
    let stream_bytes = align_up(config.hyper_branches as usize * config.hidden_size as usize * 2);
    let ple_tail_raw = ple_conv_tail_bytes(config);
    let ple_tail_bytes = if ple_tail_raw > 0 {
        align_up(ple_tail_raw)
    } else {
        0
    };
    let qsa_idx_tail_bytes = estimate_qsa_idx_tail_bytes(config);
    (estimate_recurrent_bytes(&layout.layers)
        + qsa_idx_tail_bytes
        + hidden_bytes
        + stream_bytes
        + ple_tail_bytes)
        .max(ALIGN)
}

fn sequence_state_arena_bytes(config: &ModelConfig, max_pages: usize) -> usize {
    let table_bytes = align_up(max_pages.max(1) * size_of::<u32>());
    (recurrent_snapshot_arena_bytes(config) + table_bytes).max(ALIGN)
}

fn rollback_ring_arena_bytes(config: &ModelConfig, max_steps: usize, replay_gdn: bool) -> usize {
    let layout = config.state_layout();
    let steps_n = max_steps.max(1);
    let qsa_tail_step = estimate_qsa_idx_tail_bytes(config);
    if replay_gdn {
        let tree_rows = steps_n.max(ion_kernels::ops::MAX_TREE_NODES);
        let mut bytes = steps_n * qsa_tail_step;
        let mut max_gdn_state_bytes = 0usize;
        for layer in &layout.layers {
            match layer {
                HybridLayerState::Recurrent(spec) => {
                    let (raw, factors) = replay_bytes(spec, tree_rows);
                    bytes += align_up(raw) + align_up(factors);
                    if spec.key_dim == 128 && spec.value_dim == 128 {
                        max_gdn_state_bytes = max_gdn_state_bytes
                            .max(spec.heads as usize * 128 * 128 * size_of::<f32>());
                    }
                }
                HybridLayerState::PagedKv(spec) => {
                    let kv_bytes = tree_rows * spec.kv_heads as usize * spec.head_dim as usize * 2;
                    let idx_bytes = tree_rows * spec.indexer_key_dim as usize * 2;
                    bytes += 2 * align_up(kv_bytes) + align_up(idx_bytes);
                }
            }
        }
        if max_gdn_state_bytes > 0 {
            bytes += align_up(ion_kernels::ops::MAX_TREE_CHECKPOINTS * max_gdn_state_bytes);
        }
        let ple = ple_conv_tail_bytes(config);
        if ple != 0 {
            bytes += steps_n * align_up(ple);
            let ple_in_bytes =
                tree_rows * config.hyper_branches as usize * config.hidden_size as usize * 2;
            bytes += align_up(ple_in_bytes);
        }
        return (bytes + 8 * ALIGN).max(ALIGN);
    }
    let mut per_step_bytes = qsa_tail_step;
    for layer in &layout.layers {
        if let HybridLayerState::Recurrent(spec) = layer {
            let conv =
                spec.conv_channels as usize * (spec.conv_kernel.saturating_sub(1)) as usize * 2;
            let mat = spec.heads as usize * spec.key_dim as usize * spec.value_dim as usize * 4;
            per_step_bytes += align_up(conv) + align_up(mat);
        }
    }
    let ple_tail_raw = ple_conv_tail_bytes(config);
    if ple_tail_raw > 0 {
        per_step_bytes += align_up(ple_tail_raw);
    }
    (per_step_bytes * steps_n + 8 * ALIGN).max(ALIGN)
}
