//! Qwen4-MoE GPU forward pass, fused M2 kernels, native M3 FP8/NVFP4/AWQ
//! dispatch, quantized QSA KV cache, tiered MoE expert slot cache, CUDA Graph
//! capture/replay, async PLE overlap, and GPU token sampling.

mod batched_decode;
mod capture;
mod decode;
mod dflash_target;
mod gdn;
mod hyperconn;
mod layer;
mod linear;
mod memory;
mod moe;
mod mtp;
mod ple;
mod prefill;
mod qsa;
mod sampling;
mod spec_sample;
mod tree_verify;
mod verify;

use std::collections::HashMap;

use dflash_target::DflashTarget;

use ion_hal::{CudaGraph, Event, MemoryBackend, Region, Stream, TieredHostOffload};

use ion_kernels::KernelOps;

use ion_model::{Model, ModelConfig};

use linear::LinearDispatcher;

use ple::{PleAsyncRing, PleSource, validate_ple_table};

use crate::cache::{KvBlockId, StateSnapshotId};
use crate::error::{EngineError, Result};
use crate::plan::{ExecutionPlan, KvPrecision, Pool};
use crate::scheduler::SequenceId;

use super::expert_cache::{ExpertCacheStats, TieredExpertCache};
use super::scratch::ForwardScratch;
use super::state::{
    MtpKvPool, PagedKvPool, PinnedU32Upload, RecurrentSnapshot, SequenceState,
    SpeculativeRollbackRing, StateMemoryLayout,
};
use super::weights::{LoadedWeights, MtpWeights, detect_model_prefix};

pub(crate) use sampling::{filtered_probs, sample_from_probs, uniform_f32};

const DEFAULT_SCRATCH_CHUNK: usize = 512;
const PLE_ALIGN: usize = 256;
const MAX_VERIFY_TOKENS: usize = 64;
const _: () = assert!(MAX_VERIFY_TOKENS * size_of::<u32>() <= PLE_ALIGN);

/// Pinned host staging for non-blocking async HtoD of decode and verify inputs
/// (`token_id`, `decode_pos`, and `TreeVerifyMeta`) prior to `cuGraphLaunch`,
/// plus a pinned DtoH readout slot for tree-verify results.
struct DecodeInputStaging {
    arena: TieredHostOffload,
    tok_pinned: Region,
    pos_pinned: Region,
    meta_pinned: Region,
    seed_pinned: Region,
    verify_result_pinned: Region,
    upload_done: Event,
    in_flight: bool,
}

impl DecodeInputStaging {
    fn new() -> Result<Self> {
        let meta_size = size_of::<ion_kernels::ops::TreeVerifyMeta>().next_multiple_of(PLE_ALIGN);
        let mut arena = TieredHostOffload::new(5 * PLE_ALIGN + meta_size)?;
        let tok_pinned = arena.reserve(PLE_ALIGN, PLE_ALIGN)?;
        let pos_pinned = arena.reserve(PLE_ALIGN, PLE_ALIGN)?;
        let meta_pinned = arena.reserve(meta_size, PLE_ALIGN)?;
        let seed_pinned = arena.reserve(PLE_ALIGN, PLE_ALIGN)?;
        let verify_result_pinned = arena.reserve(PLE_ALIGN, PLE_ALIGN)?;
        Ok(Self {
            arena,
            tok_pinned,
            pos_pinned,
            meta_pinned,
            seed_pinned,
            verify_result_pinned,
            upload_done: Event::new_sync_only()?,
            in_flight: false,
        })
    }

    fn read_verify_result_on_stream(
        &self,
        src: &Region,
        dst: &mut [u8],
        stream: &Stream,
    ) -> Result<()> {
        // SAFETY: `verify_result_pinned` is page-locked and exclusively owned by `self`;
        // `stream.synchronize()` completes the DMA before copying out.
        unsafe {
            self.verify_result_pinned
                .copy_from_region_async(src, dst.len(), stream)?;
        }
        stream.synchronize()?;
        unsafe {
            self.verify_result_pinned.read_host_mapped(dst)?;
        }
        Ok(())
    }

    fn upload_async(
        &mut self,
        token_bytes: &[u8],
        pos: u32,
        dst_tok: &Region,
        dst_pos: &Region,
        stream: &Stream,
    ) -> Result<()> {
        if self.in_flight {
            self.upload_done.synchronize()?;
            self.in_flight = false;
        }
        // SAFETY: `upload_done` completed so no DMA reads `tok_pinned` or `pos_pinned`.
        unsafe {
            self.tok_pinned.write_host_mapped(token_bytes)?;
            self.pos_pinned.write_host_mapped(&pos.to_le_bytes())?;
            dst_tok.copy_from_region_async(&self.tok_pinned, token_bytes.len(), stream)?;
            dst_pos.copy_from_region_async(&self.pos_pinned, 4, stream)?;
        }
        self.upload_done.record(stream)?;
        self.in_flight = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_tree_async(
        &mut self,
        token_bytes: &[u8],
        pos: u32,
        meta_bytes: &[u8],
        sample_seed: u64,
        dst_tok: &Region,
        dst_pos: &Region,
        dst_meta: &Region,
        dst_seed: &Region,
        stream: &Stream,
    ) -> Result<()> {
        if self.in_flight {
            self.upload_done.synchronize()?;
            self.in_flight = false;
        }
        // SAFETY: `upload_done` completed so no DMA reads the staging slots.
        unsafe {
            self.tok_pinned.write_host_mapped(token_bytes)?;
            self.pos_pinned.write_host_mapped(&pos.to_le_bytes())?;
            self.meta_pinned.write_host_mapped(meta_bytes)?;
            self.seed_pinned
                .write_host_mapped(&sample_seed.to_le_bytes())?;
            dst_tok.copy_from_region_async(&self.tok_pinned, token_bytes.len(), stream)?;
            dst_pos.copy_from_region_async(&self.pos_pinned, 4, stream)?;
            dst_meta.copy_from_region_async(&self.meta_pinned, meta_bytes.len(), stream)?;
            dst_seed.copy_from_region_async(&self.seed_pinned, 8, stream)?;
        }
        self.upload_done.record(stream)?;
        self.in_flight = true;
        Ok(())
    }

    fn used_bytes(&self) -> usize {
        self.arena.used_bytes()
    }
}

/// Captured CUDA Graph(s) for steady-state batch-1 decode.
enum CapturedDecodeGraph {
    Single(CudaGraph),
    SplitPle {
        pre_ple: CudaGraph,
        post_ple: CudaGraph,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct VerifyTreeTailKey {
    ple_split: bool,
    pub(super) greedy: bool,
    pub(super) temp_bits: u32,
    pub(super) top_k: u32,
    pub(super) top_p_bits: u32,
    pub(super) use_typical: bool,
    pub(super) kv_staged: bool,
}

#[derive(Default)]
struct DecodeGraphCache {
    /// Indexed by `usize::from(kv_staged)`: `[0]` = all-hot VRAM KV, `[1]` = staged cold KV.
    greedy: [Option<CapturedDecodeGraph>; 2],
    logits: [Option<CapturedDecodeGraph>; 2],
    verify: [Option<CudaGraph>; 2],
    verify_warmed: bool,
    verify_tree_pre_ple: [Option<CudaGraph>; 2],
    verify_tree_tail: Option<(VerifyTreeTailKey, CudaGraph)>,
    verify_tree_warmed: bool,
}

impl DecodeGraphCache {
    fn clear(&mut self) {
        self.greedy = [None, None];
        self.logits = [None, None];
        self.verify = [None, None];
        self.verify_warmed = false;
        self.verify_tree_pre_ple = [None, None];
        self.verify_tree_tail = None;
        self.verify_tree_warmed = false;
    }
}

/// A single captured layer activation or logit tensor for golden-logit verification.
#[derive(Clone, Debug)]
pub struct CapturedTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub data_f32: Vec<f32>,
}

/// Opt-in MoE expert routing policy seam (default: [`RoutingPolicy::ExactTopK`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RoutingPolicy {
    /// Exact stock model top-k routing.
    #[default]
    ExactTopK,
    /// Keeps at least `min_experts` top slots and drops tail slots whose router probability
    /// falls below `threshold * top1_prob`, skipping their expert weight loads.
    AdaptiveThreshold { threshold: f32, min_experts: u32 },
}

/// Output of one batched speculative target verification forward pass (M5).
pub struct SpeculativeVerifyResult {
    /// Target greedy argmax tokens for each verified position `0..N` (always populated).
    pub argmax_tokens: Vec<u32>,
    /// Full FP32 logits `[N, vocab_size]` when stochastic rejection sampling is active.
    pub logits_f32: Option<Vec<f32>>,
    /// Sequence token history length before verification started (`P`).
    pub base_pos: usize,
}

/// Owns loaded weights, CUDA kernel modules, quantized `LinearBackend`s,
/// scratch buffers, async PLE copy ring, tiered expert cache, captured decode
/// graphs, multi-sequence hybrid state slots, GPU prefix snapshot slots, and
/// optional speculative GDN rollback ring.
pub struct Qwen4Runtime {
    dflash: Option<DflashTarget>,
    model: Model,
    config: ModelConfig,
    kv_precision: KvPrecision,
    weights: LoadedWeights,
    expert_cache: Option<TieredExpertCache>,
    ops: KernelOps,
    linear: LinearDispatcher,
    stream: Stream,
    scratch: ForwardScratch,
    /// Shared physical GPU KV + indexer cache pool indexed by 64-token page IDs (F21).
    kv_pool: PagedKvPool,
    /// Persistent per-sequence + per-snapshot single-layer KV pool for official `mtp.layers.0` (F20).
    mtp_kv_pool: Option<MtpKvPool>,
    pages_per_seq: usize,
    /// Per-slot GDN recurrent state + GPU KV block table (`0..max_batch`). Slot 0 backs single-sequence helpers.
    slots: Vec<SequenceState>,
    slot_map: HashMap<SequenceId, usize>,
    free_slots: Vec<usize>,
    /// Reusable GPU GDN recurrent snapshot slots for M4 prefix caching (KV pages stay shared in `kv_pool`).
    snapshots: Vec<RecurrentSnapshot>,
    /// Per-step GDN snapshot ring for M5 speculative verification rollback.
    spec_ring: Option<SpeculativeRollbackRing>,
    ple_ring: Option<PleAsyncRing>,
    prefill_inputs: [PinnedU32Upload; 2],
    prefill_input_index: usize,
    decode_inputs: DecodeInputStaging,
    graphs: DecodeGraphCache,
    max_context: usize,
    last_logits_rows: usize,
    pending_tiered_ids_per_layer: usize,
    seq_draw_counter: u64,
    slot_draw_counters: Vec<u64>,
    routing_policy: RoutingPolicy,
    acceptance_policy: crate::speculative::AcceptancePolicy,
}

impl Drop for Qwen4Runtime {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        if let Some(ring) = &self.ple_ring {
            let _ = ring.copy_stream.synchronize();
        }
        if let Some(cache) = &mut self.expert_cache {
            let _ = cache.sync_all();
        }
    }
}

impl Qwen4Runtime {
    pub fn new(model: Model, plan: &ExecutionPlan, context_tokens: u64) -> Result<Self> {
        let config = model.architecture.config().clone();
        let prefix = detect_model_prefix(&model);
        let ple_info = validate_ple_table(&model, &config, prefix)?;

        let max_context = (context_tokens.min(config.max_context).max(1)) as usize;
        let max_batch = plan.graph_buckets.last().copied().unwrap_or(1).max(1) as usize;
        let unified = plan.placements.iter().any(|p| p.pool == Pool::Unified);
        let (weights, expert_cache) = LoadedWeights::load(&model, plan)?;
        let mut ops = KernelOps::load()?;
        if let Some(residual_verify) = config.w3_routed_residual_verify() {
            ops.enable_w3(residual_verify)?;
        }
        let linear = LinearDispatcher::new(config.dense_fp4_residual_m8)?;
        let stream = Stream::new()?;
        let scratch_tokens = DEFAULT_SCRATCH_CHUNK.max(max_batch).min(max_context);
        // Prefill projects its final row. Decode and public block verification
        // can each require multiple output rows.
        let logits_rows = max_batch.max(MAX_VERIFY_TOKENS).min(scratch_tokens);
        let stage_kv_precision = plan
            .kv_residency
            .has_pinned_kv()
            .then_some(plan.kv_precision);
        let scratch = ForwardScratch::new(
            &config,
            scratch_tokens,
            max_context,
            logits_rows,
            stage_kv_precision,
        )?;

        // Use the exact same shared state layout calculation as `HardwarePlanner` (F12).
        let has_official_mtp = matches!(weights.mtp, Some(MtpWeights::Official(_)));
        let state_mem = StateMemoryLayout::compute(
            &config,
            max_batch,
            max_context as u64,
            plan.kv_precision,
            plan.speculation_depth,
            has_official_mtp,
            plan.dflash_bytes > 0,
            plan.compressed_indexer,
        );
        let pages_per_seq = state_mem.pages_per_seq;
        let mut slots = Vec::with_capacity(max_batch);
        for _ in 0..max_batch {
            slots.push(SequenceState::new(
                &config,
                max_context,
                pages_per_seq,
                unified,
                &stream,
            )?);
        }
        let free_slots: Vec<usize> = (0..max_batch).rev().collect();
        let snapshot_count = state_mem.snapshot_count;
        let mut snapshots = Vec::with_capacity(snapshot_count);
        for _ in 0..snapshot_count {
            snapshots.push(RecurrentSnapshot::new(&config, unified, &stream)?);
        }
        let total_kv_blocks = state_mem.total_kv_blocks;
        let kv_pool = PagedKvPool::new(
            &config,
            total_kv_blocks,
            plan.kv_precision,
            plan.kv_residency,
            state_mem.compressed_indexer,
        )?;
        // Default disjoint physical page mapping per slot for standalone callers.
        for (slot_idx, slot) in slots.iter_mut().enumerate() {
            let start = slot_idx * pages_per_seq;
            let default_blocks: Vec<u32> =
                (start..start + pages_per_seq).map(|b| b as u32).collect();
            slot.set_kv_blocks(
                &default_blocks,
                total_kv_blocks,
                kv_pool.hot_vram_blocks(),
                &stream,
            )?;
        }

        let spec_ring = if state_mem.effective_spec_depth > 0 {
            Some(SpeculativeRollbackRing::new(
                &config,
                state_mem.effective_spec_depth + 1,
                unified,
                state_mem.replay_gdn,
            )?)
        } else {
            None
        };

        let mtp_kv_pool = if has_official_mtp {
            MtpKvPool::new(
                &config,
                max_batch,
                snapshot_count,
                pages_per_seq,
                plan.kv_precision,
                unified,
            )?
        } else {
            None
        };

        let ple_ring = if weights.unified_ple.is_some() {
            // DGX Spark unified memory runs GPU-side `ion_ple_gather_gpu` directly.
            None
        } else {
            match ple_info {
                Some((source, row_dim)) => {
                    Some(PleAsyncRing::new(source, row_dim, scratch_tokens)?)
                }
                None => None,
            }
        };
        let decode_inputs = DecodeInputStaging::new()?;

        Ok(Self {
            model,
            dflash: None,
            config,
            kv_precision: plan.kv_precision,
            weights,
            expert_cache,
            ops,
            linear,
            stream,
            scratch,
            kv_pool,
            mtp_kv_pool,
            pages_per_seq,
            slots,
            slot_map: HashMap::with_capacity(max_batch),
            free_slots,
            snapshots,
            spec_ring,
            ple_ring,
            prefill_inputs: [
                PinnedU32Upload::new(scratch_tokens)?,
                PinnedU32Upload::new(scratch_tokens)?,
            ],
            prefill_input_index: 0,
            decode_inputs,
            graphs: DecodeGraphCache::default(),
            max_context,
            last_logits_rows: 0,
            pending_tiered_ids_per_layer: 0,
            seq_draw_counter: 0,
            slot_draw_counters: vec![0; max_batch],
            routing_policy: RoutingPolicy::ExactTopK,
            acceptance_policy: crate::speculative::AcceptancePolicy::Exact,
        })
    }

    /// Configures the opt-in MoE [`RoutingPolicy`] seam (clears captured CUDA Graphs on change).
    pub fn set_routing_policy(&mut self, policy: RoutingPolicy) {
        if self.routing_policy != policy {
            self.routing_policy = policy;
            self.graphs.clear();
        }
    }

    /// Configures the opt-in speculative [`crate::speculative::AcceptancePolicy`] seam.
    pub fn set_acceptance_policy(&mut self, policy: crate::speculative::AcceptancePolicy) {
        self.acceptance_policy = policy;
    }

    /// Marks the host PLE mmap as preloaded so hot decode skips redundant `PrefetchVirtualMemory`.
    pub fn set_ple_preloaded(&mut self, preloaded: bool) {
        if let Some(ring) = &mut self.ple_ring
            && let PleSource::Official(official) = &mut ring.source
        {
            official.set_preloaded(preloaded);
        }
    }

    pub fn max_batch(&self) -> usize {
        self.slots.len()
    }

    /// Applies cached per-GPU autotuner winners to the linear backends and
    /// clears any previously captured decode graphs so subsequent decode runs
    /// execute the tuned NVRTC kernels (F23).
    pub fn configure_autotune(
        &mut self,
        device: &ion_hal::DeviceProfile,
        cache: &ion_kernels::autotune::AutotuneCache,
    ) {
        self.linear.configure_autotune(device, cache);
        self.graphs.clear();
    }

    pub fn max_snapshots(&self) -> usize {
        self.snapshots.len()
    }

    pub fn total_kv_blocks(&self) -> usize {
        self.kv_pool.total_blocks()
    }

    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn has_mtp_weights(&self) -> bool {
        self.weights.mtp.is_some()
    }

    pub fn vocab_size(&self) -> u32 {
        self.config.vocab_size
    }

    pub fn token_history(&self, id: SequenceId) -> Option<&[u32]> {
        let &slot = self.slot_map.get(&id)?;
        Some(&self.slots[slot].token_history)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn position(&self) -> usize {
        self.slots[0].pos()
    }

    pub fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_ref().map(TieredExpertCache::stats)
    }

    pub fn reset_expert_cache_stats(&mut self) {
        if let Some(cache) = &mut self.expert_cache {
            cache.reset_stats();
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        if let Some(ring) = &mut self.ple_ring {
            ring.sync_all()?;
        }
        if let Some(cache) = &mut self.expert_cache {
            cache.sync_all()?;
        }
        self.decode_inputs.in_flight = false;
        self.slots[0].reset(&self.stream)?;
        let default_blocks: Vec<u32> = (0..self.pages_per_seq).map(|b| b as u32).collect();
        self.slots[0].set_kv_blocks(
            &default_blocks,
            self.kv_pool.total_blocks(),
            self.kv_pool.hot_vram_blocks(),
            &self.stream,
        )?;
        self.last_logits_rows = 0;
        self.seq_draw_counter = 0;
        self.slot_draw_counters[0] = 0;
        Ok(())
    }

    /// Allocates a hybrid state slot for `id`, resetting its recurrent state
    /// and binding default disjoint physical KV pages until `set_sequence_kv_blocks`
    /// overrides them with shared paged blocks.
    pub fn allocate_sequence(&mut self, id: SequenceId) -> Result<usize> {
        if let Some(&slot) = self.slot_map.get(&id) {
            return Ok(slot);
        }
        let slot = self.free_slots.pop().ok_or(EngineError::DoesNotFit {
            what: "active sequence batch slots",
            needed: (self.slot_map.len() + 1) as u64,
            available: self.slots.len() as u64,
        })?;
        self.slots[slot].reset(&self.stream)?;
        let start = slot * self.pages_per_seq;
        let default_blocks: Vec<u32> = (start..start + self.pages_per_seq)
            .map(|b| b as u32)
            .collect();
        self.slots[slot].set_kv_blocks(
            &default_blocks,
            self.kv_pool.total_blocks(),
            self.kv_pool.hot_vram_blocks(),
            &self.stream,
        )?;
        self.slot_draw_counters[slot] = 0;
        self.slot_map.insert(id, slot);
        Ok(slot)
    }

    /// Binds the physical paged KV block table assigned by `PagedHybridCache`
    /// onto the GPU slot owned by `id` (F21).
    pub fn set_sequence_kv_blocks(&mut self, id: SequenceId, blocks: &[KvBlockId]) -> Result<()> {
        let Some(&slot) = self.slot_map.get(&id) else {
            return Err(EngineError::InvalidSequence(id.0));
        };
        let raw: Vec<u32> = blocks.iter().map(|b| b.0).collect();
        self.slots[slot].set_kv_blocks(
            &raw,
            self.kv_pool.total_blocks(),
            self.kv_pool.hot_vram_blocks(),
            &self.stream,
        )
    }

    /// Copies the first `rem_tokens` (`< KV_PAGE_TOKENS`) KV slots from `src` to `dst`
    /// on the compute stream for copy-on-write exact end-of-turn prefix hits.
    pub fn copy_kv_tail_page(
        &mut self,
        src: KvBlockId,
        dst: KvBlockId,
        rem_tokens: usize,
    ) -> Result<()> {
        self.kv_pool
            .copy_page_prefix(src.0 as usize, dst.0 as usize, rem_tokens, &self.stream)
    }

    /// Returns the exact token history committed in GPU KV + GDN + MTP state for `id`.
    pub fn committed_tokens(&self, id: SequenceId) -> Option<&[u32]> {
        let &slot = self.slot_map.get(&id)?;
        Some(self.slots[slot].token_history.as_slice())
    }

    /// Releases the state slot held by `id`.
    pub fn release_sequence(&mut self, id: SequenceId) {
        if let Some(slot) = self.slot_map.remove(&id) {
            self.free_slots.push(slot);
        }
    }

    /// Saves ONLY the GDN recurrent GPU state of `id` into snapshot slot `snap_id`
    /// (QSA KV pages remain shared copy-on-write in `kv_pool`, F21).
    pub fn save_prefix_snapshot(&mut self, id: SequenceId, snap_id: StateSnapshotId) -> Result<()> {
        let Some(&slot) = self.slot_map.get(&id) else {
            return Err(EngineError::InvalidSequence(id.0));
        };
        let s_idx = snap_id.0 as usize;
        if s_idx >= self.snapshots.len() {
            return Err(EngineError::DoesNotFit {
                what: "GPU prefix snapshot slots",
                needed: (s_idx + 1) as u64,
                available: self.snapshots.len() as u64,
            });
        }
        self.snapshots[s_idx].save_from(&self.slots[slot], &self.stream)?;
        if let Some(df) = &self.dflash {
            df.model
                .copy_context(slot, self.slots.len() + s_idx, &self.stream)?;
        }
        if let Some(mtp_pool) = &self.mtp_kv_pool {
            let copy_tokens = self.slots[slot].pos().saturating_sub(1);
            mtp_pool.copy_slot_to_snapshot(slot, s_idx, copy_tokens, &self.stream)?;
        }
        Ok(())
    }

    /// Restores ONLY the GDN recurrent GPU state for `id` from cached snapshot `snap_id`,
    /// advancing the sequence directly to `prefix_len` without recomputing prefill or
    /// duplicating QSA KV pages (F21).
    pub fn restore_prefix_snapshot(
        &mut self,
        id: SequenceId,
        snap_id: StateSnapshotId,
        prefix_len: usize,
    ) -> Result<()> {
        let Some(&slot) = self.slot_map.get(&id) else {
            return Err(EngineError::InvalidSequence(id.0));
        };
        let s_idx = snap_id.0 as usize;
        if s_idx >= self.snapshots.len() {
            return Err(EngineError::DoesNotFit {
                what: "GPU prefix snapshot slots",
                needed: (s_idx + 1) as u64,
                available: self.snapshots.len() as u64,
            });
        }
        self.snapshots[s_idx].restore_into(&mut self.slots[slot], prefix_len, &self.stream)?;
        if let Some(df) = &self.dflash {
            df.model
                .copy_context(self.slots.len() + s_idx, slot, &self.stream)?;
        }
        if let Some(mtp_pool) = &self.mtp_kv_pool {
            let copy_tokens = prefix_len.saturating_sub(1);
            mtp_pool.copy_snapshot_to_slot(s_idx, slot, copy_tokens, &self.stream)?;
        }
        Ok(())
    }
}
