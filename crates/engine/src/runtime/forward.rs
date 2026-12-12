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
mod prefix_disk;
mod qsa;
mod sampling;
mod spec_sample;
mod tree_verify;
mod verify;

use std::collections::HashMap;
use std::sync::Arc;

use dflash_target::DflashTarget;

use ion_hal::{CudaGraph, Event, MemoryBackend, Region, Stream, TieredHostOffload};

use ion_kernels::KernelOps;

use ion_model::{Model, ModelConfig};

use linear::LinearDispatcher;

use ple::{PleAsyncRing, PleSource, validate_ple_table};

use crate::cache::{KvBlockId, StateSnapshotId};
use crate::error::{EngineError, Result};
use crate::plan::{ExecutionPlan, KvPrecision, Pool};
use crate::scheduler::{LogitOptions, SequenceId};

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

fn scratch_shape(max_batch: usize, max_context: usize) -> (usize, usize) {
    let rows = DEFAULT_SCRATCH_CHUNK.max(max_batch).min(max_context);
    (rows, max_batch.max(MAX_VERIFY_TOKENS).min(rows))
}

pub(crate) fn planned_activation_scratch(
    config: &ion_model::ModelConfig,
    max_batch: usize,
    max_context: usize,
    kv_precision: crate::plan::KvPrecision,
) -> u64 {
    let (rows, logits_rows) = scratch_shape(max_batch, max_context);
    ForwardScratch::planned_capacity(config, rows, max_context, logits_rows, kv_precision) as u64
}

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
    pub(super) bias: bool,
    pub(super) min_p_bits: u32,
    pub(super) use_typical: bool,
    pub(super) kv_staged: bool,
}

#[derive(Default)]
struct DecodeGraphCache {
    prefill: Option<prefill::PrefillGraphs>,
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
        self.prefill = None;
        self.greedy = [None, None];
        self.logits = [None, None];
        self.verify = [None, None];
        self.verify_warmed = false;
        self.verify_tree_pre_ple = [None, None];
        self.verify_tree_tail = None;
        self.verify_tree_warmed = false;
    }
}

#[derive(Clone, Debug)]
pub struct CapturedTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub data_f32: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RoutingPolicy {
    #[default]
    ExactTopK,
    AdaptiveThreshold {
        threshold: f32,
        min_experts: u32,
    },
}

pub struct SpeculativeVerifyResult {
    pub argmax_tokens: Vec<u32>,
    pub logits_f32: Option<Vec<f32>>,
    pub base_pos: usize,
}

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
    kv_pool: PagedKvPool,
    mtp_kv_pool: Option<MtpKvPool>,
    pages_per_seq: usize,
    slots: Vec<SequenceState>,
    slot_map: HashMap<SequenceId, usize>,
    free_slots: Vec<usize>,
    snapshots: Vec<RecurrentSnapshot>,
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
    resident_logit_bias: Option<(Arc<LogitOptions>, Region)>,
    penalty_counts: Option<Region>,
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
    pub fn set_dense_verify_bf16_activations(&mut self, bf16: bool) -> Result<()> {
        self.stream.synchronize()?;
        self.graphs.clear();
        self.linear = LinearDispatcher::new(!bf16 && self.config.dense_fp4_residual_m8)?;
        Ok(())
    }

    pub fn set_routed_verify_bf16_activations(&mut self, bf16: bool) -> Result<()> {
        self.stream.synchronize()?;
        self.graphs.clear();
        if let Some(residual_verify) = self.config.w3_routed_residual_verify() {
            self.ops.enable_w3(!bf16 && residual_verify)?;
        }
        Ok(())
    }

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
        let (scratch_tokens, logits_rows) = scratch_shape(max_batch, max_context);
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
            snapshots.push(RecurrentSnapshot::new(
                &config,
                unified,
                plan.dflash_bytes > 0,
                &stream,
            )?);
        }
        let total_kv_blocks = state_mem.total_kv_blocks;
        let kv_pool = PagedKvPool::new(
            &config,
            total_kv_blocks,
            plan.kv_precision,
            plan.kv_residency,
            state_mem.compressed_indexer,
        )?;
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
            resident_logit_bias: None,
            penalty_counts: None,
            routing_policy: RoutingPolicy::ExactTopK,
            acceptance_policy: crate::speculative::AcceptancePolicy::Exact,
        })
    }

    pub fn set_routing_policy(&mut self, policy: RoutingPolicy) {
        if self.routing_policy != policy {
            self.routing_policy = policy;
            self.graphs.clear();
        }
    }

    pub fn set_acceptance_policy(&mut self, policy: crate::speculative::AcceptancePolicy) {
        self.acceptance_policy = policy;
    }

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

    pub fn configure_autotune(
        &mut self,
        device: &ion_hal::DeviceProfile,
        cache: &ion_kernels::autotune::AutotuneCache,
    ) {
        self.linear.configure_autotune(device, cache);
        self.ops.configure_w3_autotune(cache);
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
        self.scratch.invalidate_qsa_cold_cache();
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

    pub fn allocate_sequence(&mut self, id: SequenceId) -> Result<usize> {
        if let Some(&slot) = self.slot_map.get(&id) {
            return Ok(slot);
        }
        let slot = self.free_slots.pop().ok_or(EngineError::DoesNotFit {
            what: "active sequence batch slots",
            needed: (self.slot_map.len() + 1) as u64,
            available: self.slots.len() as u64,
        })?;
        self.scratch.invalidate_qsa_cold_cache();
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

    pub fn set_sequence_kv_blocks(&mut self, id: SequenceId, blocks: &[KvBlockId]) -> Result<()> {
        let Some(&slot) = self.slot_map.get(&id) else {
            return Err(EngineError::InvalidSequence(id.0));
        };
        let raw: Vec<u32> = blocks.iter().map(|b| b.0).collect();
        self.scratch.invalidate_qsa_cold_cache();
        self.slots[slot].set_kv_blocks(
            &raw,
            self.kv_pool.total_blocks(),
            self.kv_pool.hot_vram_blocks(),
            &self.stream,
        )
    }

    pub fn copy_kv_tail_page(
        &mut self,
        src: KvBlockId,
        dst: KvBlockId,
        rem_tokens: usize,
    ) -> Result<()> {
        self.scratch.invalidate_qsa_cold_cache();
        self.kv_pool
            .copy_page_prefix(src.0 as usize, dst.0 as usize, rem_tokens, &self.stream)
    }

    pub fn committed_tokens(&self, id: SequenceId) -> Option<&[u32]> {
        let &slot = self.slot_map.get(&id)?;
        Some(self.slots[slot].token_history.as_slice())
    }

    pub fn release_sequence(&mut self, id: SequenceId) {
        if let Some(slot) = self.slot_map.remove(&id) {
            self.free_slots.push(slot);
        }
    }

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
        if let (Some(df), Some(context)) = (&self.dflash, &self.snapshots[s_idx].draft_context) {
            df.model.save_context(slot, context, &self.stream)?;
        }
        if let Some(mtp_pool) = &self.mtp_kv_pool {
            let copy_tokens = self.slots[slot].pos().saturating_sub(1);
            mtp_pool.copy_slot_to_snapshot(slot, s_idx, copy_tokens, &self.stream)?;
        }
        Ok(())
    }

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
        self.scratch.invalidate_qsa_cold_cache();
        self.snapshots[s_idx].restore_into(&mut self.slots[slot], prefix_len, &self.stream)?;
        if let (Some(df), Some(context)) = (&self.dflash, &self.snapshots[s_idx].draft_context) {
            df.model.restore_context(slot, context, &self.stream)?;
        }
        if let Some(mtp_pool) = &self.mtp_kv_pool {
            let copy_tokens = prefix_len.saturating_sub(1);
            mtp_pool.copy_snapshot_to_slot(s_idx, slot, copy_tokens, &self.stream)?;
        }
        Ok(())
    }
}
