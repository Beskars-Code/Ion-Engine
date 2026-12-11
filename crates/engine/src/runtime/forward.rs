//! Qwen4-MoE GPU forward pass, fused M2 kernels, native M3 FP8/NVFP4/AWQ
//! dispatch, quantized QSA KV cache, tiered MoE expert slot cache, CUDA Graph
//! capture/replay, async PLE overlap, and GPU token sampling.

use std::collections::HashMap;

mod dflash_target;
mod spec_sample;
mod tree_verify;
use dflash_target::DflashTarget;

use ion_hal::{
    CudaGraph, DevicePtr, Event, GraphCapture, MemoryBackend, Region, Stream, TieredHostOffload,
};
use ion_kernels::KernelOps;
use ion_kernels::linear::{
    LinearBackend, LinearWeights, SharedDequantGemm, WeightFormat, backend_for_shared,
};
use ion_kernels::ops::{
    DilatedConvArgs, GatedResidualMixArgs, GdnConvArgs, GdnDecodeArgs, GdnRecurrenceArgs,
    GdnRollbackArgs, GroupedRmsNormArgs, HeadNormRopeArgs, HyperConnAddArgs, KvAppendArgs,
    KvAppendQuantArgs, LmHeadArgmaxArgs, MoeBuildTilesArgs, MoeFinishArgs, MoeGroupedDownQuantArgs,
    MoeGroupedGateUpQuantArgs, MoeRouteArgs, MoeTiledDownQuantArgs, MoeTiledGateUpQuantArgs,
    MtpCombineArgs, PleGatedValueArgs, PleGatherGpuArgs, QsaCompressIdxArgs, QsaFlashDecodeArgs,
    QsaIndexArgs, QsaIndexCompressedArgs, QsaIndexOfficialArgs, QsaSparseAttnArgs, QsaStageKvArgs,
    RmsNormArgs, RmsNormHyperConnInArgs, SampleArgs, TreeMaskArgs,
};
use ion_model::{Dtype, FfnSpec, MixerSpec, Model, ModelConfig};

use super::expert_cache::{ExpertCacheStats, TieredExpertCache};
use super::ple::{
    OfficialPleLookup, append_ple_row_for_token, bf16_bytes_to_f32, gather_ple_rows,
    gather_ple_rows_fp8,
};
use super::scratch::{
    ForwardScratch, LM_ARGMAX_BLOCKS, QSA_DECODE_SPLITS, QSA_INDEX_CHUNK, QSA_STAGE_ROWS,
    kv_row_and_scale_bytes,
};
use super::state::{
    MtpKvPool, PagedKvLayer, PagedKvPool, PinnedU32Upload, RecurrentSnapshot, SequenceState,
    SpeculativeRollbackRing, StateMemoryLayout,
};
use super::weights::{
    FinalNormWeights, HyperConnWeights, LayerPleWeights, LoadedWeights, MixerWeights, MoeWeights,
    MtpWeights, detect_model_prefix, resolve_ple_table_name,
};
use crate::cache::{KvBlockId, StateSnapshotId};
use crate::error::{EngineError, Result};
use crate::plan::{ExecutionPlan, KvPrecision, Pool};
use crate::scheduler::{SamplingParams, SequenceId};

const DEFAULT_SCRATCH_CHUNK: usize = 512;
const PLE_ALIGN: usize = 256;
const MAX_VERIFY_TOKENS: usize = 64;
const _: () = assert!(MAX_VERIFY_TOKENS * size_of::<u32>() <= PLE_ALIGN);
const MTP_RNG_DOMAIN: u64 = 0xD6E8_FEB8_6659_FD93;

type MoeCaptureCallback<'a> = &'a mut dyn FnMut(usize, &[u8], &[u8], &[u8]) -> Result<()>;

/// Dispatches each projection through [`backend_for`] keyed by [`WeightFormat`],
/// caching initialized backends without duplicating format registration (F16).
struct LinearDispatcher {
    backends: std::cell::RefCell<HashMap<WeightFormat, Box<dyn LinearBackend>>>,
    shared_gemm: SharedDequantGemm,
    autotune:
        std::cell::RefCell<Option<(ion_hal::DeviceProfile, ion_kernels::autotune::AutotuneCache)>>,
}

impl LinearDispatcher {
    fn new(dense_fp4_residual_m8: bool) -> Result<Self> {
        let shared_gemm = SharedDequantGemm::new();
        let mut backends = HashMap::<WeightFormat, Box<dyn LinearBackend>>::new();
        if dense_fp4_residual_m8 {
            let nvfp4 = ion_kernels::linear::Nvfp4Gemv::with_residual_fp4(shared_gemm.clone())?;
            nvfp4.warmup()?;
            backends.insert(WeightFormat::Nvfp4, Box::new(nvfp4));
        }
        Ok(Self {
            backends: std::cell::RefCell::new(backends),
            shared_gemm,
            autotune: std::cell::RefCell::new(None),
        })
    }

    fn configure_autotune(
        &self,
        device: &ion_hal::DeviceProfile,
        cache: &ion_kernels::autotune::AutotuneCache,
    ) {
        *self.autotune.borrow_mut() = Some((device.clone(), cache.clone()));
        for backend in self.backends.borrow().values() {
            backend.configure_autotune(device, cache);
        }
    }

    unsafe fn forward(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        let mut map = self.backends.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(slot) = map.entry(weights.format) {
            let backend = backend_for_shared(weights.format, &self.shared_gemm);
            backend.warmup()?;
            if let Some((dev, cache)) = self.autotune.borrow().as_ref() {
                backend.configure_autotune(dev, cache);
            }
            slot.insert(backend);
        }
        let backend = map.get(&weights.format).expect("inserted above");
        unsafe { backend.forward(stream, weights, x, y, tokens)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_pair(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        let _ = unsafe { self.forward_pair_with_silu(stream, w1, y1, w2, y2, x, tokens, 0.0)? };
        Ok(())
    }

    /// Runs a pair projection and, when a fused mixed-format kernel handles it, applies
    /// `silu(y1 * silu_scale_y1)` inside the reduction epilogue (returning `true` when fused).
    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_pair_with_silu(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        x: DevicePtr,
        tokens: usize,
        silu_scale_y1: f32,
    ) -> Result<bool> {
        if w1.format != w2.format {
            let handled = {
                let mut map = self.backends.borrow_mut();
                if let std::collections::hash_map::Entry::Vacant(slot) = map.entry(w1.format) {
                    let backend = backend_for_shared(w1.format, &self.shared_gemm);
                    backend.warmup()?;
                    if let Some((dev, cache)) = self.autotune.borrow().as_ref() {
                        backend.configure_autotune(dev, cache);
                    }
                    slot.insert(backend);
                }
                let backend = map.get(&w1.format).expect("inserted above");
                unsafe {
                    backend.try_forward_mixed_pair(
                        stream,
                        w1,
                        y1,
                        w2,
                        y2,
                        x,
                        tokens,
                        silu_scale_y1,
                    )?
                }
            };
            if handled {
                return Ok(silu_scale_y1 > 0.0);
            }
            unsafe {
                self.forward(stream, w1, x, y1, tokens)?;
                self.forward(stream, w2, x, y2, tokens)?;
            }
            return Ok(false);
        }
        let mut map = self.backends.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(slot) = map.entry(w1.format) {
            let backend = backend_for_shared(w1.format, &self.shared_gemm);
            backend.warmup()?;
            if let Some((dev, cache)) = self.autotune.borrow().as_ref() {
                backend.configure_autotune(dev, cache);
            }
            slot.insert(backend);
        }
        let backend = map.get(&w1.format).expect("inserted above");
        unsafe { backend.forward_pair(stream, w1, y1, w2, y2, x, tokens)? };
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_triple(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        w3: &LinearWeights,
        y3: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        if w1.format != w2.format || w1.format != w3.format {
            unsafe {
                self.forward_pair(stream, w1, y1, w2, y2, x, tokens)?;
                return self.forward(stream, w3, x, y3, tokens);
            }
        }
        let mut map = self.backends.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(slot) = map.entry(w1.format) {
            let backend = backend_for_shared(w1.format, &self.shared_gemm);
            backend.warmup()?;
            if let Some((dev, cache)) = self.autotune.borrow().as_ref() {
                backend.configure_autotune(dev, cache);
            }
            slot.insert(backend);
        }
        let backend = map.get(&w1.format).expect("inserted above");
        unsafe { backend.forward_triple(stream, w1, y1, w2, y2, w3, y3, x, tokens)? };
        Ok(())
    }
}

#[derive(Clone)]
enum PleSource {
    Legacy {
        table_name: String,
        scale_name: String,
        is_fp8: bool,
    },
    Official(OfficialPleLookup),
}

/// Double-buffered pinned-host staging ring + dedicated copy stream that overlaps
/// PLE row transfers with layers 0..ple_layer.
struct PleAsyncRing {
    source: PleSource,
    row_dim: usize,
    copy_stream: Stream,
    arena: TieredHostOffload,
    slots: [Region; 2],
    slot_copy_done: [Event; 2],
    slot_in_flight: [bool; 2],
    ple_ready: Event,
    ple_consumed: Event,
    has_consumed: bool,
    next_slot: usize,
}

impl PleAsyncRing {
    fn new(source: PleSource, row_dim: usize, max_tokens: usize) -> Result<Self> {
        let slot_bytes = (max_tokens.max(1) * row_dim * 2).max(PLE_ALIGN);
        let aligned = slot_bytes.div_ceil(PLE_ALIGN) * PLE_ALIGN;
        let mut arena = TieredHostOffload::new(aligned * 2 + PLE_ALIGN)?;
        let slot0 = arena.reserve(slot_bytes, PLE_ALIGN)?;
        let slot1 = arena.reserve(slot_bytes, PLE_ALIGN)?;
        Ok(Self {
            source,
            row_dim,
            copy_stream: Stream::new()?,
            arena,
            slots: [slot0, slot1],
            slot_copy_done: [Event::new_sync_only()?, Event::new_sync_only()?],
            slot_in_flight: [false, false],
            ple_ready: Event::new_sync_only()?,
            ple_consumed: Event::new_sync_only()?,
            has_consumed: false,
            next_slot: 0,
        })
    }

    fn sync_all(&mut self) -> Result<()> {
        self.copy_stream.synchronize()?;
        self.slot_in_flight = [false, false];
        self.has_consumed = false;
        Ok(())
    }

    fn used_bytes(&self) -> usize {
        self.arena.used_bytes()
    }
}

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

enum PrefillOutput {
    State,
    LastLogits,
    AllHidden,
    AllLogits,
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

    fn active_experts_per_layer(&self) -> usize {
        self.config
            .layers
            .first()
            .map_or(0, |layer| match layer.ffn {
                FfnSpec::Moe { active_experts, .. } => active_experts as usize,
            })
    }

    fn prepare_tiered_step(&mut self) -> Result<()> {
        self.pending_tiered_ids_per_layer = 0;
        if let Some(cache) = &mut self.expert_cache {
            cache.clear_prefill_hist();
            cache.wait_pending_prefetch(&self.stream)?;
        }
        Ok(())
    }

    fn prepare_tiered_step_prefill(&mut self, use_hist: bool) -> Result<()> {
        self.pending_tiered_ids_per_layer = 0;
        if let Some(cache) = &mut self.expert_cache {
            cache.wait_pending_prefetch(&self.stream)?;
            if use_hist {
                cache.prepare_prefill_hist(&self.stream)?;
            } else {
                cache.clear_prefill_hist();
            }
        }
        Ok(())
    }

    fn mark_tiered_step_logged(&mut self, tokens: usize) -> Result<()> {
        let active = self.active_experts_per_layer();
        let Some(cache) = &mut self.expert_cache else {
            return Ok(());
        };
        cache.mark_layer_consumed(&self.stream)?;
        if cache.has_prefill_hist() {
            return Ok(());
        }
        let ids = tokens.saturating_mul(active);
        if ids <= cache.max_logged_ids_per_layer() {
            self.pending_tiered_ids_per_layer = ids;
        }
        Ok(())
    }

    fn flush_tiered_expert_log(&mut self, allow_promote: bool) -> Result<()> {
        let ids = self.pending_tiered_ids_per_layer;
        self.pending_tiered_ids_per_layer = 0;
        if let Some(cache) = &mut self.expert_cache {
            if cache.has_prefill_hist() {
                cache.promote_from_prefill_hist(&self.stream, allow_promote)?;
            } else if ids > 0 {
                cache.process_logged_step(ids, allow_promote)?;
            }
        }
        Ok(())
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

    /// Applies the CUDA speculative tree-attention visibility mask (`ion_tree_attention_mask`).
    ///
    /// # Safety
    /// `scores` must point to a live `[heads, parent_idx.len(), parent_idx.len()]` FP32 buffer.
    pub unsafe fn apply_tree_attention_mask(
        &self,
        scores: DevicePtr,
        parent_idx: &[i32],
        heads: u32,
    ) -> Result<()> {
        let n = parent_idx.len();
        if n == 0 {
            return Ok(());
        }
        if n > MAX_VERIFY_TOKENS {
            return Err(EngineError::DoesNotFit {
                what: "speculative tree mask nodes",
                needed: n as u64,
                available: MAX_VERIFY_TOKENS as u64,
            });
        }
        for &p in parent_idx {
            if p < -1 || p >= n as i32 {
                return Err(EngineError::InvalidWeight {
                    name: "tree_attention_mask.parent_idx".to_owned(),
                    detail: format!("parent index {p} out of range -1..{n}"),
                });
            }
        }
        let bytes: Vec<u8> = parent_idx.iter().flat_map(|p| p.to_le_bytes()).collect();
        self.scratch
            .tree_parents
            .write_from_host_on_stream(&bytes, &self.stream)?;
        unsafe {
            self.ops.tree_attention_mask(
                &self.stream,
                TreeMaskArgs {
                    scores,
                    parent_idx: self.scratch.tree_parents.device_ptr(),
                    heads,
                    tree_size: n as u32,
                },
            )?;
        }
        Ok(())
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

    pub fn vram_used_bytes(&self) -> usize {
        let slots_bytes: usize = self.slots.iter().map(SequenceState::used_bytes).sum();
        let snap_bytes: usize = self
            .snapshots
            .iter()
            .map(RecurrentSnapshot::vram_used_bytes)
            .sum();
        let spec_bytes = self
            .spec_ring
            .as_ref()
            .map_or(0, SpeculativeRollbackRing::used_bytes);
        self.weights.vram_used_bytes()
            + self
                .dflash
                .as_ref()
                .map_or(0, |df| df.model.vram_bytes() as usize + df.taps.bytes())
            + self
                .expert_cache
                .as_ref()
                .map_or(0, TieredExpertCache::vram_used_bytes)
            + self.kv_pool.used_bytes()
            + self.mtp_kv_pool.as_ref().map_or(0, MtpKvPool::used_bytes)
            + slots_bytes
            + snap_bytes
            + spec_bytes
            + self.scratch.used_bytes()
    }

    pub fn host_pinned_bytes(&self) -> usize {
        let host_snap_bytes: usize = self
            .snapshots
            .iter()
            .map(RecurrentSnapshot::pinned_host_used_bytes)
            .sum();
        let kv_upload_bytes: usize = self
            .slots
            .iter()
            .map(SequenceState::pinned_upload_bytes)
            .sum();
        let prefill_upload_bytes: usize =
            self.prefill_inputs.iter().map(PinnedU32Upload::bytes).sum();
        self.weights.pinned_used_bytes()
            + self.dflash.as_ref().map_or(0, |df| {
                df.model.pinned_bytes() as usize
                    + df.tree_ple.as_ref().map_or(0, |ple| ple.pinned_bytes())
            })
            + self
                .expert_cache
                .as_ref()
                .map_or(0, TieredExpertCache::host_pinned_bytes)
            + self.kv_pool.pinned_host_used_bytes()
            + host_snap_bytes
            + kv_upload_bytes
            + prefill_upload_bytes
            + self.ple_ring.as_ref().map_or(0, PleAsyncRing::used_bytes)
            + self.decode_inputs.used_bytes()
    }

    /// Modeled dense + LM head bytes read once per decode step (independent of batch size).
    pub fn decode_step_dense_bytes(&self) -> u64 {
        self.weights.dense_bytes_per_token
    }

    /// Modeled routed expert bytes read per batch-1 step using average expert size and
    /// configured `active_experts` per MoE layer.
    pub fn decode_step_modeled_expert_bytes(&self) -> u64 {
        let active_experts: u64 = self
            .config
            .layers
            .iter()
            .map(|l| match l.ffn {
                FfnSpec::Moe { active_experts, .. } => u64::from(active_experts),
            })
            .sum();
        active_experts * self.weights.routed_expert_bytes
    }

    /// Modeled per-sequence recurrent + QSA KV/scales/indexer traffic for one decode step at `seq_len`.
    pub fn decode_step_state_bytes(&self, seq_len: u32) -> u64 {
        let mut total = 0u64;
        for (layer_idx, layer) in self.config.layers.iter().enumerate() {
            match &layer.mixer {
                MixerSpec::GatedDeltaNet {
                    qk_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    ..
                } => {
                    let state_bytes =
                        u64::from(*v_heads) * u64::from(*head_dim) * u64::from(*head_dim) * 4;
                    let conv_bytes = u64::from(2 * qk_heads + v_heads)
                        * u64::from(*head_dim)
                        * u64::from(conv_kernel.saturating_sub(1))
                        * 2;
                    total += 2 * (state_bytes + conv_bytes);
                }
                MixerSpec::SparseAttention {
                    kv_heads,
                    head_dim,
                    indexer,
                    ..
                } => {
                    let official_qsa = matches!(
                        &self.weights.layers[layer_idx].mixer,
                        MixerWeights::SparseAttention(w) if w.idx_k_norm.is_some()
                    );
                    let budget_tokens =
                        u64::from(indexer.block_tokens) * u64::from(indexer.max_blocks);
                    let tail_tokens = if official_qsa {
                        u64::from(seq_len % indexer.block_tokens.max(1))
                    } else {
                        0
                    };
                    let selected_tokens = u64::from(seq_len).min(budget_tokens + tail_tokens);
                    let kv_read = match self.kv_precision {
                        KvPrecision::Bf16 => {
                            selected_tokens * 2 * u64::from(*kv_heads) * u64::from(*head_dim) * 2
                        }
                        KvPrecision::Fp8 => {
                            selected_tokens * 2 * u64::from(*kv_heads) * (u64::from(*head_dim) + 4)
                        }
                        KvPrecision::Nvfp4 => {
                            let half_d = u64::from(*head_dim).div_ceil(2);
                            let groups = u64::from(*head_dim).div_ceil(16);
                            selected_tokens * 2 * u64::from(*kv_heads) * (half_d + groups)
                        }
                    };
                    let idx_read = if self.kv_pool.layer(layer_idx).compressed_block_size > 0 {
                        u64::from(seq_len / indexer.block_tokens.max(1))
                            * u64::from(indexer.head_dim)
                    } else {
                        u64::from(seq_len) * u64::from(indexer.head_dim) * 2
                    };
                    total += kv_read + idx_read;
                }
            }
        }
        total
    }

    /// Modeled bytes read/written by one batch-1 decode step at `seq_len` cached tokens
    /// (dense weights + average top-k routed experts + recurrent/KV/indexer state, F24).
    pub fn decode_step_bytes(&self, seq_len: u32) -> u64 {
        self.decode_step_dense_bytes()
            + self.decode_step_modeled_expert_bytes()
            + self.decode_step_state_bytes(seq_len)
    }

    /// Runs a forward pass over `tokens` on slot 0, leaving logits in device memory.
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        self.forward_tokens_slot(0, tokens, PrefillOutput::LastLogits)
    }

    /// Runs a forward pass over `tokens` on the slot owned by `id`.
    pub fn forward_tokens_seq(&mut self, id: SequenceId, tokens: &[u32]) -> Result<()> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        self.forward_tokens_slot(slot, tokens, PrefillOutput::LastLogits)
    }

    pub(crate) fn forward_prefill_state_seq(
        &mut self,
        id: SequenceId,
        tokens: &[u32],
    ) -> Result<()> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        self.forward_tokens_slot(slot, tokens, PrefillOutput::State)
    }

    fn forward_tokens_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        last_output: PrefillOutput,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.validate_input_tokens_slot(slot, tokens)?;
        let mut chunks = tokens.chunks(self.scratch.max_tokens);
        let last = chunks.next_back().expect("nonempty tokens");
        for chunk in chunks {
            self.forward_prefill_chunk(slot, chunk, PrefillOutput::State, None, None)?;
        }
        self.forward_prefill_chunk(slot, last, last_output, None, None)
    }

    /// Runs a forward pass over `tokens` on slot 0 and invokes `sink` after each
    /// MoE layer's router with `(layer_idx, x_norm_bf16_bytes, topk_ids_bytes, topk_weights_bytes)`.
    pub fn forward_capture_moe_inputs(
        &mut self,
        tokens: &[u32],
        mut sink: impl FnMut(usize, &[u8], &[u8], &[u8]) -> Result<()>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.validate_input_tokens_slot(0, tokens)?;
        for chunk in tokens.chunks(self.scratch.max_tokens) {
            self.forward_chunk_slot(0, chunk, None, Some(&mut sink))?;
        }
        Ok(())
    }

    /// Runs a single contiguous forward pass over `tokens` on slot 0, capturing
    /// `embed`, `layers.{i}.mixer_out`, `layers.{i}.output`, `final_norm`, and `logits`.
    pub fn forward_with_capture(&mut self, tokens: &[u32]) -> Result<Vec<CapturedTensor>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_input_tokens_slot(0, tokens)?;
        let rows = tokens.len().max(self.scratch.max_tokens);
        if tokens.len() > self.scratch.max_tokens
            || tokens.len() * self.config.vocab_size as usize * 2 > self.scratch.logits.bytes()
        {
            self.stream.synchronize()?;
            self.graphs.clear();
            if rows > self.scratch.max_tokens
                && let Some(ring) = &mut self.ple_ring
            {
                ring.sync_all()?;
                *ring = PleAsyncRing::new(ring.source.clone(), ring.row_dim, rows)?;
            }
            let stage_prec = self
                .scratch
                .qsa_kv_stage
                .as_ref()
                .map(|_| self.kv_precision);
            self.prefill_inputs = [PinnedU32Upload::new(rows)?, PinnedU32Upload::new(rows)?];
            self.scratch =
                ForwardScratch::new(&self.config, rows, self.max_context, rows, stage_prec)?;
            if let Some(df) = &mut self.dflash {
                df.taps = DflashTarget::allocate_taps(rows)?;
            }
        }
        let mut captured = Vec::with_capacity(3 + 2 * self.config.layers.len());
        self.forward_chunk_slot(0, tokens, Some(&mut captured), None)?;
        Ok(captured)
    }

    /// Samples the next token from the last token row produced by the most
    /// recent forward pass.
    pub fn sample_next(&mut self, params: &SamplingParams) -> Result<u32> {
        if self.last_logits_rows == 0 {
            return Err(EngineError::NoLogitsAvailable);
        }
        let row_idx = self.last_logits_rows - 1;
        let mut counter = self.seq_draw_counter;
        let tok = self.sample_logits_row(row_idx, params, &mut counter)?;
        self.seq_draw_counter = counter;
        self.flush_tiered_expert_log(true)?;
        Ok(tok)
    }

    fn sample_logits_row(
        &self,
        row_idx: usize,
        params: &SamplingParams,
        draw_counter: &mut u64,
    ) -> Result<u32> {
        let vocab = self.config.vocab_size;
        let row_offset = row_idx * vocab as usize * 2;
        let logits_ptr = self.scratch.logits.device_ptr().offset(row_offset);
        *draw_counter = draw_counter.wrapping_add(1);
        let seed = spec_sample::sampling_seed(params, *draw_counter);

        // SAFETY: `scratch.logits` holds at least `row_idx + 1` rows of `vocab` BF16 values.
        unsafe {
            self.ops.sample_logits(
                &self.stream,
                SampleArgs {
                    logits: logits_ptr,
                    scratch_probs: self.scratch.sample_probs.device_ptr(),
                    out_token: self.scratch.sampled_token.device_ptr(),
                    vocab_size: vocab,
                    temperature: params.temperature,
                    top_k: params.top_k,
                    top_p: params.top_p,
                    seed,
                },
            )?;
        }
        let mut out_bytes = [0u8; 4];
        self.scratch
            .sampled_token
            .read_to_host_on_stream(&mut out_bytes, &self.stream)?;
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Prefills `prompt` on slot 0 and samples the first generated token.
    pub fn prefill_and_sample(&mut self, prompt: &[u32], params: &SamplingParams) -> Result<u32> {
        self.forward_tokens_slot(0, prompt, PrefillOutput::LastLogits)?;
        self.sample_next(params)
    }

    /// Prefills `prompt` on `id`'s slot and samples the first generated token.
    pub fn prefill_and_sample_seq(
        &mut self,
        id: SequenceId,
        prompt: &[u32],
        params: &SamplingParams,
    ) -> Result<u32> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        self.forward_tokens_slot(slot, prompt, PrefillOutput::LastLogits)?;
        if self.last_logits_rows == 0 {
            return Err(EngineError::NoLogitsAvailable);
        }
        let row_idx = self.last_logits_rows - 1;
        let mut counter = self.slot_draw_counters[slot];
        let tok = self.sample_logits_row(row_idx, params, &mut counter)?;
        self.slot_draw_counters[slot] = counter;
        self.flush_tiered_expert_log(true)?;
        Ok(tok)
    }

    /// Runs one steady-state decode token on slot 0 using a captured CUDA Graph
    /// (including zero-sync tiered expert caching when offloaded) and returns the
    /// next sampled token.
    pub fn decode_one(&mut self, token: u32, params: &SamplingParams) -> Result<u32> {
        self.validate_input_tokens_slot(0, &[token])?;
        if self.mtp_kv_pool.is_some() {
            self.forward_chunk_slot(0, &[token], None, None)?;
            return self.sample_next(params);
        }

        let pos = self.slots[0].pos();
        self.slots[0].token_history.push(token);

        let greedy = params.temperature <= 0.0 || params.top_k == 1;
        let fused_greedy = greedy && self.weights.lm_head.format == WeightFormat::Bf16;
        let kv_staged = !self.slots[0].all_kv_hot(pos + 1);
        let stage_idx = usize::from(kv_staged);
        self.ensure_decode_graph(fused_greedy, kv_staged)?;
        self.prepare_tiered_step()?;

        self.decode_inputs.upload_async(
            &token.to_le_bytes(),
            pos as u32,
            &self.scratch.token_ids,
            &self.scratch.decode_pos,
            &self.stream,
        )?;

        let has_ple = self.ple_ring.is_some();
        if has_ple {
            let graph = if fused_greedy {
                self.graphs.greedy[stage_idx]
                    .as_ref()
                    .expect("just captured")
            } else {
                self.graphs.logits[stage_idx]
                    .as_ref()
                    .expect("just captured")
            };
            match graph {
                CapturedDecodeGraph::SplitPle { pre_ple, .. } => {
                    pre_ple.replay(&self.stream)?;
                }
                CapturedDecodeGraph::Single(_) => unreachable!("PLE uses SplitPle graph"),
            }
            self.enqueue_ple_prefetch_slot(0, 1, pos, true)?;
            let graph = if fused_greedy {
                self.graphs.greedy[stage_idx]
                    .as_ref()
                    .expect("just captured")
            } else {
                self.graphs.logits[stage_idx]
                    .as_ref()
                    .expect("just captured")
            };
            match graph {
                CapturedDecodeGraph::SplitPle { post_ple, .. } => {
                    post_ple.replay(&self.stream)?;
                }
                CapturedDecodeGraph::Single(_) => unreachable!("PLE uses SplitPle graph"),
            }
            if let Some(ring) = &mut self.ple_ring {
                ring.ple_consumed.record(&self.stream)?;
                ring.has_consumed = true;
            }
        } else {
            // In unified-memory mode, PLE lives in `UnifiedCoherentArena` and gathers
            // directly on `self.stream` right before replaying the single decode graph (F4).
            if self.weights.unified_ple.is_some() {
                self.enqueue_ple_prefetch_slot(0, 1, pos, false)?;
            }
            let graph = if fused_greedy {
                self.graphs.greedy[stage_idx]
                    .as_ref()
                    .expect("just captured")
            } else {
                self.graphs.logits[stage_idx]
                    .as_ref()
                    .expect("just captured")
            };
            match graph {
                CapturedDecodeGraph::Single(g) => g.replay(&self.stream)?,
                CapturedDecodeGraph::SplitPle { .. } => unreachable!("no PLE uses Single graph"),
            }
        }

        self.commit_dflash(0, pos, 0, 1)?;
        self.mark_tiered_step_logged(1)?;
        if fused_greedy {
            self.last_logits_rows = 0;
            let mut out_bytes = [0u8; 4];
            self.scratch
                .sampled_token
                .read_to_host_on_stream(&mut out_bytes, &self.stream)?;
            self.flush_tiered_expert_log(true)?;
            Ok(u32::from_le_bytes(out_bytes))
        } else {
            self.last_logits_rows = 1;
            self.sample_next(params)
        }
    }

    /// Batched multi-sequence decode step (M4): shares every dense, MoE, and
    /// LM-head weight read across all `requests.len()` active sequences while
    /// updating each sequence's own GDN recurrent state and QSA KV cache slot.
    pub fn decode_batch(
        &mut self,
        requests: &[(SequenceId, u32, SamplingParams)],
    ) -> Result<Vec<(SequenceId, u32)>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        // Single active sequence in slot 0 uses the captured CUDA Graph fast path.
        if requests.len() == 1
            && let Some(&slot) = self.slot_map.get(&requests[0].0)
            && slot == 0
        {
            let mut counter = self.slot_draw_counters[0];
            let prev = self.seq_draw_counter;
            self.seq_draw_counter = counter;
            let res = self.decode_one(requests[0].1, &requests[0].2);
            counter = self.seq_draw_counter;
            self.seq_draw_counter = prev;
            self.slot_draw_counters[0] = counter;
            return Ok(vec![(requests[0].0, res?)]);
        }

        let batch = requests.len();
        let mut slot_indices = Vec::with_capacity(batch);
        let mut start_positions = Vec::with_capacity(batch);
        let mut token_bytes = Vec::with_capacity(batch * 4);
        for (id, tok, _) in requests {
            let slot = *self
                .slot_map
                .get(id)
                .ok_or(EngineError::InvalidSequence(id.0))?;
            self.validate_input_tokens_slot(slot, &[*tok])?;
            let pos = self.slots[slot].pos();
            self.slots[slot].token_history.push(*tok);
            slot_indices.push(slot);
            start_positions.push(pos);
            token_bytes.extend_from_slice(&tok.to_le_bytes());
        }

        let b_u32 = batch as u32;
        let h = self.config.hidden_size;
        let br = self.config.hyper_branches;
        self.prepare_tiered_step()?;

        self.scratch
            .token_ids
            .write_from_host_on_stream(&token_bytes, &self.stream)?;
        // SAFETY: `batch <= scratch.max_tokens` and all token ids were validated.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                b_u32,
                h,
            )?;
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                b_u32,
                br,
                h,
            )?;
        }

        self.enqueue_ple_prefetch_batch(&slot_indices, &start_positions)?;

        for layer_idx in 0..self.config.layers.len() {
            let is_ple_layer = self.weights.layers[layer_idx].ple.is_some();
            if is_ple_layer && let Some(ring) = &self.ple_ring {
                self.stream.wait_event(&ring.ple_ready)?;
            }
            self.run_batched_decode_layer(layer_idx, &slot_indices, &start_positions, false)?;
            if is_ple_layer && let Some(ring) = &mut self.ple_ring {
                ring.ple_consumed.record(&self.stream)?;
                ring.has_consumed = true;
            }
        }

        run_final_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.final_norm,
            &self.scratch,
            &self.config,
            batch,
        )?;
        // SAFETY: batched head buffers are sized for `batch <= scratch.max_tokens`.
        unsafe {
            self.linear.forward(
                &self.stream,
                &self.weights.lm_head,
                self.scratch.final_norm.device_ptr(),
                self.scratch.logits.device_ptr(),
                batch,
            )?;
        }
        self.last_logits_rows = batch;
        self.mark_tiered_step_logged(batch)?;

        let mut out = Vec::with_capacity(batch);
        let h_bytes = self.config.hidden_size as usize * 2;
        let bh_bytes = self.config.hyper_branches as usize * h_bytes;
        let sync_mtp = self.mtp_kv_pool.is_some();
        for (row_idx, (id, _, params)) in requests.iter().enumerate() {
            let slot = slot_indices[row_idx];
            self.commit_dflash(slot, start_positions[row_idx], row_idx, 1)?;
            if self.weights.mtp.is_some() {
                // SAFETY: `scratch.final_norm` / `residual_stream` / `ple_conv_out` hold `batch` rows.
                unsafe {
                    if sync_mtp && start_positions[row_idx] > 0 {
                        self.scratch
                            .ple_conv_out
                            .device_ptr()
                            .offset(row_idx * bh_bytes)
                            .copy_from_device_async(
                                self.slots[slot].last_hidden_stream.device_ptr(),
                                bh_bytes,
                                &self.stream,
                            )?;
                    }
                    self.slots[slot]
                        .last_hidden
                        .device_ptr()
                        .copy_from_device_async(
                            self.scratch
                                .final_norm
                                .device_ptr()
                                .offset(row_idx * h_bytes),
                            h_bytes,
                            &self.stream,
                        )?;
                    self.slots[slot]
                        .last_hidden_stream
                        .device_ptr()
                        .copy_from_device_async(
                            self.scratch
                                .residual_stream
                                .device_ptr()
                                .offset(row_idx * bh_bytes),
                            bh_bytes,
                            &self.stream,
                        )?;
                }
            }
            let mut counter = self.slot_draw_counters[slot];
            let tok = self.sample_logits_row(row_idx, params, &mut counter)?;
            self.slot_draw_counters[slot] = counter;
            out.push((*id, tok));
        }
        if sync_mtp {
            for (row_idx, (_, in_tok, _)) in requests.iter().enumerate() {
                let pos = start_positions[row_idx];
                if pos > 0 {
                    let slot = slot_indices[row_idx];
                    self.sync_official_mtp_kv(
                        slot,
                        pos - 1,
                        &[*in_tok],
                        self.scratch
                            .ple_conv_out
                            .device_ptr()
                            .offset(row_idx * bh_bytes),
                    )?;
                }
            }
        }
        self.flush_tiered_expert_log(true)?;
        Ok(out)
    }

    /// Runs one batched target verification pass over `tokens = [last_token, d_0, ..., d_{k-1}]`
    /// on `id`'s slot (M5). Every dense, MoE, and LM-head weight is read once across all
    /// `tokens.len()` candidates. The rollback ring retains GDN update factors or
    /// snapshots so the accepted prefix can be committed without another model forward.
    pub fn verify_speculative_tokens(
        &mut self,
        id: SequenceId,
        tokens: &[u32],
        greedy_only: bool,
    ) -> Result<SpeculativeVerifyResult> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        if tokens.is_empty() {
            return Ok(SpeculativeVerifyResult {
                argmax_tokens: Vec::new(),
                logits_f32: None,
                base_pos: self.slots[slot].pos(),
            });
        }
        let n = tokens.len();
        let base_pos = self.forward_verify_rows(slot, tokens, greedy_only)?;
        let vocab = self.config.vocab_size;
        let mut raw_argmax = vec![0u8; n * 4];
        self.scratch
            .sampled_token
            .read_to_host_on_stream(&mut raw_argmax, &self.stream)?;
        self.flush_tiered_expert_log(true)?;
        let argmax_tokens: Vec<u32> = raw_argmax
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let logits_f32 = if greedy_only {
            None
        } else {
            let bytes = n * vocab as usize * 2;
            let mut host_bf16 = vec![0u8; bytes];
            self.scratch
                .logits
                .read_to_host_on_stream(&mut host_bf16, &self.stream)?;
            Some(bf16_bytes_to_f32(&host_bf16))
        };

        Ok(SpeculativeVerifyResult {
            argmax_tokens,
            logits_f32,
            base_pos,
        })
    }

    fn forward_verify_rows(
        &mut self,
        slot: usize,
        tokens: &[u32],
        greedy_only: bool,
    ) -> Result<usize> {
        self.validate_input_tokens_slot(slot, tokens)?;
        let n = tokens.len();
        if n > MAX_VERIFY_TOKENS {
            return Err(EngineError::DoesNotFit {
                what: "speculative verification token buffer",
                needed: n as u64,
                available: MAX_VERIFY_TOKENS as u64,
            });
        }
        if let Some(ring) = &self.spec_ring
            && n > ring.steps.len()
        {
            return Err(EngineError::DoesNotFit {
                what: "speculative rollback steps",
                needed: n as u64,
                available: ring.steps.len() as u64,
            });
        }

        let base_pos = self.slots[slot].pos();
        self.slots[slot].token_history.extend_from_slice(tokens);
        let slot_indices = vec![slot; n];
        let start_positions: Vec<usize> = (0..n).map(|i| base_pos + i).collect();
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.prepare_tiered_step()?;
        self.decode_inputs.upload_async(
            &token_bytes,
            base_pos as u32,
            &self.scratch.token_ids,
            &self.scratch.decode_pos,
            &self.stream,
        )?;
        self.enqueue_ple_prefetch_batch(&slot_indices, &start_positions)?;
        if let Some(ring) = &self.ple_ring {
            self.stream.wait_event(&ring.ple_ready)?;
        }

        // The ring has one row per configured proposal plus the anchor. Warm
        // this fixed shape before capture. Replays read the position and page
        // table on device; shorter proposals at request boundaries stay eager.
        let full_dflash_block = self.dflash.is_some()
            && slot == 0
            && greedy_only
            && self
                .spec_ring
                .as_ref()
                .is_some_and(|ring| ring.steps.len() == n);
        let kv_staged = !self.slots[slot].all_kv_hot(base_pos + n);
        let stage_idx = usize::from(kv_staged);
        if full_dflash_block && self.graphs.verify_warmed {
            if self.graphs.verify[stage_idx].is_none() {
                self.stream.synchronize()?;
                let capture = GraphCapture::begin(&self.stream)?;
                self.record_verify(&slot_indices, &start_positions, greedy_only)?;
                self.graphs.verify[stage_idx] = Some(capture.finish()?);
            }
            self.graphs.verify[stage_idx]
                .as_ref()
                .expect("captured verification")
                .replay(&self.stream)?;
        } else {
            self.record_verify(&slot_indices, &start_positions, greedy_only)?;
            if full_dflash_block {
                self.graphs.verify_warmed = true;
            }
        }
        if let Some(ring) = &mut self.ple_ring {
            ring.ple_consumed.record(&self.stream)?;
            ring.has_consumed = true;
        }
        self.last_logits_rows = n;
        self.mark_tiered_step_logged(n)?;
        Ok(base_pos)
    }

    fn record_verify(
        &self,
        slot_indices: &[usize],
        start_positions: &[usize],
        greedy_only: bool,
    ) -> Result<()> {
        let n = slot_indices.len();
        let n_u32 = n as u32;
        let h = self.config.hidden_size;
        let br = self.config.hyper_branches;
        // SAFETY: `n <= scratch.max_tokens` and all token ids were validated.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                n_u32,
                h,
            )?;
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                n_u32,
                br,
                h,
            )?;
        }

        for layer_idx in 0..self.config.layers.len() {
            self.run_batched_decode_layer(layer_idx, slot_indices, start_positions, true)?;
        }
        run_final_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.final_norm,
            &self.scratch,
            &self.config,
            n,
        )?;
        let greedy_bf16 = greedy_only && self.weights.lm_head.format == WeightFormat::Bf16;
        let tiled_head = greedy_bf16 && n > 1 && h % 8 == 0;
        // SAFETY: head buffers hold `n <= scratch.max_tokens` rows and are aligned.
        unsafe {
            if tiled_head {
                self.ops.lm_head_verify(
                    &self.stream,
                    self.weights.lm_head.data,
                    self.scratch.final_norm.device_ptr(),
                    self.scratch.logits.device_ptr(),
                    n_u32,
                    self.config.vocab_size,
                    h,
                )?;
            } else if !greedy_bf16 {
                self.linear.forward(
                    &self.stream,
                    &self.weights.lm_head,
                    self.scratch.final_norm.device_ptr(),
                    self.scratch.logits.device_ptr(),
                    n,
                )?;
            }
        }

        // Compute all N target argmax tokens asynchronously into `scratch.sampled_token[0..N]`
        // and read them back in ONE host sync (zero per-row round trips).
        let vocab = self.config.vocab_size;
        let fused_bf16 = greedy_bf16 && !tiled_head;
        let blocks = vocab.div_ceil(8).min(LM_ARGMAX_BLOCKS as u32).max(1);
        if !fused_bf16 {
            let tiles = (self.scratch.lm_argmax_val.bytes() / 4 / n)
                .min(LM_ARGMAX_BLOCKS)
                .min(vocab.div_ceil(256) as usize)
                .max(1);
            unsafe {
                self.ops.logits_argmax_rows(
                    &self.stream,
                    self.scratch.logits.device_ptr(),
                    self.scratch.lm_argmax_val.device_ptr(),
                    self.scratch.lm_argmax_idx.device_ptr(),
                    self.scratch.sampled_token.device_ptr(),
                    n_u32,
                    vocab,
                    tiles as u32,
                )?;
            }
            return Ok(());
        }
        for row_idx in 0..n {
            let out_tok_ptr = self.scratch.sampled_token.device_ptr().offset(row_idx * 4);
            // SAFETY: final_norm holds a hidden vector per row, output holds n u32s.
            unsafe {
                self.ops.lm_head_argmax(
                    &self.stream,
                    LmHeadArgmaxArgs {
                        weight: self.weights.lm_head.data,
                        x: self
                            .scratch
                            .final_norm
                            .device_ptr()
                            .offset(row_idx * h as usize * 2),
                        partial_val: self.scratch.lm_argmax_val.device_ptr(),
                        partial_idx: self.scratch.lm_argmax_idx.device_ptr(),
                        out_token: out_tok_ptr,
                        vocab_size: vocab,
                        hidden: h,
                        num_blocks: blocks,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Commits the accepted prefix (`0..=accepted_idx`) after `verify_speculative_tokens`:
    /// saves `final_norm[accepted_idx]` into `last_hidden` for the next MTP draft, and
    /// updates the recurrent state and restores any speculative tail past that prefix.
    pub fn commit_speculative_prefix(
        &mut self,
        id: SequenceId,
        accepted_idx: usize,
        keep_history_len: usize,
        need_rollback: bool,
    ) -> Result<()> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        let h_bytes = self.config.hidden_size as usize * 2;
        let bh_bytes = self.config.hyper_branches as usize * h_bytes;
        let mut pending_mtp_sync: Option<(usize, Vec<u32>)> = None;
        if let Some(ring) = &self.spec_ring
            && !ring.replay.is_empty()
        {
            let rows = accepted_idx
                .checked_add(1)
                .filter(|&n| {
                    n <= ring.steps.len() && n <= self.last_logits_rows && n <= keep_history_len
                })
                .ok_or(EngineError::NoLogitsAvailable)?;
            let layers: Vec<_> = ring
                .replay
                .iter()
                .zip(&self.slots[slot].layers)
                .filter_map(|(replay, state)| {
                    let replay = replay.as_ref()?;
                    let state = state.as_ref().expect("GDN layer state");
                    Some(ion_kernels::ops::GdnCommitLayer {
                        state: state.rec_state.device_ptr().0,
                        tail: state.conv_tail.device_ptr().0,
                        updates: replay.updates.device_ptr().0,
                        raw: replay.raw_qkv.device_ptr().0,
                        heads: replay.heads,
                        channels: replay.channels,
                        kernel: replay.conv_kernel,
                        reserved: 0,
                    })
                })
                .collect();
            // Each layer owns disjoint state. The prefix fits all saved verification
            // records and this stream orders their reuse by the next verification.
            unsafe {
                self.ops
                    .gdn_commit_layers(&self.stream, &layers, rows as u32)?
            };
        }
        if self.dflash.is_some() {
            let count = accepted_idx
                .checked_add(1)
                .filter(|&n| n <= self.last_logits_rows && n <= keep_history_len)
                .ok_or(EngineError::NoLogitsAvailable)?;
            self.commit_dflash(slot, keep_history_len - count, 0, count)?;
        }
        if self.weights.mtp.is_some() && accepted_idx < self.last_logits_rows {
            // Prepare official MTP KV sync BEFORE overwriting `last_hidden_stream` (F20).
            if self.mtp_kv_pool.is_some() {
                let base_pos = keep_history_len.saturating_sub(accepted_idx + 1);
                if keep_history_len <= self.slots[slot].token_history.len() {
                    let accepted_tokens =
                        self.slots[slot].token_history[base_pos..keep_history_len].to_vec();
                    // SAFETY: `ple_conv_out` holds `max_tokens` rows and `residual_stream` holds `last_logits_rows`.
                    unsafe {
                        if base_pos > 0 {
                            self.scratch
                                .ple_conv_out
                                .device_ptr()
                                .copy_from_device_async(
                                    self.slots[slot].last_hidden_stream.device_ptr(),
                                    bh_bytes,
                                    &self.stream,
                                )?;
                            if accepted_idx > 0 {
                                self.scratch
                                    .ple_conv_out
                                    .device_ptr()
                                    .offset(bh_bytes)
                                    .copy_from_device_async(
                                        self.scratch.residual_stream.device_ptr(),
                                        accepted_idx * bh_bytes,
                                        &self.stream,
                                    )?;
                            }
                            pending_mtp_sync = Some((base_pos - 1, accepted_tokens));
                        } else if accepted_idx > 0 {
                            self.scratch
                                .ple_conv_out
                                .device_ptr()
                                .copy_from_device_async(
                                    self.scratch.residual_stream.device_ptr(),
                                    accepted_idx * bh_bytes,
                                    &self.stream,
                                )?;
                            pending_mtp_sync = Some((0, accepted_tokens[1..].to_vec()));
                        }
                    }
                }
            }
            // SAFETY: `scratch.final_norm` / `residual_stream` hold `last_logits_rows` rows.
            unsafe {
                self.slots[slot]
                    .last_hidden
                    .device_ptr()
                    .copy_from_device_async(
                        self.scratch
                            .final_norm
                            .device_ptr()
                            .offset(accepted_idx * h_bytes),
                        h_bytes,
                        &self.stream,
                    )?;
                self.slots[slot]
                    .last_hidden_stream
                    .device_ptr()
                    .copy_from_device_async(
                        self.scratch
                            .residual_stream
                            .device_ptr()
                            .offset(accepted_idx * bh_bytes),
                        bh_bytes,
                        &self.stream,
                    )?;
            }
        }
        if let Some((mtp_start_pos, mtp_tokens)) = pending_mtp_sync {
            self.sync_official_mtp_kv(
                slot,
                mtp_start_pos,
                &mtp_tokens,
                self.scratch.ple_conv_out.device_ptr(),
            )?;
        }
        if need_rollback {
            if let Some(ring) = &self.spec_ring {
                if let Some(step_backups) = ring.steps.get(accepted_idx) {
                    for backup in step_backups {
                        if let Some(rec) = &self.slots[slot].layers[backup.layer_idx] {
                            // SAFETY: live slot buffers and backup ring buffers are disjoint and identically sized.
                            unsafe {
                                self.ops.gdn_rollback(
                                    &self.stream,
                                    GdnRollbackArgs {
                                        dst_rec_state: rec.rec_state.device_ptr(),
                                        src_rec_state: backup.rec_state.device_ptr(),
                                        rec_f32_count: backup.rec_f32_count,
                                        dst_conv_tail: rec.conv_tail.device_ptr(),
                                        src_conv_tail: backup.conv_tail.device_ptr(),
                                        conv_bf16_count: backup.conv_bf16_count,
                                    },
                                )?;
                            }
                        }
                    }
                }
                if let Some(Some(ple_backup)) = ring.ple_conv_tails.get(accepted_idx)
                    && let Some(ple_dst) = &self.slots[slot].ple_conv_tail
                {
                    // SAFETY: live PLE conv tail and rollback backup are disjoint and identically sized.
                    unsafe {
                        ple_dst.device_ptr().copy_from_device_async(
                            ple_backup.device_ptr(),
                            ple_dst.bytes(),
                            &self.stream,
                        )?;
                    }
                }
                if let Some(idx_backups) = ring.qsa_idx_tails.get(accepted_idx) {
                    for (layer_idx, backup) in idx_backups {
                        if let Some(dst) = &self.slots[slot].qsa_idx_tails[*layer_idx] {
                            // SAFETY: live QSA indexer tail and rollback backup are disjoint.
                            unsafe {
                                dst.device_ptr().copy_from_device_async(
                                    backup.device_ptr(),
                                    dst.bytes(),
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                }
            }
            self.slots[slot].token_history.truncate(keep_history_len);
        }
        Ok(())
    }

    /// Drafts `depth` candidate tokens autoregressively using the native Qwen4 MTP
    /// head (`ion_mtp_combine` -> `eh_proj` -> `head_norm` -> shared `lm_head`) with
    /// zero main-transformer layer passes (M5).
    pub fn draft_mtp_tokens(
        &mut self,
        id: SequenceId,
        seed_token: u32,
        depth: usize,
        sampling: &SamplingParams,
    ) -> Result<Vec<(u32, Option<Vec<f32>>)>> {
        let Some(mtp) = &self.weights.mtp else {
            return Ok(Vec::new());
        };
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        let h = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        // Leave room for the prepended `last_token` so verification has <= MAX_VERIFY_TOKENS rows (F1).
        let depth = depth.min(MAX_VERIFY_TOKENS - 1);
        if depth == 0 || seed_token >= vocab {
            return Ok(Vec::new());
        }

        match mtp {
            MtpWeights::Official(off) => {
                let pre_fc_norm_embedding = &off.pre_fc_norm_embedding;
                let pre_fc_norm_hidden = &off.pre_fc_norm_hidden;
                let fc_embedding = &off.fc_embedding;
                let fc_hidden = &off.fc_hidden;
                let layer = &off.layer;
                let layer_spec = &off.layer_spec;
                let mixer = &off.mixer;
                let b = self.config.hyper_branches;
                let bh_bytes = b as usize * h as usize * 2;
                let fused_bf16 = greedy && self.weights.lm_head.format == WeightFormat::Bf16;
                let blocks = vocab.div_ceil(8).min(LM_ARGMAX_BLOCKS as u32).max(1);
                let mtp_pool = self
                    .mtp_kv_pool
                    .as_ref()
                    .ok_or(EngineError::InvalidSequence(id.0))?;
                let mtp_kv_layer = &mtp_pool.layer;
                let mtp_block_table = Some(mtp_pool.slot_block_table(slot));
                let base_mtp_pos = self.slots[slot].pos().saturating_sub(1);
                let kv_cap = self.max_context.min(self.slots[slot].kv_capacity_tokens());

                let mut drafts = Vec::with_capacity(depth);
                let mut cur_tok = seed_token;
                let mut cur_stream_ptr = self.slots[slot].last_hidden_stream.device_ptr();

                for step_d in 0..depth {
                    let mtp_pos = base_mtp_pos + step_d;
                    if cur_tok >= vocab || mtp_pos >= kv_cap {
                        break;
                    }
                    self.scratch
                        .token_ids
                        .write_from_host_on_stream(&cur_tok.to_le_bytes(), &self.stream)?;
                    // SAFETY: official MTP weights, `mtp_kv_layer`, and scratch buffers stay live on `stream`.
                    unsafe {
                        self.ops.embed_gather(
                            &self.stream,
                            self.weights.embed_tokens,
                            self.scratch.token_ids.device_ptr(),
                            self.scratch.embed.device_ptr(),
                            1,
                            h,
                        )?;
                        self.ops.rmsnorm(
                            &self.stream,
                            RmsNormArgs {
                                x: self.scratch.embed.device_ptr(),
                                weight: *pre_fc_norm_embedding,
                                out: self.scratch.x_mixed.device_ptr(),
                                rows: 1,
                                dim: h,
                                eps: self.config.rms_norm_eps,
                            },
                        )?;
                        self.linear.forward(
                            &self.stream,
                            fc_embedding,
                            self.scratch.x_mixed.device_ptr(),
                            self.scratch.mtp_hidden.device_ptr(),
                            1,
                        )?;
                        // Official Qwen4 MTP normalizes the flattened `[B * H]` stream with a
                        // single RMS denominator before reshaping to `[B, H]` for `fc_hidden` (F20).
                        self.ops.rmsnorm(
                            &self.stream,
                            RmsNormArgs {
                                x: cur_stream_ptr,
                                weight: *pre_fc_norm_hidden,
                                out: self.scratch.mtp_stream_norm.device_ptr(),
                                rows: 1,
                                dim: b * h,
                                eps: self.config.rms_norm_eps,
                            },
                        )?;
                        self.linear.forward(
                            &self.stream,
                            fc_hidden,
                            self.scratch.mtp_stream_norm.device_ptr(),
                            self.scratch.residual_stream.device_ptr(),
                            b as usize,
                        )?;
                        self.ops.broadcast_add(
                            &self.stream,
                            self.scratch.residual_stream.device_ptr(),
                            self.scratch.mtp_hidden.device_ptr(),
                            1,
                            b,
                            h,
                        )?;
                    }

                    // Run `mtp.layers.0` (QSA + MoE decoder layer) at sequence-relative `mtp_pos` (F20).
                    run_hyperconn_in(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &layer.mixer_hc,
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    if let (
                        MixerSpec::SparseAttention {
                            q_heads,
                            kv_heads,
                            head_dim,
                            rope_dim,
                            indexer,
                        },
                        MixerWeights::SparseAttention(qsa_w),
                    ) = (&layer_spec.mixer, &layer.mixer)
                    {
                        run_qsa_mixer(
                            &self.ops,
                            &self.linear,
                            &self.stream,
                            qsa_w,
                            mtp_kv_layer,
                            mtp_block_table,
                            None,
                            None,
                            &self.scratch,
                            1,
                            mtp_pos as u32,
                            None,
                            false,
                            true,
                            *q_heads,
                            *kv_heads,
                            *head_dim,
                            *rope_dim,
                            indexer,
                            self.config.rms_norm_eps,
                            self.config.rope_theta as f32,
                        )?;
                    }
                    run_hyperconn_out(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &layer.mixer_hc,
                        self.scratch.mixer_out.device_ptr(),
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    run_hyperconn_in(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &layer.ffn_hc,
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    let FfnSpec::Moe {
                        routed_experts,
                        active_experts,
                        expert_intermediate,
                        shared_intermediate,
                    } = layer_spec.ffn;
                    run_moe_ffn(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        0,
                        &layer.moe,
                        None,
                        &self.scratch,
                        1,
                        h,
                        routed_experts,
                        active_experts,
                        expert_intermediate,
                        shared_intermediate,
                        false,
                        RoutingPolicy::ExactTopK,
                    )?;
                    run_hyperconn_out(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        &layer.ffn_hc,
                        self.scratch.ffn_out.device_ptr(),
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    // Persist updated `[B, H]` stream for the next autoregressive draft step.
                    // SAFETY: `mtp_stream` and `residual_stream` both hold `bh_bytes`.
                    unsafe {
                        self.scratch
                            .mtp_stream
                            .device_ptr()
                            .copy_from_device_async(
                                self.scratch.residual_stream.device_ptr(),
                                bh_bytes,
                                &self.stream,
                            )?;
                    }
                    run_final_norm(
                        &self.ops,
                        &self.linear,
                        &self.stream,
                        mixer,
                        &self.scratch,
                        &self.config,
                        1,
                    )?;
                    if greedy {
                        let out_tok_ptr = self.scratch.sampled_token.device_ptr();
                        // SAFETY: `final_norm` and `sampled_token` remain live on `stream`.
                        unsafe {
                            if fused_bf16 {
                                self.ops.lm_head_argmax(
                                    &self.stream,
                                    LmHeadArgmaxArgs {
                                        weight: self.weights.lm_head.data,
                                        x: self.scratch.final_norm.device_ptr(),
                                        partial_val: self.scratch.lm_argmax_val.device_ptr(),
                                        partial_idx: self.scratch.lm_argmax_idx.device_ptr(),
                                        out_token: out_tok_ptr,
                                        vocab_size: vocab,
                                        hidden: h,
                                        num_blocks: blocks,
                                    },
                                )?;
                            } else {
                                self.linear.forward(
                                    &self.stream,
                                    &self.weights.lm_head,
                                    self.scratch.final_norm.device_ptr(),
                                    self.scratch.logits.device_ptr(),
                                    1,
                                )?;
                                self.ops.sample_logits(
                                    &self.stream,
                                    SampleArgs {
                                        logits: self.scratch.logits.device_ptr(),
                                        scratch_probs: self.scratch.sample_probs.device_ptr(),
                                        out_token: out_tok_ptr,
                                        vocab_size: vocab,
                                        temperature: 0.0,
                                        top_k: 1,
                                        top_p: 1.0,
                                        seed: 0,
                                    },
                                )?;
                            }
                        }
                        let mut raw = [0u8; 4];
                        self.scratch
                            .sampled_token
                            .read_to_host_on_stream(&mut raw, &self.stream)?;
                        let next_tok = u32::from_le_bytes(raw);
                        drafts.push((next_tok, None));
                        cur_tok = next_tok;
                    } else {
                        // SAFETY: `final_norm` and `logits` remain live on `stream`.
                        unsafe {
                            self.linear.forward(
                                &self.stream,
                                &self.weights.lm_head,
                                self.scratch.final_norm.device_ptr(),
                                self.scratch.logits.device_ptr(),
                                1,
                            )?;
                        }
                        let mut host_bf16 = vec![0u8; vocab as usize * 2];
                        self.scratch
                            .logits
                            .read_to_host_on_stream(&mut host_bf16, &self.stream)?;
                        let logits = bf16_bytes_to_f32(&host_bf16);
                        let mut counter = self.slot_draw_counters[slot];
                        counter = counter.wrapping_add(1);
                        self.slot_draw_counters[slot] = counter;
                        let probs = filtered_probs(&logits, sampling);
                        let mtp_seed =
                            Some(sampling.seed.unwrap_or(0x9E37_79B9_7F4A_7C15) ^ MTP_RNG_DOMAIN);
                        let next_tok = sample_from_probs(&probs, mtp_seed, counter);
                        drafts.push((next_tok, Some(probs)));
                        cur_tok = next_tok;
                    }
                    cur_stream_ptr = self.scratch.mtp_stream.device_ptr();
                }
                Ok(drafts)
            }
            MtpWeights::Legacy {
                embed_norm,
                hidden_norm,
                eh_proj,
                head_norm,
            } => {
                if greedy {
                    // Zero intermediate host syncs: chain `sampled_token[d-1]` -> `embed_gather`
                    // on GPU across all `depth` draft steps, reading all `depth` u32s in ONE sync.
                    self.scratch
                        .token_ids
                        .write_from_host_on_stream(&seed_token.to_le_bytes(), &self.stream)?;
                    let fused_bf16 = self.weights.lm_head.format == WeightFormat::Bf16;
                    let blocks = vocab.div_ceil(8).min(LM_ARGMAX_BLOCKS as u32).max(1);
                    let mut cur_tok_ptr = self.scratch.token_ids.device_ptr();
                    let mut cur_hidden_ptr = self.slots[slot].last_hidden.device_ptr();
                    for d in 0..depth {
                        let out_tok_ptr = self.scratch.sampled_token.device_ptr().offset(d * 4);
                        // SAFETY: MTP weights, `sampled_token[0..depth]`, and scratch buffers stay live on `stream`.
                        unsafe {
                            self.ops.embed_gather(
                                &self.stream,
                                self.weights.embed_tokens,
                                cur_tok_ptr,
                                self.scratch.embed.device_ptr(),
                                1,
                                h,
                            )?;
                            self.ops.mtp_combine(
                                &self.stream,
                                MtpCombineArgs {
                                    embed: self.scratch.embed.device_ptr(),
                                    hidden_state: cur_hidden_ptr,
                                    embed_norm_w: *embed_norm,
                                    hidden_norm_w: *hidden_norm,
                                    out: self.scratch.mtp_combined.device_ptr(),
                                    hidden: h,
                                    eps: self.config.rms_norm_eps,
                                },
                            )?;
                            self.linear.forward(
                                &self.stream,
                                eh_proj,
                                self.scratch.mtp_combined.device_ptr(),
                                self.scratch.mtp_hidden.device_ptr(),
                                1,
                            )?;
                            self.ops.rmsnorm(
                                &self.stream,
                                RmsNormArgs {
                                    x: self.scratch.mtp_hidden.device_ptr(),
                                    weight: *head_norm,
                                    out: self.scratch.mtp_normed.device_ptr(),
                                    rows: 1,
                                    dim: h,
                                    eps: self.config.rms_norm_eps,
                                },
                            )?;
                            if fused_bf16 {
                                self.ops.lm_head_argmax(
                                    &self.stream,
                                    LmHeadArgmaxArgs {
                                        weight: self.weights.lm_head.data,
                                        x: self.scratch.mtp_normed.device_ptr(),
                                        partial_val: self.scratch.lm_argmax_val.device_ptr(),
                                        partial_idx: self.scratch.lm_argmax_idx.device_ptr(),
                                        out_token: out_tok_ptr,
                                        vocab_size: vocab,
                                        hidden: h,
                                        num_blocks: blocks,
                                    },
                                )?;
                            } else {
                                self.linear.forward(
                                    &self.stream,
                                    &self.weights.lm_head,
                                    self.scratch.mtp_normed.device_ptr(),
                                    self.scratch.logits.device_ptr(),
                                    1,
                                )?;
                                self.ops.sample_logits(
                                    &self.stream,
                                    SampleArgs {
                                        logits: self.scratch.logits.device_ptr(),
                                        scratch_probs: self.scratch.sample_probs.device_ptr(),
                                        out_token: out_tok_ptr,
                                        vocab_size: vocab,
                                        temperature: 0.0,
                                        top_k: 1,
                                        top_p: 1.0,
                                        seed: 0,
                                    },
                                )?;
                            }
                        }
                        cur_tok_ptr = out_tok_ptr;
                        cur_hidden_ptr = self.scratch.mtp_normed.device_ptr();
                    }
                    let mut raw = vec![0u8; depth * 4];
                    self.scratch
                        .sampled_token
                        .read_to_host_on_stream(&mut raw, &self.stream)?;
                    return Ok(raw
                        .chunks_exact(4)
                        .map(|c| (u32::from_le_bytes(c.try_into().unwrap()), None))
                        .collect());
                }

                let mut drafts = Vec::with_capacity(depth);
                let mut cur_tok = seed_token;
                let mut cur_hidden_ptr = self.slots[slot].last_hidden.device_ptr();

                for _ in 0..depth {
                    if cur_tok >= vocab {
                        break;
                    }
                    self.scratch
                        .token_ids
                        .write_from_host_on_stream(&cur_tok.to_le_bytes(), &self.stream)?;
                    // SAFETY: MTP weights and scratch buffers are sized for `h` and `vocab_size`.
                    unsafe {
                        self.ops.embed_gather(
                            &self.stream,
                            self.weights.embed_tokens,
                            self.scratch.token_ids.device_ptr(),
                            self.scratch.embed.device_ptr(),
                            1,
                            h,
                        )?;
                        self.ops.mtp_combine(
                            &self.stream,
                            MtpCombineArgs {
                                embed: self.scratch.embed.device_ptr(),
                                hidden_state: cur_hidden_ptr,
                                embed_norm_w: *embed_norm,
                                hidden_norm_w: *hidden_norm,
                                out: self.scratch.mtp_combined.device_ptr(),
                                hidden: h,
                                eps: self.config.rms_norm_eps,
                            },
                        )?;
                        self.linear.forward(
                            &self.stream,
                            eh_proj,
                            self.scratch.mtp_combined.device_ptr(),
                            self.scratch.mtp_hidden.device_ptr(),
                            1,
                        )?;
                        self.ops.rmsnorm(
                            &self.stream,
                            RmsNormArgs {
                                x: self.scratch.mtp_hidden.device_ptr(),
                                weight: *head_norm,
                                out: self.scratch.mtp_normed.device_ptr(),
                                rows: 1,
                                dim: h,
                                eps: self.config.rms_norm_eps,
                            },
                        )?;
                        self.linear.forward(
                            &self.stream,
                            &self.weights.lm_head,
                            self.scratch.mtp_normed.device_ptr(),
                            self.scratch.logits.device_ptr(),
                            1,
                        )?;
                    }
                    let mut host_bf16 = vec![0u8; vocab as usize * 2];
                    self.scratch
                        .logits
                        .read_to_host_on_stream(&mut host_bf16, &self.stream)?;
                    let logits = bf16_bytes_to_f32(&host_bf16);
                    let mut counter = self.slot_draw_counters[slot];
                    counter = counter.wrapping_add(1);
                    self.slot_draw_counters[slot] = counter;
                    let probs = filtered_probs(&logits, sampling);
                    let mtp_seed =
                        Some(sampling.seed.unwrap_or(0x9E37_79B9_7F4A_7C15) ^ MTP_RNG_DOMAIN);
                    let next_tok = sample_from_probs(&probs, mtp_seed, counter);
                    drafts.push((next_tok, Some(probs)));
                    cur_tok = next_tok;
                    cur_hidden_ptr = self.scratch.mtp_normed.device_ptr();
                }
                Ok(drafts)
            }
        }
    }

    fn run_batched_decode_layer(
        &self,
        layer_idx: usize,
        slot_indices: &[usize],
        start_positions: &[usize],
        record_spec_snapshots: bool,
    ) -> Result<()> {
        let batch = slot_indices.len();
        let h = self.config.hidden_size;

        if let Some(LayerPleWeights::Official {
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            conv_kernel,
            dilation,
        }) = &self.weights.layers[layer_idx].ple
        {
            run_official_ple_batch(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.slots,
                slot_indices,
                if record_spec_snapshots {
                    self.spec_ring.as_ref()
                } else {
                    None
                },
                key_proj,
                value_proj,
                *norm_key,
                *norm_query,
                *norm_conv,
                *conv_w,
                *conv_kernel,
                *dilation,
                &self.scratch,
                &self.config,
            )?;
        }

        run_hyperconn_in(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].mixer_hc,
            &self.scratch,
            &self.config,
            batch,
        )?;
        self.capture_dflash(layer_idx, batch)?;

        match (
            &self.config.layers[layer_idx].mixer,
            &self.weights.layers[layer_idx].mixer,
        ) {
            (
                MixerSpec::GatedDeltaNet {
                    qk_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    sigmoid_gate,
                },
                MixerWeights::GatedDeltaNet(w),
            ) => {
                let qkv_dim = (2 * qk_heads + v_heads) * head_dim;
                let v_dim = v_heads * head_dim;
                let ring = self
                    .spec_ring
                    .as_ref()
                    .filter(|_| record_spec_snapshots && batch <= 8);
                let replay = ring
                    .and_then(|r| r.replay.get(layer_idx))
                    .and_then(Option::as_ref);
                // Retain the raw convolution input at its producer, avoiding a device copy.
                let raw_qkv =
                    replay.map_or(self.scratch.qkv.device_ptr(), |r| r.raw_qkv.device_ptr());
                // Batched linear projections share one weight read across all `batch` sequences!
                unsafe {
                    self.linear.forward_pair(
                        &self.stream,
                        &w.in_proj_qkv,
                        raw_qkv,
                        &w.in_proj_z,
                        self.scratch.z_raw.device_ptr(),
                        self.scratch.x_norm.device_ptr(),
                        batch,
                    )?;
                    self.linear.forward(
                        &self.stream,
                        &w.in_proj_ab,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.ab_raw.device_ptr(),
                        batch,
                    )?;
                }
                if let Some(ring) = ring {
                    let state = self.slots[slot_indices[0]].layers[layer_idx]
                        .as_ref()
                        .expect("GDN layer state");
                    let conv = GdnConvArgs {
                        qkv_in: raw_qkv,
                        conv_w: w.conv_w,
                        conv_tail: state.conv_tail.device_ptr(),
                        qkv_out: self.scratch.qkv_conv.device_ptr(),
                        tokens: batch as u32,
                        qkv_dim,
                        conv_k: *conv_kernel,
                    };
                    let recurrence = GdnRecurrenceArgs {
                        qkv_conv: self.scratch.qkv_conv.device_ptr(),
                        z_raw: self.scratch.z_raw.device_ptr(),
                        ab_raw: self.scratch.ab_raw.device_ptr(),
                        a_log: w.a_log,
                        dt_bias: w.dt_bias,
                        norm_w: w.norm,
                        rec_state: state.rec_state.device_ptr(),
                        out: self.scratch.gdn_out.device_ptr(),
                        tokens: batch as u32,
                        qk_heads: *qk_heads,
                        v_heads: *v_heads,
                        head_dim: *head_dim,
                        eps: self.config.rms_norm_eps,
                        use_sigmoid_gate: *sigmoid_gate,
                    };
                    // SAFETY: the ring is sized for every verification row, and the stream
                    // preserves these layer inputs until commit_speculative_prefix.
                    unsafe {
                        if let Some(replay) = replay {
                            self.ops.gdn_conv_readonly(&self.stream, conv)?;
                            self.ops.gdn_verify_readonly128(
                                &self.stream,
                                recurrence,
                                replay.updates.device_ptr(),
                            )?;
                        } else {
                            let index = ring.steps[0]
                                .iter()
                                .position(|backup| backup.layer_idx == layer_idx)
                                .expect("GDN layer backup");
                            let first = &ring.steps[0][index];
                            let stride = ring.steps.get(1).map_or(0, |step| {
                                step[index].rec_state.device_ptr().0
                                    - first.rec_state.device_ptr().0
                            });
                            self.ops.gdn_verify_conv(
                                &self.stream,
                                conv,
                                first.conv_tail.device_ptr(),
                                stride,
                            )?;
                            self.ops.gdn_verify_recurrence(
                                &self.stream,
                                recurrence,
                                first.rec_state.device_ptr(),
                                stride,
                            )?;
                        }
                    }
                } else {
                    for (row_idx, &slot) in slot_indices.iter().enumerate() {
                        let Some(rec) = &self.slots[slot].layers[layer_idx] else {
                            unreachable!();
                        };
                        let conv_tail = &rec.conv_tail;
                        let rec_state = &rec.rec_state;
                        let qkv_off = row_idx * qkv_dim as usize * 2;
                        let v_off = row_idx * v_dim as usize * 2;
                        let ab_off = row_idx * (2 * *v_heads as usize) * 2;
                        unsafe {
                            self.ops.gdn_conv1d_silu(
                                &self.stream,
                                GdnConvArgs {
                                    qkv_in: self.scratch.qkv.device_ptr().offset(qkv_off),
                                    conv_w: w.conv_w,
                                    conv_tail: conv_tail.device_ptr(),
                                    qkv_out: self.scratch.qkv_conv.device_ptr().offset(qkv_off),
                                    tokens: 1,
                                    qkv_dim,
                                    conv_k: *conv_kernel,
                                },
                            )?;
                            self.ops.gdn_decode_step(
                                &self.stream,
                                GdnDecodeArgs {
                                    qkv_conv: self.scratch.qkv_conv.device_ptr().offset(qkv_off),
                                    z_raw: self.scratch.z_raw.device_ptr().offset(v_off),
                                    ab_raw: self.scratch.ab_raw.device_ptr().offset(ab_off),
                                    a_log: w.a_log,
                                    dt_bias: w.dt_bias,
                                    norm_w: w.norm,
                                    rec_state: rec_state.device_ptr(),
                                    out: self.scratch.gdn_out.device_ptr().offset(v_off),
                                    qk_heads: *qk_heads,
                                    v_heads: *v_heads,
                                    head_dim: *head_dim,
                                    eps: self.config.rms_norm_eps,
                                    use_sigmoid_gate: *sigmoid_gate,
                                },
                            )?;
                            if record_spec_snapshots
                                && let Some(ring) = &self.spec_ring
                                && let Some(step_backups) = ring.steps.get(row_idx)
                                && let Some(backup) =
                                    step_backups.iter().find(|b| b.layer_idx == layer_idx)
                            {
                                self.ops.gdn_rollback(
                                    &self.stream,
                                    GdnRollbackArgs {
                                        dst_rec_state: backup.rec_state.device_ptr(),
                                        src_rec_state: rec_state.device_ptr(),
                                        rec_f32_count: backup.rec_f32_count,
                                        dst_conv_tail: backup.conv_tail.device_ptr(),
                                        src_conv_tail: conv_tail.device_ptr(),
                                        conv_bf16_count: backup.conv_bf16_count,
                                    },
                                )?;
                            }
                        }
                    }
                }
                unsafe {
                    self.linear.forward(
                        &self.stream,
                        &w.out_proj,
                        self.scratch.gdn_out.device_ptr(),
                        self.scratch.mixer_out.device_ptr(),
                        batch,
                    )?;
                }
            }
            (
                MixerSpec::SparseAttention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    rope_dim,
                    indexer,
                },
                MixerWeights::SparseAttention(w),
            ) if record_spec_snapshots => {
                let qsa_idx_tail = self.slots[slot_indices[0]].qsa_idx_tails[layer_idx]
                    .as_ref()
                    .map(Region::device_ptr);
                let all_hot = self.slots[slot_indices[0]].all_kv_hot(start_positions[0] + batch);
                run_qsa_mixer(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    w,
                    self.kv_pool.layer(layer_idx),
                    Some(self.slots[slot_indices[0]].kv_block_table.device_ptr()),
                    qsa_idx_tail,
                    self.spec_ring.as_ref().map(|ring| (ring, layer_idx)),
                    &self.scratch,
                    batch,
                    start_positions[0] as u32,
                    Some(self.scratch.decode_pos.device_ptr()),
                    true,
                    all_hot,
                    *q_heads,
                    *kv_heads,
                    *head_dim,
                    *rope_dim,
                    indexer,
                    self.config.rms_norm_eps,
                    self.config.rope_theta as f32,
                )?;
            }
            (
                MixerSpec::SparseAttention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    rope_dim,
                    indexer,
                },
                MixerWeights::SparseAttention(w),
            ) => {
                let q_dim = (q_heads * head_dim) as usize;
                let kv_dim = (kv_heads * head_dim) as usize;
                let idx_q_dim = (indexer.heads * indexer.head_dim) as usize;
                let idx_k_dim = indexer.head_dim as usize;
                let scores_stride = self.scratch.max_num_blocks as u32;
                let kv_mode = match self.kv_precision {
                    KvPrecision::Bf16 => 0u32,
                    KvPrecision::Fp8 => 1u32,
                    KvPrecision::Nvfp4 => 2u32,
                };
                // Batched Q/K/V/indexer projections share one weight read across all `batch` sequences!
                unsafe {
                    if w.has_q_gate {
                        self.linear.forward(
                            &self.stream,
                            &w.q_proj,
                            self.scratch.x_norm.device_ptr(),
                            self.scratch.q_gate_raw.device_ptr(),
                            batch,
                        )?;
                        self.ops.split_q_gate(
                            &self.stream,
                            self.scratch.q_gate_raw.device_ptr(),
                            self.scratch.q.device_ptr(),
                            self.scratch.q_gate.device_ptr(),
                            batch as u32,
                            *q_heads,
                            *head_dim,
                        )?;
                    } else {
                        self.linear.forward(
                            &self.stream,
                            &w.q_proj,
                            self.scratch.x_norm.device_ptr(),
                            self.scratch.q.device_ptr(),
                            batch,
                        )?;
                    }
                    self.linear.forward(
                        &self.stream,
                        &w.k_proj,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.k.device_ptr(),
                        batch,
                    )?;
                    self.linear.forward(
                        &self.stream,
                        &w.v_proj,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.v.device_ptr(),
                        batch,
                    )?;
                    self.linear.forward(
                        &self.stream,
                        &w.index_q_proj,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.idx_q.device_ptr(),
                        batch,
                    )?;
                    self.linear.forward(
                        &self.stream,
                        &w.index_k_proj,
                        self.scratch.x_norm.device_ptr(),
                        self.scratch.idx_k.device_ptr(),
                        batch,
                    )?;
                }
                let kv_layer = self.kv_pool.layer(layer_idx);
                let ks_ptr = kv_layer.k_scales.as_ref().map(Region::device_ptr);
                let vs_ptr = kv_layer.v_scales.as_ref().map(Region::device_ptr);
                for (row_idx, (&slot, &pos)) in
                    slot_indices.iter().zip(start_positions.iter()).enumerate()
                {
                    let block_table = Some(self.slots[slot].kv_block_table.device_ptr());
                    let start_pos = pos as u32;
                    let q_ptr = self.scratch.q.device_ptr().offset(row_idx * q_dim * 2);
                    let k_ptr = self.scratch.k.device_ptr().offset(row_idx * kv_dim * 2);
                    let v_ptr = self.scratch.v.device_ptr().offset(row_idx * kv_dim * 2);
                    let iq_ptr = self
                        .scratch
                        .idx_q
                        .device_ptr()
                        .offset(row_idx * idx_q_dim * 2);
                    let ik_ptr = self
                        .scratch
                        .idx_k
                        .device_ptr()
                        .offset(row_idx * idx_k_dim * 2);
                    let out_ptr = self
                        .scratch
                        .attn_out
                        .device_ptr()
                        .offset(row_idx * q_dim * 2);
                    let grid_blocks = (start_pos + 1)
                        .div_ceil(indexer.block_tokens)
                        .min(scores_stride)
                        .div_ceil(128)
                        .clamp(1, 256);

                    unsafe {
                        self.ops.head_rmsnorm_rope(
                            &self.stream,
                            HeadNormRopeArgs {
                                x: q_ptr,
                                weight: w.q_norm,
                                pos_ptr: None,
                                tokens: 1,
                                start_pos,
                                heads: *q_heads,
                                head_dim: *head_dim,
                                rope_dim: *rope_dim,
                                eps: self.config.rms_norm_eps,
                                rope_theta: self.config.rope_theta as f32,
                            },
                        )?;
                        self.ops.head_rmsnorm_rope(
                            &self.stream,
                            HeadNormRopeArgs {
                                x: k_ptr,
                                weight: w.k_norm,
                                pos_ptr: None,
                                tokens: 1,
                                start_pos,
                                heads: *kv_heads,
                                head_dim: *head_dim,
                                rope_dim: *rope_dim,
                                eps: self.config.rms_norm_eps,
                                rope_theta: self.config.rope_theta as f32,
                            },
                        )?;
                        if let Some(iqn) = w.idx_q_norm {
                            self.ops.head_rmsnorm_rope(
                                &self.stream,
                                HeadNormRopeArgs {
                                    x: iq_ptr,
                                    weight: iqn,
                                    pos_ptr: None,
                                    tokens: 1,
                                    start_pos,
                                    heads: indexer.heads,
                                    head_dim: indexer.head_dim,
                                    rope_dim: (*rope_dim).min(indexer.head_dim),
                                    eps: self.config.rms_norm_eps,
                                    rope_theta: self.config.rope_theta as f32,
                                },
                            )?;
                        }
                        let qsa_tail_ptr = self.slots[slot].qsa_idx_tails[layer_idx]
                            .as_ref()
                            .map(Region::device_ptr);
                        let use_compressed = kv_layer.compressed_block_size > 0
                            && w.idx_k_norm.is_some()
                            && qsa_tail_ptr.is_some();
                        let append_idx_dim = if use_compressed { 0 } else { indexer.head_dim };
                        let (cold_k, cold_v, cold_ks, cold_vs, hot_vram_tokens) =
                            kv_layer.cold_ptrs();
                        if kv_mode == 0 {
                            self.ops.kv_cache_append(
                                &self.stream,
                                KvAppendArgs {
                                    k_in: k_ptr,
                                    v_in: v_ptr,
                                    idx_k_in: ik_ptr,
                                    k_cache: kv_layer.k_cache.device_ptr(),
                                    v_cache: kv_layer.v_cache.device_ptr(),
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    cold_k_cache: cold_k,
                                    cold_v_cache: cold_v,
                                    hot_vram_tokens,
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    kv_dim: kv_dim as u32,
                                    idx_dim: append_idx_dim,
                                },
                            )?;
                        } else {
                            self.ops.kv_cache_append_quant(
                                &self.stream,
                                KvAppendQuantArgs {
                                    k_in: k_ptr,
                                    v_in: v_ptr,
                                    idx_k_in: ik_ptr,
                                    k_cache: kv_layer.k_cache.device_ptr(),
                                    v_cache: kv_layer.v_cache.device_ptr(),
                                    k_scales: ks_ptr.expect("quantized KV scales"),
                                    v_scales: vs_ptr.expect("quantized KV scales"),
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    cold_k_cache: cold_k,
                                    cold_v_cache: cold_v,
                                    cold_k_scales: cold_ks,
                                    cold_v_scales: cold_vs,
                                    hot_vram_tokens,
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    kv_heads: *kv_heads,
                                    head_dim: *head_dim,
                                    idx_dim: append_idx_dim,
                                    kv_mode,
                                },
                            )?;
                        }
                        if use_compressed {
                            let ikn = w.idx_k_norm.expect("checked above");
                            let tail_ptr = qsa_tail_ptr.expect("checked above");
                            self.ops.qsa_compress_idx_k(
                                &self.stream,
                                QsaCompressIdxArgs {
                                    idx_k_in: ik_ptr,
                                    idx_k_tail: tail_ptr,
                                    idx_k_norm: ikn,
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    idx_dim: indexer.head_dim,
                                    rope_dim: (*rope_dim).min(indexer.head_dim),
                                    block_size: indexer.block_tokens,
                                    eps: self.config.rms_norm_eps,
                                    rope_theta: self.config.rope_theta as f32,
                                },
                            )?;
                            let comp_grid = ((start_pos + 1) / indexer.block_tokens)
                                .min(scores_stride)
                                .div_ceil(4)
                                .clamp(1, 512);
                            self.ops.qsa_index_topk_compressed(
                                &self.stream,
                                QsaIndexCompressedArgs {
                                    idx_q: iq_ptr,
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    block_scores: self.scratch.block_scores.device_ptr(),
                                    selected_blocks: self.scratch.sel_blocks.device_ptr(),
                                    selected_counts: self.scratch.sel_counts.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    idx_heads: indexer.heads,
                                    idx_head_dim: indexer.head_dim,
                                    block_size: indexer.block_tokens,
                                    scores_stride,
                                    grid_blocks: comp_grid,
                                    topk_blocks: indexer.max_blocks,
                                    long_prefill: false,
                                },
                            )?;
                        } else if let Some(ikn) = w.idx_k_norm {
                            let official_grid = ((start_pos + 1) / indexer.block_tokens)
                                .min(scores_stride)
                                .clamp(1, 256);
                            self.ops.qsa_index_topk_official(
                                &self.stream,
                                QsaIndexOfficialArgs {
                                    idx_q: iq_ptr,
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    idx_k_norm: ikn,
                                    block_scores: self.scratch.block_scores.device_ptr(),
                                    selected_blocks: self.scratch.sel_blocks.device_ptr(),
                                    selected_counts: self.scratch.sel_counts.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    idx_heads: indexer.heads,
                                    idx_head_dim: indexer.head_dim,
                                    rope_dim: (*rope_dim).min(indexer.head_dim),
                                    block_size: indexer.block_tokens,
                                    scores_stride,
                                    grid_blocks: official_grid,
                                    topk_blocks: indexer.max_blocks,
                                    eps: self.config.rms_norm_eps,
                                    rope_theta: self.config.rope_theta as f32,
                                },
                            )?;
                        } else {
                            self.ops.qsa_index_topk(
                                &self.stream,
                                QsaIndexArgs {
                                    idx_q: iq_ptr,
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    idx_head_weights: w.index_head_weights,
                                    block_scores: self.scratch.block_scores.device_ptr(),
                                    selected_blocks: self.scratch.sel_blocks.device_ptr(),
                                    selected_counts: self.scratch.sel_counts.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    tokens: 1,
                                    start_pos,
                                    idx_heads: indexer.heads,
                                    idx_head_dim: indexer.head_dim,
                                    block_size: indexer.block_tokens,
                                    scores_stride,
                                    grid_blocks,
                                    topk_blocks: indexer.max_blocks,
                                },
                            )?;
                        }
                        let row_all_hot = self.slots[slot].all_kv_hot(start_pos as usize + 1);
                        let stage = self
                            .scratch
                            .qsa_kv_stage
                            .as_ref()
                            .filter(|_| kv_layer.needs_staging(row_all_hot));
                        let (k_p, v_p, ks_p, vs_p, sb_p, bt_p, stage_orig) = if let Some(stage) =
                            stage
                        {
                            let (kv_row, sc_row) =
                                kv_row_and_scale_bytes(*kv_heads, *head_dim, kv_layer.kv_precision);
                            let batch_sel_stride = if w.idx_k_norm.is_some() {
                                indexer.max_blocks + 1
                            } else {
                                indexer.max_blocks
                            };
                            self.ops.qsa_stage_sparse_kv(
                                &self.stream,
                                QsaStageKvArgs {
                                    src_k: kv_layer.k_cache.device_ptr(),
                                    src_v: kv_layer.v_cache.device_ptr(),
                                    src_k_scales: ks_ptr,
                                    src_v_scales: vs_ptr,
                                    cold_src_k: cold_k,
                                    cold_src_v: cold_v,
                                    cold_src_k_scales: cold_ks,
                                    cold_src_v_scales: cold_vs,
                                    hot_vram_tokens,
                                    dst_k: stage.k.device_ptr(),
                                    dst_v: stage.v.device_ptr(),
                                    dst_k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                                    dst_v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                                    sel_blocks: self.scratch.sel_blocks.device_ptr(),
                                    sel_counts: self.scratch.sel_counts.device_ptr(),
                                    hash_key: stage.hash_key.device_ptr(),
                                    hash_val: stage.hash_val.device_ptr(),
                                    unique_blocks: stage.unique_blocks.device_ptr(),
                                    staged_sel_blocks: stage.sel_blocks.device_ptr(),
                                    stage_count: stage.stage_count.device_ptr(),
                                    pos_ptr: None,
                                    block_table,
                                    start_pos,
                                    rows: 1,
                                    sel_stride: batch_sel_stride,
                                    hash_mask: stage.hash_mask,
                                    prefix_only: false,
                                    block_size: indexer.block_tokens,
                                    kv_row_bytes: kv_row,
                                    scale_row_bytes: sc_row,
                                    max_unique_blocks: batch_sel_stride
                                        .min(stage.max_unique_blocks),
                                },
                            )?;
                            (
                                stage.k.device_ptr(),
                                stage.v.device_ptr(),
                                stage.k_scales.as_ref().map(Region::device_ptr),
                                stage.v_scales.as_ref().map(Region::device_ptr),
                                stage.sel_blocks.device_ptr(),
                                None,
                                Some(stage.unique_blocks.device_ptr()),
                            )
                        } else {
                            (
                                kv_layer.k_cache.device_ptr(),
                                kv_layer.v_cache.device_ptr(),
                                ks_ptr,
                                vs_ptr,
                                self.scratch.sel_blocks.device_ptr(),
                                block_table,
                                None,
                            )
                        };
                        self.ops.qsa_flash_decode(
                            &self.stream,
                            QsaFlashDecodeArgs {
                                rows: 1,
                                selected_stride: 0,
                                q: q_ptr,
                                k_cache: k_p,
                                v_cache: v_p,
                                k_scales: ks_p,
                                v_scales: vs_p,
                                selected_blocks: sb_p,
                                selected_counts: self.scratch.sel_counts.device_ptr(),
                                partial_m: self.scratch.qsa_split_m.device_ptr(),
                                partial_l: self.scratch.qsa_split_l.device_ptr(),
                                partial_o: self.scratch.qsa_split_o.device_ptr(),
                                out: out_ptr,
                                pos_ptr: None,
                                block_table: bt_p,
                                stage_orig_blocks: stage_orig,
                                start_pos,
                                q_heads: *q_heads,
                                kv_heads: *kv_heads,
                                head_dim: *head_dim,
                                block_size: indexer.block_tokens,
                                num_splits: QSA_DECODE_SPLITS as u32,
                                kv_mode,
                            },
                        )?;
                    }
                }
                unsafe {
                    if w.has_q_gate {
                        self.ops.mul_sigmoid_inplace(
                            &self.stream,
                            self.scratch.attn_out.device_ptr(),
                            self.scratch.q_gate.device_ptr(),
                            (batch * q_dim) as u32,
                        )?;
                    }
                    self.linear.forward(
                        &self.stream,
                        &w.o_proj,
                        self.scratch.attn_out.device_ptr(),
                        self.scratch.mixer_out.device_ptr(),
                        batch,
                    )?;
                }
            }
            _ => unreachable!("mixer weights match layer spec"),
        }

        if let Some(LayerPleWeights::LegacyProj(ple_proj)) = &self.weights.layers[layer_idx].ple {
            unsafe {
                self.linear.forward(
                    &self.stream,
                    ple_proj,
                    self.scratch.ple_gathered.device_ptr(),
                    self.scratch.ple_delta.device_ptr(),
                    batch,
                )?;
                self.ops.add_inplace(
                    &self.stream,
                    self.scratch.mixer_out.device_ptr(),
                    self.scratch.ple_delta.device_ptr(),
                    (batch * h as usize) as u32,
                )?;
            }
        }

        run_hyperconn_out(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].mixer_hc,
            self.scratch.mixer_out.device_ptr(),
            &self.scratch,
            &self.config,
            batch,
        )?;
        run_hyperconn_in(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].ffn_hc,
            &self.scratch,
            &self.config,
            batch,
        )?;

        let FfnSpec::Moe {
            routed_experts,
            active_experts,
            expert_intermediate,
            shared_intermediate,
        } = self.config.layers[layer_idx].ffn;
        run_moe_ffn(
            &self.ops,
            &self.linear,
            &self.stream,
            layer_idx,
            &self.weights.layers[layer_idx].moe,
            self.expert_cache.as_ref(),
            &self.scratch,
            batch,
            h,
            routed_experts,
            active_experts,
            expert_intermediate,
            shared_intermediate,
            record_spec_snapshots,
            self.routing_policy,
        )?;

        run_hyperconn_out(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].ffn_hc,
            self.scratch.ffn_out.device_ptr(),
            &self.scratch,
            &self.config,
            batch,
        )?;
        Ok(())
    }

    fn ensure_decode_graph(&mut self, fused_greedy: bool, kv_staged: bool) -> Result<()> {
        let stage_idx = usize::from(kv_staged);
        let present = if fused_greedy {
            self.graphs.greedy[stage_idx].is_some()
        } else {
            self.graphs.logits[stage_idx].is_some()
        };
        if present {
            return Ok(());
        }
        self.stream.synchronize()?;
        let captured = self.capture_decode_graph(fused_greedy, kv_staged)?;
        if fused_greedy {
            self.graphs.greedy[stage_idx] = Some(captured);
        } else {
            self.graphs.logits[stage_idx] = Some(captured);
        }
        Ok(())
    }

    fn capture_decode_graph(
        &self,
        fused_greedy: bool,
        kv_staged: bool,
    ) -> Result<CapturedDecodeGraph> {
        let pos_ptr = Some(self.scratch.decode_pos.device_ptr());
        let all_hot = !kv_staged;
        let ple_layer = self
            .ple_ring
            .as_ref()
            .and_then(|_| self.config.ple.as_ref().map(|p| p.layer as usize));

        if let Some(split_at) = ple_layer {
            let cap_pre = GraphCapture::begin(&self.stream)?;
            self.record_decode_stem()?;
            for layer_idx in 0..split_at {
                self.record_layer_ops(
                    0,
                    layer_idx,
                    1,
                    0,
                    pos_ptr,
                    true,
                    all_hot,
                    self.expert_cache.as_ref(),
                    None,
                    None,
                )?;
            }
            let pre_ple = cap_pre.finish()?;

            let cap_post = GraphCapture::begin(&self.stream)?;
            for layer_idx in split_at..self.config.layers.len() {
                self.record_layer_ops(
                    0,
                    layer_idx,
                    1,
                    0,
                    pos_ptr,
                    true,
                    all_hot,
                    self.expert_cache.as_ref(),
                    None,
                    None,
                )?;
            }
            self.record_decode_head(fused_greedy)?;
            let post_ple = cap_post.finish()?;

            Ok(CapturedDecodeGraph::SplitPle { pre_ple, post_ple })
        } else {
            let cap = GraphCapture::begin(&self.stream)?;
            self.record_decode_stem()?;
            for layer_idx in 0..self.config.layers.len() {
                self.record_layer_ops(
                    0,
                    layer_idx,
                    1,
                    0,
                    pos_ptr,
                    true,
                    all_hot,
                    self.expert_cache.as_ref(),
                    None,
                    None,
                )?;
            }
            self.record_decode_head(fused_greedy)?;
            Ok(CapturedDecodeGraph::Single(cap.finish()?))
        }
    }

    fn record_decode_stem(&self) -> Result<()> {
        let h = self.config.hidden_size;
        let b = self.config.hyper_branches;
        // SAFETY: `token_ids`, `embed`, and `residual_stream` are sized for >= 1 token.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                1,
                h,
            )?;
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                1,
                b,
                h,
            )?;
        }
        Ok(())
    }

    fn record_decode_head(&self, fused_greedy: bool) -> Result<()> {
        let h = self.config.hidden_size;
        run_final_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.final_norm,
            &self.scratch,
            &self.config,
            1,
        )?;
        // SAFETY: head buffers remain live for the lifetime of the captured graph.
        unsafe {
            if fused_greedy {
                let blocks = self
                    .config
                    .vocab_size
                    .div_ceil(8)
                    .min(LM_ARGMAX_BLOCKS as u32)
                    .max(1);
                self.ops.lm_head_argmax(
                    &self.stream,
                    LmHeadArgmaxArgs {
                        weight: self.weights.lm_head.data,
                        x: self.scratch.final_norm.device_ptr(),
                        partial_val: self.scratch.lm_argmax_val.device_ptr(),
                        partial_idx: self.scratch.lm_argmax_idx.device_ptr(),
                        out_token: self.scratch.sampled_token.device_ptr(),
                        vocab_size: self.config.vocab_size,
                        hidden: h,
                        num_blocks: blocks,
                    },
                )?;
            } else {
                self.linear.forward(
                    &self.stream,
                    &self.weights.lm_head,
                    self.scratch.final_norm.device_ptr(),
                    self.scratch.logits.device_ptr(),
                    1,
                )?;
            }
        }
        Ok(())
    }

    fn validate_input_tokens_slot(&self, slot: usize, tokens: &[u32]) -> Result<()> {
        let end_len = self.slots[slot].pos() + tokens.len();
        let cap = self.max_context.min(self.slots[slot].kv_capacity_tokens());
        if end_len > cap {
            return Err(EngineError::SequenceOverflow {
                len: end_len,
                max: cap,
            });
        }
        for &tok in tokens {
            if tok >= self.config.vocab_size {
                return Err(EngineError::InvalidTokenId {
                    token: tok,
                    vocab_size: self.config.vocab_size,
                });
            }
        }
        Ok(())
    }

    fn forward_chunk_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        capture: Option<&mut Vec<CapturedTensor>>,
        moe_capture: Option<MoeCaptureCallback<'_>>,
    ) -> Result<()> {
        let output = if capture.is_some() {
            PrefillOutput::AllLogits
        } else {
            PrefillOutput::AllHidden
        };
        self.forward_prefill_chunk(slot, tokens, output, capture, moe_capture)
    }

    fn upload_prefill_inputs(&mut self, tokens: &[u32]) -> Result<()> {
        self.prefill_inputs[self.prefill_input_index].copy_to(
            tokens,
            &self.scratch.token_ids,
            &self.stream,
        )?;
        self.prefill_input_index ^= 1;
        Ok(())
    }

    fn forward_prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        output: PrefillOutput,
        mut capture: Option<&mut Vec<CapturedTensor>>,
        mut moe_capture: Option<MoeCaptureCallback<'_>>,
    ) -> Result<()> {
        let _fp4_prefill = self
            .linear
            .shared_gemm
            .scope_fp4_prefill(matches!(output, PrefillOutput::State));
        let t = tokens.len();
        let t_u32 = t as u32;
        let h = self.config.hidden_size;
        let b = self.config.hyper_branches;
        let start_pos = self.slots[slot].pos();
        self.prepare_tiered_step_prefill(t >= 4)?;

        self.last_logits_rows = 0;
        self.upload_prefill_inputs(tokens)?;
        self.slots[slot].token_history.extend_from_slice(tokens);

        // SAFETY: `tokens` were validated against `vocab_size` and `t <= scratch.max_tokens`.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                t_u32,
                h,
            )?;
        }
        if let Some(sink) = capture.as_deref_mut() {
            capture_bf16(
                &self.stream,
                &self.scratch.embed,
                "embed",
                &[t as u64, u64::from(h)],
                sink,
            )?;
        }

        // SAFETY: `embed` and `residual_stream` are sized for `t <= scratch.max_tokens`.
        unsafe {
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                t_u32,
                b,
                h,
            )?;
        }

        self.enqueue_ple_prefetch_slot(slot, t, start_pos, false)?;

        for layer_idx in 0..self.config.layers.len() {
            let is_ple_layer = self.weights.layers[layer_idx].ple.is_some();
            if is_ple_layer && let Some(ring) = &self.ple_ring {
                self.stream.wait_event(&ring.ple_ready)?;
            }
            self.record_layer_ops(
                slot,
                layer_idx,
                t,
                start_pos,
                None,
                false,
                self.slots[slot].all_kv_hot(start_pos + t),
                self.expert_cache.as_ref(),
                capture.as_deref_mut(),
                match moe_capture.as_mut() {
                    Some(f) => Some(&mut **f),
                    None => None,
                },
            )?;
            if is_ple_layer && let Some(ring) = &mut self.ple_ring {
                ring.ple_consumed.record(&self.stream)?;
                ring.has_consumed = true;
            }
        }
        self.mark_tiered_step_logged(t)?;
        self.commit_dflash(slot, start_pos, 0, t)?;

        let (norm_rows, logits_rows) = match output {
            PrefillOutput::State => (0, 0),
            PrefillOutput::LastLogits => (1, 1),
            PrefillOutput::AllHidden => (t, 1),
            PrefillOutput::AllLogits => (t, t),
        };
        if norm_rows > 0 {
            run_final_norm_rows(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.final_norm,
                &self.scratch,
                &self.config,
                t - norm_rows..t,
            )?;
        }
        if let Some(sink) = moe_capture {
            let fn_bytes_len = t * h as usize * 2;
            let mut fn_buf = vec![0u8; fn_bytes_len];
            self.scratch
                .final_norm
                .subregion(0, fn_bytes_len)?
                .read_to_host_on_stream(&mut fn_buf, &self.stream)?;
            self.stream.synchronize()?;
            sink(self.config.layers.len(), &fn_buf, &[], &[])?;
        }
        if let Some(sink) = capture.as_deref_mut() {
            capture_bf16(
                &self.stream,
                &self.scratch.final_norm,
                "final_norm",
                &[t as u64, u64::from(h)],
                sink,
            )?;
        }

        let mut pending_mtp_sync: Option<(usize, usize)> = None;
        unsafe {
            if self.weights.mtp.is_some() && t > 0 {
                let h_bytes = h as usize * 2;
                let bh_bytes = b as usize * h_bytes;
                if self.mtp_kv_pool.is_some() {
                    if start_pos > 0 {
                        self.scratch
                            .ple_conv_out
                            .device_ptr()
                            .copy_from_device_async(
                                self.slots[slot].last_hidden_stream.device_ptr(),
                                bh_bytes,
                                &self.stream,
                            )?;
                        if t > 1 {
                            self.scratch
                                .ple_conv_out
                                .device_ptr()
                                .offset(bh_bytes)
                                .copy_from_device_async(
                                    self.scratch.residual_stream.device_ptr(),
                                    (t - 1) * bh_bytes,
                                    &self.stream,
                                )?;
                        }
                        pending_mtp_sync = Some((start_pos - 1, 0));
                    } else if t > 1 {
                        self.scratch
                            .ple_conv_out
                            .device_ptr()
                            .copy_from_device_async(
                                self.scratch.residual_stream.device_ptr(),
                                (t - 1) * bh_bytes,
                                &self.stream,
                            )?;
                        pending_mtp_sync = Some((0, 1));
                    }
                }
                if norm_rows > 0 {
                    self.slots[slot]
                        .last_hidden
                        .device_ptr()
                        .copy_from_device_async(
                            self.scratch
                                .final_norm
                                .device_ptr()
                                .offset((norm_rows - 1) * h_bytes),
                            h_bytes,
                            &self.stream,
                        )?;
                }
                self.slots[slot]
                    .last_hidden_stream
                    .device_ptr()
                    .copy_from_device_async(
                        self.scratch
                            .residual_stream
                            .device_ptr()
                            .offset((t - 1) * bh_bytes),
                        bh_bytes,
                        &self.stream,
                    )?;
            }
            if logits_rows > 0 {
                self.linear.forward(
                    &self.stream,
                    &self.weights.lm_head,
                    self.scratch
                        .final_norm
                        .device_ptr()
                        .offset((norm_rows - logits_rows) * h as usize * 2),
                    self.scratch.logits.device_ptr(),
                    logits_rows,
                )?;
            }
        }
        self.last_logits_rows = logits_rows;
        if let Some(sink) = capture {
            capture_bf16(
                &self.stream,
                &self.scratch.logits,
                "logits",
                &[t as u64, u64::from(self.config.vocab_size)],
                sink,
            )?;
        }
        if let Some((mtp_start_pos, tok_offset)) = pending_mtp_sync {
            self.sync_official_mtp_kv_from_device(
                slot,
                mtp_start_pos,
                self.scratch
                    .token_ids
                    .device_ptr()
                    .offset(tok_offset * size_of::<u32>()),
                t - tok_offset,
                self.scratch.ple_conv_out.device_ptr(),
            )?;
        }
        Ok(())
    }

    /// Populates `mtp_kv_pool` at sequence-relative positions `mtp_start_pos..`
    /// from `(hidden_streams[i], tokens[i])` pairs so official `mtp.layers.0`
    /// attends over the sequence's prior MTP context (F20).
    ///
    /// Leaves `scratch.final_norm`, `scratch.logits`, and `scratch.sampled_token` untouched.
    fn sync_official_mtp_kv(
        &mut self,
        slot: usize,
        mtp_start_pos: usize,
        tokens: &[u32],
        hidden_streams: DevicePtr,
    ) -> Result<()> {
        if tokens.is_empty() || self.mtp_kv_pool.is_none() {
            return Ok(());
        }
        self.upload_prefill_inputs(tokens)?;
        self.sync_official_mtp_kv_from_device(
            slot,
            mtp_start_pos,
            self.scratch.token_ids.device_ptr(),
            tokens.len(),
            hidden_streams,
        )
    }

    fn sync_official_mtp_kv_from_device(
        &self,
        slot: usize,
        mtp_start_pos: usize,
        token_ids: DevicePtr,
        tokens: usize,
        hidden_streams: DevicePtr,
    ) -> Result<()> {
        let Some(MtpWeights::Official(off)) = &self.weights.mtp else {
            return Ok(());
        };
        let Some(mtp_pool) = &self.mtp_kv_pool else {
            return Ok(());
        };
        let kv_cap = self.max_context.min(self.slots[slot].kv_capacity_tokens());
        if mtp_start_pos >= kv_cap {
            return Ok(());
        }
        let count = tokens.min(kv_cap - mtp_start_pos);
        if count == 0 {
            return Ok(());
        }

        let h = self.config.hidden_size;
        let b = self.config.hyper_branches;
        let c_u32 = count as u32;
        // SAFETY: `count <= scratch.max_tokens`, `hidden_streams` holds `count * b * h` BF16 values,
        // and all MTP weights / `mtp_pool` buffers stay live on `self.stream`.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                token_ids,
                self.scratch.embed.device_ptr(),
                c_u32,
                h,
            )?;
            self.ops.rmsnorm(
                &self.stream,
                RmsNormArgs {
                    x: self.scratch.embed.device_ptr(),
                    weight: off.pre_fc_norm_embedding,
                    out: self.scratch.x_mixed.device_ptr(),
                    rows: c_u32,
                    dim: h,
                    eps: self.config.rms_norm_eps,
                },
            )?;
            self.linear.forward(
                &self.stream,
                &off.fc_embedding,
                self.scratch.x_mixed.device_ptr(),
                self.scratch.mixer_out.device_ptr(),
                count,
            )?;
            self.ops.rmsnorm(
                &self.stream,
                RmsNormArgs {
                    x: hidden_streams,
                    weight: off.pre_fc_norm_hidden,
                    out: self.scratch.ple_conv_in.device_ptr(),
                    rows: c_u32,
                    dim: b * h,
                    eps: self.config.rms_norm_eps,
                },
            )?;
            self.linear.forward(
                &self.stream,
                &off.fc_hidden,
                self.scratch.ple_conv_in.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                count * b as usize,
            )?;
            self.ops.broadcast_add(
                &self.stream,
                self.scratch.residual_stream.device_ptr(),
                self.scratch.mixer_out.device_ptr(),
                c_u32,
                b,
                h,
            )?;
        }

        run_hyperconn_in(
            &self.ops,
            &self.linear,
            &self.stream,
            &off.layer.mixer_hc,
            &self.scratch,
            &self.config,
            count,
        )?;

        if let (
            MixerSpec::SparseAttention {
                kv_heads,
                head_dim,
                rope_dim,
                indexer,
                ..
            },
            MixerWeights::SparseAttention(qsa_w),
        ) = (&off.layer_spec.mixer, &off.layer.mixer)
        {
            let kv_layer = &mtp_pool.layer;
            let block_table = Some(mtp_pool.slot_block_table(slot));
            let kv_mode = match kv_layer.kv_precision {
                KvPrecision::Bf16 => 0u32,
                KvPrecision::Fp8 => 1u32,
                KvPrecision::Nvfp4 => 2u32,
            };
            let k_scale_ptr = kv_layer.k_scales.as_ref().map(Region::device_ptr);
            let v_scale_ptr = kv_layer.v_scales.as_ref().map(Region::device_ptr);
            // SAFETY: `mtp_pool.layer` and scratch projections are sized for `count` tokens.
            unsafe {
                self.linear.forward(
                    &self.stream,
                    &qsa_w.k_proj,
                    self.scratch.x_norm.device_ptr(),
                    self.scratch.k.device_ptr(),
                    count,
                )?;
                self.linear.forward(
                    &self.stream,
                    &qsa_w.v_proj,
                    self.scratch.x_norm.device_ptr(),
                    self.scratch.v.device_ptr(),
                    count,
                )?;
                self.ops.head_rmsnorm_rope(
                    &self.stream,
                    HeadNormRopeArgs {
                        x: self.scratch.k.device_ptr(),
                        weight: qsa_w.k_norm,
                        pos_ptr: None,
                        tokens: c_u32,
                        start_pos: mtp_start_pos as u32,
                        heads: *kv_heads,
                        head_dim: *head_dim,
                        rope_dim: *rope_dim,
                        eps: self.config.rms_norm_eps,
                        rope_theta: self.config.rope_theta as f32,
                    },
                )?;
                self.linear.forward(
                    &self.stream,
                    &qsa_w.index_k_proj,
                    self.scratch.x_norm.device_ptr(),
                    self.scratch.idx_k.device_ptr(),
                    count,
                )?;
                if kv_mode == 0 {
                    self.ops.kv_cache_append(
                        &self.stream,
                        KvAppendArgs {
                            k_in: self.scratch.k.device_ptr(),
                            v_in: self.scratch.v.device_ptr(),
                            idx_k_in: self.scratch.idx_k.device_ptr(),
                            k_cache: kv_layer.k_cache.device_ptr(),
                            v_cache: kv_layer.v_cache.device_ptr(),
                            idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                            cold_k_cache: None,
                            cold_v_cache: None,
                            hot_vram_tokens: u32::MAX,
                            pos_ptr: None,
                            block_table,
                            tokens: c_u32,
                            start_pos: mtp_start_pos as u32,
                            kv_dim: *kv_heads * *head_dim,
                            idx_dim: indexer.head_dim,
                        },
                    )?;
                } else {
                    self.ops.kv_cache_append_quant(
                        &self.stream,
                        KvAppendQuantArgs {
                            k_in: self.scratch.k.device_ptr(),
                            v_in: self.scratch.v.device_ptr(),
                            idx_k_in: self.scratch.idx_k.device_ptr(),
                            k_cache: kv_layer.k_cache.device_ptr(),
                            v_cache: kv_layer.v_cache.device_ptr(),
                            k_scales: k_scale_ptr.expect("quantized KV scales"),
                            v_scales: v_scale_ptr.expect("quantized KV scales"),
                            idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                            cold_k_cache: None,
                            cold_v_cache: None,
                            cold_k_scales: None,
                            cold_v_scales: None,
                            hot_vram_tokens: u32::MAX,
                            pos_ptr: None,
                            block_table,
                            tokens: c_u32,
                            start_pos: mtp_start_pos as u32,
                            kv_heads: *kv_heads,
                            head_dim: *head_dim,
                            idx_dim: indexer.head_dim,
                            kv_mode,
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_layer_ops(
        &self,
        slot: usize,
        layer_idx: usize,
        t: usize,
        start_pos: usize,
        pos_ptr: Option<DevicePtr>,
        for_graph: bool,
        all_hot: bool,
        expert_cache: Option<&TieredExpertCache>,
        mut capture: Option<&mut Vec<CapturedTensor>>,
        moe_capture: Option<MoeCaptureCallback<'_>>,
    ) -> Result<()> {
        let t_u32 = t as u32;
        let h = self.config.hidden_size;
        let b = self.config.hyper_branches;

        if let Some(LayerPleWeights::Official {
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            conv_kernel,
            dilation,
        }) = &self.weights.layers[layer_idx].ple
        {
            let tail = self.slots[slot]
                .ple_conv_tail
                .as_ref()
                .expect("PLE conv tail allocated when PLE enabled");
            run_official_ple_single(
                &self.ops,
                &self.linear,
                &self.stream,
                tail,
                key_proj,
                value_proj,
                *norm_key,
                *norm_query,
                *norm_conv,
                *conv_w,
                *conv_kernel,
                *dilation,
                &self.scratch,
                &self.config,
                t,
            )?;
        }

        run_hyperconn_in(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].mixer_hc,
            &self.scratch,
            &self.config,
            t,
        )?;
        self.capture_dflash(layer_idx, t)?;

        match (
            &self.config.layers[layer_idx].mixer,
            &self.weights.layers[layer_idx].mixer,
        ) {
            (
                MixerSpec::GatedDeltaNet {
                    qk_heads,
                    v_heads,
                    head_dim,
                    conv_kernel,
                    sigmoid_gate,
                },
                MixerWeights::GatedDeltaNet(w),
            ) => {
                let rec = self.slots[slot].layers[layer_idx]
                    .as_ref()
                    .expect("GDN layer always has recurrent state");
                run_gdn_mixer(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    w,
                    &rec.conv_tail,
                    &rec.rec_state,
                    &self.scratch,
                    t,
                    *qk_heads,
                    *v_heads,
                    *head_dim,
                    *conv_kernel,
                    self.config.rms_norm_eps,
                    *sigmoid_gate,
                )?;
            }
            (
                MixerSpec::SparseAttention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    rope_dim,
                    indexer,
                },
                MixerWeights::SparseAttention(w),
            ) => {
                let kv_layer = self.kv_pool.layer(layer_idx);
                let block_table = Some(self.slots[slot].kv_block_table.device_ptr());
                let qsa_idx_tail = self.slots[slot].qsa_idx_tails[layer_idx]
                    .as_ref()
                    .map(Region::device_ptr);
                run_qsa_mixer(
                    &self.ops,
                    &self.linear,
                    &self.stream,
                    w,
                    kv_layer,
                    block_table,
                    qsa_idx_tail,
                    None,
                    &self.scratch,
                    t,
                    start_pos as u32,
                    pos_ptr,
                    for_graph,
                    all_hot,
                    *q_heads,
                    *kv_heads,
                    *head_dim,
                    *rope_dim,
                    indexer,
                    self.config.rms_norm_eps,
                    self.config.rope_theta as f32,
                )?;
            }
            _ => unreachable!("mixer weights always match layer spec"),
        }

        if let Some(LayerPleWeights::LegacyProj(ple_proj)) = &self.weights.layers[layer_idx].ple {
            // SAFETY: `ple_gathered` is ready (waited on `ple_ready` prior to this layer).
            unsafe {
                self.linear.forward(
                    &self.stream,
                    ple_proj,
                    self.scratch.ple_gathered.device_ptr(),
                    self.scratch.ple_delta.device_ptr(),
                    t,
                )?;
                self.ops.add_inplace(
                    &self.stream,
                    self.scratch.mixer_out.device_ptr(),
                    self.scratch.ple_delta.device_ptr(),
                    (t * h as usize) as u32,
                )?;
            }
        }

        if let Some(sink) = capture.as_deref_mut() {
            capture_bf16(
                &self.stream,
                &self.scratch.mixer_out,
                &format!("layers.{layer_idx}.mixer_out"),
                &[t as u64, u64::from(h)],
                sink,
            )?;
        }

        let ffn_normed = run_hyperconn_out_and_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].mixer_hc,
            self.scratch.mixer_out.device_ptr(),
            Some(&self.weights.layers[layer_idx].ffn_hc),
            &self.scratch,
            &self.config,
            t,
        )?;

        if ffn_normed {
            run_hyperconn_in_from_normed(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.layers[layer_idx].ffn_hc,
                &self.scratch,
                &self.config,
                t,
            )?;
        } else {
            run_hyperconn_in(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.layers[layer_idx].ffn_hc,
                &self.scratch,
                &self.config,
                t,
            )?;
        }

        let FfnSpec::Moe {
            routed_experts,
            active_experts,
            expert_intermediate,
            shared_intermediate,
        } = self.config.layers[layer_idx].ffn;
        run_moe_ffn(
            &self.ops,
            &self.linear,
            &self.stream,
            layer_idx,
            &self.weights.layers[layer_idx].moe,
            expert_cache,
            &self.scratch,
            t,
            h,
            routed_experts,
            active_experts,
            expert_intermediate,
            shared_intermediate,
            false,
            self.routing_policy,
        )?;
        if let Some(sink) = moe_capture {
            let mut x_raw = vec![0u8; t * h as usize * 2];
            let mut ids_raw = vec![0u8; t * active_experts as usize * 4];
            let mut w_raw = vec![0u8; t * active_experts as usize * 4];
            self.scratch
                .x_norm
                .read_to_host_on_stream(&mut x_raw, &self.stream)?;
            self.scratch
                .topk_ids
                .read_to_host_on_stream(&mut ids_raw, &self.stream)?;
            self.scratch
                .topk_weights
                .read_to_host_on_stream(&mut w_raw, &self.stream)?;
            sink(layer_idx, &x_raw, &ids_raw, &w_raw)?;
        }

        run_hyperconn_out(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.layers[layer_idx].ffn_hc,
            self.scratch.ffn_out.device_ptr(),
            &self.scratch,
            &self.config,
            t,
        )?;

        if let Some(sink) = capture {
            // SAFETY: `residual_stream` and `x_mixed` are sized for `t <= scratch.max_tokens`.
            unsafe {
                self.ops.branch_mean(
                    &self.stream,
                    self.scratch.residual_stream.device_ptr(),
                    self.scratch.x_mixed.device_ptr(),
                    t_u32,
                    b,
                    h,
                )?;
            }
            capture_bf16(
                &self.stream,
                &self.scratch.x_mixed,
                &format!("layers.{layer_idx}.output"),
                &[t as u64, u64::from(h)],
                sink,
            )?;
        }
        Ok(())
    }

    fn enqueue_ple_prefetch_slot(
        &mut self,
        slot: usize,
        t: usize,
        start_pos: usize,
        on_main_stream: bool,
    ) -> Result<()> {
        if let Some(uple) = &self.weights.unified_ple {
            let history = &self.slots[slot].token_history;
            let mut triples = Vec::with_capacity(t * 12);
            for step in 0..t {
                let pos = start_pos + step;
                let t0 = if pos >= 2 { history[pos - 2] } else { 0 };
                let t1 = if pos >= 1 { history[pos - 1] } else { 0 };
                let t2 = history[pos];
                triples.extend_from_slice(&t0.to_le_bytes());
                triples.extend_from_slice(&t1.to_le_bytes());
                triples.extend_from_slice(&t2.to_le_bytes());
            }
            self.scratch
                .ple_triples
                .write_from_host_on_stream(&triples, &self.stream)?;
            // SAFETY: `unified_ple` lives in `UnifiedCoherentArena` and `ple_gathered` holds `t * row_dim`.
            unsafe {
                self.ops.ple_gather_gpu(
                    &self.stream,
                    PleGatherGpuArgs {
                        table: uple.table,
                        scale_inv: uple.scale_inv,
                        triples: self.scratch.ple_triples.device_ptr(),
                        out: self.scratch.ple_gathered.device_ptr(),
                        tokens: t as u32,
                        row_dim: uple.row_dim,
                        num_entries: uple.num_entries,
                        rows_per_token: uple.rows_per_token,
                        is_fp8: uple.is_fp8,
                    },
                )?;
            }
            return Ok(());
        }
        let (Some(ple), Some(ring)) = (&self.config.ple, &mut self.ple_ring) else {
            return Ok(());
        };
        match &ring.source {
            PleSource::Official(official) => {
                self.scratch.host_ple_bf16.clear();
                let history = &self.slots[slot].token_history;
                official.append_prefill_rows(
                    &self.model,
                    history,
                    start_pos,
                    t,
                    &mut self.scratch.host_ple_bf16,
                );
            }
            PleSource::Legacy {
                table_name,
                scale_name,
                is_fp8,
            } => {
                let (_, table_bytes) = self
                    .model
                    .weights
                    .tensor(table_name)
                    .ok_or_else(|| EngineError::MissingWeight(table_name.clone()))?;
                if *is_fp8 {
                    let scale_bytes = self
                        .model
                        .weights
                        .tensor(scale_name)
                        .map(|(_, bytes)| bytes);
                    gather_ple_rows_fp8(
                        table_bytes,
                        scale_bytes,
                        ple.row_dim as usize,
                        ple.rows,
                        ple.rows_per_token,
                        &self.slots[slot].token_history,
                        start_pos,
                        t,
                        &mut self.scratch.host_ple_bf16,
                    );
                } else {
                    gather_ple_rows(
                        table_bytes,
                        ple.row_dim as usize,
                        ple.rows,
                        ple.rows_per_token,
                        &self.slots[slot].token_history,
                        start_pos,
                        t,
                        &mut self.scratch.host_ple_bf16,
                    );
                }
            }
        }
        self.submit_ple_staging_copy(on_main_stream)
    }

    fn enqueue_ple_prefetch_batch(
        &mut self,
        slot_indices: &[usize],
        start_positions: &[usize],
    ) -> Result<()> {
        if let Some(uple) = &self.weights.unified_ple {
            let t = slot_indices.len();
            let mut triples = Vec::with_capacity(t * 12);
            for (&slot, &pos) in slot_indices.iter().zip(start_positions.iter()) {
                let history = &self.slots[slot].token_history;
                let t0 = if pos >= 2 { history[pos - 2] } else { 0 };
                let t1 = if pos >= 1 { history[pos - 1] } else { 0 };
                let t2 = history[pos];
                triples.extend_from_slice(&t0.to_le_bytes());
                triples.extend_from_slice(&t1.to_le_bytes());
                triples.extend_from_slice(&t2.to_le_bytes());
            }
            self.scratch
                .ple_triples
                .write_from_host_on_stream(&triples, &self.stream)?;
            // SAFETY: `unified_ple` lives in `UnifiedCoherentArena` and `ple_gathered` holds `t * row_dim`.
            unsafe {
                self.ops.ple_gather_gpu(
                    &self.stream,
                    PleGatherGpuArgs {
                        table: uple.table,
                        scale_inv: uple.scale_inv,
                        triples: self.scratch.ple_triples.device_ptr(),
                        out: self.scratch.ple_gathered.device_ptr(),
                        tokens: t as u32,
                        row_dim: uple.row_dim,
                        num_entries: uple.num_entries,
                        rows_per_token: uple.rows_per_token,
                        is_fp8: uple.is_fp8,
                    },
                )?;
            }
            return Ok(());
        }
        let (Some(ple), Some(ring)) = (&self.config.ple, &mut self.ple_ring) else {
            return Ok(());
        };
        self.scratch.host_ple_bf16.clear();
        match &ring.source {
            PleSource::Official(official) => {
                for (&slot, &pos) in slot_indices.iter().zip(start_positions.iter()) {
                    official.append_row_for_token(
                        &self.model,
                        &self.slots[slot].token_history,
                        pos,
                        &mut self.scratch.host_ple_bf16,
                    );
                }
            }
            PleSource::Legacy {
                table_name,
                scale_name,
                is_fp8,
            } => {
                let (_, table_bytes) = self
                    .model
                    .weights
                    .tensor(table_name)
                    .ok_or_else(|| EngineError::MissingWeight(table_name.clone()))?;
                let scale_bytes = if *is_fp8 {
                    self.model
                        .weights
                        .tensor(scale_name)
                        .map(|(_, bytes)| bytes)
                } else {
                    None
                };
                for (&slot, &pos) in slot_indices.iter().zip(start_positions.iter()) {
                    append_ple_row_for_token(
                        table_bytes,
                        scale_bytes,
                        *is_fp8,
                        ple.row_dim as usize,
                        ple.rows,
                        ple.rows_per_token,
                        &self.slots[slot].token_history,
                        pos,
                        &mut self.scratch.host_ple_bf16,
                    );
                }
            }
        }
        self.submit_ple_staging_copy(false)
    }

    fn submit_ple_staging_copy(&mut self, on_main_stream: bool) -> Result<()> {
        let Some(ring) = &mut self.ple_ring else {
            return Ok(());
        };
        let slot = ring.next_slot;
        ring.next_slot ^= 1;
        if ring.slot_in_flight[slot] {
            ring.slot_copy_done[slot].synchronize()?;
            ring.slot_in_flight[slot] = false;
        }
        let copy_bytes = self.scratch.host_ple_bf16.len();
        // SAFETY: `slot_copy_done[slot]` has completed so no DMA reads `ring.slots[slot]`.
        unsafe {
            ring.slots[slot].write_host_mapped(&self.scratch.host_ple_bf16)?;
        }
        if on_main_stream {
            // Same-stream H2D avoids the ~250 us Windows WDDM cross-stream event barrier
            // for small decode/tree PLE batches (<= 64 KiB takes ~1.3 us on PCIe 5.0).
            unsafe {
                self.scratch.ple_gathered.copy_from_region_async(
                    &ring.slots[slot],
                    copy_bytes,
                    &self.stream,
                )?;
            }
            ring.slot_copy_done[slot].record(&self.stream)?;
            ring.slot_in_flight[slot] = true;
            return Ok(());
        }
        if ring.has_consumed {
            ring.copy_stream.wait_event(&ring.ple_consumed)?;
        }
        // SAFETY: `ple_consumed` protects `scratch.ple_gathered` and `slot_copy_done[slot]`
        // protects `ring.slots[slot]` until `copy_stream` finishes this transfer.
        unsafe {
            self.scratch.ple_gathered.copy_from_region_async(
                &ring.slots[slot],
                copy_bytes,
                &ring.copy_stream,
            )?;
        }
        ring.ple_ready.record(&ring.copy_stream)?;
        ring.slot_copy_done[slot].record(&ring.copy_stream)?;
        ring.slot_in_flight[slot] = true;
        Ok(())
    }
}

fn validate_ple_table(
    model: &Model,
    config: &ModelConfig,
    prefix: &str,
) -> Result<Option<(PleSource, usize)>> {
    let Some(ple) = &config.ple else {
        return Ok(None);
    };
    let eos_id = config.eos_token_ids.first().copied().unwrap_or(0);
    if let Some(official) = OfficialPleLookup::discover(model, prefix, ple.layer, eos_id)? {
        let dim = official.embed_dim();
        return Ok(Some((PleSource::Official(official), dim)));
    }
    let table_name = resolve_ple_table_name(model, prefix);
    let (info, bytes) = model
        .weights
        .tensor(&table_name)
        .ok_or_else(|| EngineError::MissingWeight(table_name.clone()))?;
    let expected = [ple.rows, u64::from(ple.row_dim)];
    if info.shape.as_slice() != expected {
        return Err(EngineError::InvalidWeight {
            name: table_name,
            detail: format!("expected shape {expected:?}, got {:?}", info.shape),
        });
    }
    let (is_fp8, elem_bytes) = match info.dtype {
        Dtype::Bf16 => (false, 2usize),
        Dtype::F8E4M3 => (true, 1usize),
        ref other => {
            return Err(EngineError::InvalidWeight {
                name: table_name,
                detail: format!("expected BF16 or F8E4M3, got {other:?}"),
            });
        }
    };
    let expected_bytes = usize::try_from(ple.rows)
        .ok()
        .and_then(|r| r.checked_mul(ple.row_dim as usize))
        .and_then(|elems| elems.checked_mul(elem_bytes))
        .ok_or_else(|| EngineError::InvalidWeight {
            name: table_name.clone(),
            detail: "PLE table byte size overflow".to_owned(),
        })?;
    if bytes.len() != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: table_name,
            detail: format!("expected {expected_bytes} bytes, got {}", bytes.len()),
        });
    }
    let scale_name = format!("{table_name}_scale_inv");
    if is_fp8 {
        if let Some((scale_info, scale_bytes)) = model.weights.tensor(&scale_name) {
            let sr = (ple.rows as usize).div_ceil(128);
            let sc = (ple.row_dim as usize).div_ceil(128);
            if scale_info.dtype != Dtype::F32 || scale_bytes.len() != sr * sc * 4 {
                return Err(EngineError::InvalidWeight {
                    name: scale_name,
                    detail: format!("expected {sr}x{sc} F32 scale_inv"),
                });
            }
        }
    }
    Ok(Some((
        PleSource::Legacy {
            table_name,
            scale_name,
            is_fp8,
        },
        ple.row_dim as usize,
    )))
}

#[allow(clippy::too_many_arguments)]
fn run_gated_up_mix(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    up: &LinearWeights,
    scratch: &ForwardScratch,
    output: DevicePtr,
    config: &ModelConfig,
    rows: usize,
) -> Result<()> {
    let normalized = scratch.hc_normed.device_ptr();
    let input = scratch.hc_hid.device_ptr();
    // SAFETY: official HC tensors are validated at load and each scratch region holds rows.
    unsafe {
        if (rows == 8 || rows == 16)
            && config.hyper_branches == 4
            && config.hidden_size == 2048
            && up.in_features == 256
            && up.out_features == 8192
        {
            if up.format == WeightFormat::Fp8Block128
                && let Some(scales) = up.scales
            {
                return Ok(ops.hc_upmix_fp8_rows(
                    stream,
                    up.data,
                    scales,
                    input,
                    normalized,
                    output,
                    rows as u32,
                )?);
            }
            if up.format == WeightFormat::Bf16 {
                return Ok(ops.hc_upmix8_rows(
                    stream,
                    up.data,
                    input,
                    normalized,
                    output,
                    rows as u32,
                )?);
            }
        }
        let projected = scratch.hc_mix_up.device_ptr();
        linear.forward(stream, up, input, projected, rows)?;
        ops.gated_residual_mix(
            stream,
            GatedResidualMixArgs {
                h_norm: normalized,
                mix_up: projected,
                out: output,
                tokens: rows as u32,
                branches: config.hyper_branches,
                hidden: config.hidden_size,
            },
        )?;
    }
    Ok(())
}

fn run_final_norm(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    final_norm: &FinalNormWeights,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    run_final_norm_rows(ops, linear, stream, final_norm, scratch, config, 0..t)
}

fn run_final_norm_rows(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    final_norm: &FinalNormWeights,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let t = rows.len();
    let t_u32 = t as u32;
    let h = config.hidden_size;
    let b = config.hyper_branches;
    let residual = scratch
        .residual_stream
        .device_ptr()
        .offset(rows.start * b as usize * h as usize * 2);
    match final_norm {
        FinalNormWeights::Legacy(weight) => {
            // SAFETY: head scratch buffers hold `t <= scratch.max_tokens` rows.
            unsafe {
                ops.branch_mean(stream, residual, scratch.x_mixed.device_ptr(), t_u32, b, h)?;
                ops.rmsnorm(
                    stream,
                    RmsNormArgs {
                        x: scratch.x_mixed.device_ptr(),
                        weight: *weight,
                        out: scratch.final_norm.device_ptr(),
                        rows: t_u32,
                        dim: h,
                        eps: config.rms_norm_eps,
                    },
                )?;
            }
        }
        FinalNormWeights::GatedMixer {
            hc_norm,
            in_down,
            in_up,
        } => {
            // SAFETY: head scratch buffers hold `t <= scratch.max_tokens` rows.
            unsafe {
                ops.grouped_rmsnorm(
                    stream,
                    GroupedRmsNormArgs {
                        x: residual,
                        weight: *hc_norm,
                        out: scratch.hc_normed.device_ptr(),
                        tokens: t_u32,
                        groups: b,
                        group_dim: h,
                        eps: config.rms_norm_eps,
                    },
                )?;
                linear.forward(
                    stream,
                    in_down,
                    scratch.hc_normed.device_ptr(),
                    scratch.hc_hid.device_ptr(),
                    t,
                )?;
                ops.silu_scale_inplace(
                    stream,
                    scratch.hc_hid.device_ptr(),
                    t_u32 * config.hyper_rank,
                    1.0 / b as f32,
                )?;
                run_gated_up_mix(
                    ops,
                    linear,
                    stream,
                    in_up,
                    scratch,
                    scratch.final_norm.device_ptr(),
                    config,
                    t,
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_official_ple_single(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    conv_tail: &Region,
    key_proj: &LinearWeights,
    value_proj: &LinearWeights,
    norm_key: DevicePtr,
    norm_query: DevicePtr,
    norm_conv: DevicePtr,
    conv_w: DevicePtr,
    conv_kernel: u32,
    dilation: u32,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    let t_u32 = t as u32;
    let h = config.hidden_size;
    let b = config.hyper_branches;
    let bh = b * h;
    // SAFETY: PLE scratch buffers and `conv_tail` stay live on `stream`.
    unsafe {
        linear.forward(
            stream,
            key_proj,
            scratch.ple_gathered.device_ptr(),
            scratch.hc_mix_up.device_ptr(),
            t,
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.hc_mix_up.device_ptr(),
                weight: norm_key,
                out: scratch.hc_mix_up.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        linear.forward(
            stream,
            value_proj,
            scratch.ple_gathered.device_ptr(),
            scratch.ple_val.device_ptr(),
            t,
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.residual_stream.device_ptr(),
                weight: norm_query,
                out: scratch.hc_normed.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        ops.ple_gated_value(
            stream,
            PleGatedValueArgs {
                key_normed: scratch.hc_mix_up.device_ptr(),
                query_normed: scratch.hc_normed.device_ptr(),
                value: scratch.ple_val.device_ptr(),
                out: scratch.ple_conv_in.device_ptr(),
                tokens: t_u32,
                branches: b,
                hidden: h,
            },
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.ple_conv_in.device_ptr(),
                weight: norm_conv,
                out: scratch.hc_mix_up.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        ops.dilated_conv1d_silu(
            stream,
            DilatedConvArgs {
                x_in: scratch.hc_mix_up.device_ptr(),
                conv_w,
                conv_tail: conv_tail.device_ptr(),
                x_out: scratch.ple_conv_out.device_ptr(),
                tokens: t_u32,
                channels: bh,
                conv_k: conv_kernel,
                dilation,
            },
        )?;
        ops.add_inplace(
            stream,
            scratch.residual_stream.device_ptr(),
            scratch.ple_conv_in.device_ptr(),
            t_u32 * bh,
        )?;
        ops.add_inplace(
            stream,
            scratch.residual_stream.device_ptr(),
            scratch.ple_conv_out.device_ptr(),
            t_u32 * bh,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_official_ple_batch(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    slots: &[SequenceState],
    slot_indices: &[usize],
    spec_ring: Option<&SpeculativeRollbackRing>,
    key_proj: &LinearWeights,
    value_proj: &LinearWeights,
    norm_key: DevicePtr,
    norm_query: DevicePtr,
    norm_conv: DevicePtr,
    conv_w: DevicePtr,
    conv_kernel: u32,
    dilation: u32,
    scratch: &ForwardScratch,
    config: &ModelConfig,
) -> Result<()> {
    let batch = slot_indices.len();
    let t_u32 = batch as u32;
    let h = config.hidden_size;
    let b = config.hyper_branches;
    let bh = b * h;
    // SAFETY: batched PLE scratch buffers and per-slot `ple_conv_tail` stay live on `stream`.
    unsafe {
        linear.forward(
            stream,
            key_proj,
            scratch.ple_gathered.device_ptr(),
            scratch.hc_mix_up.device_ptr(),
            batch,
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.hc_mix_up.device_ptr(),
                weight: norm_key,
                out: scratch.hc_mix_up.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        linear.forward(
            stream,
            value_proj,
            scratch.ple_gathered.device_ptr(),
            scratch.ple_val.device_ptr(),
            batch,
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.residual_stream.device_ptr(),
                weight: norm_query,
                out: scratch.hc_normed.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        ops.ple_gated_value(
            stream,
            PleGatedValueArgs {
                key_normed: scratch.hc_mix_up.device_ptr(),
                query_normed: scratch.hc_normed.device_ptr(),
                value: scratch.ple_val.device_ptr(),
                out: scratch.ple_conv_in.device_ptr(),
                tokens: t_u32,
                branches: b,
                hidden: h,
            },
        )?;
        ops.grouped_rmsnorm(
            stream,
            GroupedRmsNormArgs {
                x: scratch.ple_conv_in.device_ptr(),
                weight: norm_conv,
                out: scratch.hc_mix_up.device_ptr(),
                tokens: t_u32,
                groups: b,
                group_dim: h,
                eps: config.rms_norm_eps,
            },
        )?;
        let row_bytes = bh as usize * 2;
        for (row_idx, &slot) in slot_indices.iter().enumerate() {
            let tail = slots[slot]
                .ple_conv_tail
                .as_ref()
                .expect("PLE conv tail allocated when PLE enabled");
            ops.dilated_conv1d_silu(
                stream,
                DilatedConvArgs {
                    x_in: scratch.hc_mix_up.device_ptr().offset(row_idx * row_bytes),
                    conv_w,
                    conv_tail: tail.device_ptr(),
                    x_out: scratch
                        .ple_conv_out
                        .device_ptr()
                        .offset(row_idx * row_bytes),
                    tokens: 1,
                    channels: bh,
                    conv_k: conv_kernel,
                    dilation,
                },
            )?;
            if let Some(ring) = spec_ring
                && let Some(Some(backup)) = ring.ple_conv_tails.get(row_idx)
            {
                backup.device_ptr().copy_from_device_async(
                    tail.device_ptr(),
                    tail.bytes(),
                    stream,
                )?;
            }
        }
        ops.add_inplace(
            stream,
            scratch.residual_stream.device_ptr(),
            scratch.ple_conv_in.device_ptr(),
            t_u32 * bh,
        )?;
        ops.add_inplace(
            stream,
            scratch.residual_stream.device_ptr(),
            scratch.ple_conv_out.device_ptr(),
            t_u32 * bh,
        )?;
    }
    Ok(())
}

fn run_hyperconn_in(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    hc: &HyperConnWeights,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    let t_u32 = t as u32;
    let b = config.hyper_branches;
    let h = config.hidden_size;
    match hc {
        HyperConnWeights::Legacy {
            norm,
            in_down,
            in_up,
            ..
        } => {
            // SAFETY: scratch buffers and `hc` weights are sized for `t <= scratch.max_tokens`.
            unsafe {
                linear.forward(
                    stream,
                    in_down,
                    scratch.residual_stream.device_ptr(),
                    scratch.hc_hid.device_ptr(),
                    t,
                )?;
                ops.silu_inplace(
                    stream,
                    scratch.hc_hid.device_ptr(),
                    t_u32 * config.hyper_rank,
                )?;
                linear.forward(
                    stream,
                    in_up,
                    scratch.hc_hid.device_ptr(),
                    scratch.hc_logits.device_ptr(),
                    t,
                )?;
                ops.rmsnorm_hyperconn_in(
                    stream,
                    RmsNormHyperConnInArgs {
                        residual_stream: scratch.residual_stream.device_ptr(),
                        logits: scratch.hc_logits.device_ptr(),
                        weight: *norm,
                        out: scratch.x_norm.device_ptr(),
                        tokens: t_u32,
                        branches: b,
                        hidden: h,
                        eps: config.rms_norm_eps,
                    },
                )?;
            }
        }
        HyperConnWeights::GatedResidual {
            hc_norm,
            in_down,
            in_up,
            block_inject,
        } => {
            // SAFETY: scratch buffers and official `Qwen4MoeTextGatedResidual` weights stay live on `stream`.
            unsafe {
                ops.grouped_rmsnorm(
                    stream,
                    GroupedRmsNormArgs {
                        x: scratch.residual_stream.device_ptr(),
                        weight: *hc_norm,
                        out: scratch.hc_normed.device_ptr(),
                        tokens: t_u32,
                        groups: b,
                        group_dim: h,
                        eps: config.rms_norm_eps,
                    },
                )?;
                let fused_silu = linear.forward_pair_with_silu(
                    stream,
                    in_down,
                    scratch.hc_hid.device_ptr(),
                    block_inject,
                    scratch.hc_logits.device_ptr(),
                    scratch.hc_normed.device_ptr(),
                    t,
                    1.0 / b as f32,
                )?;
                if !fused_silu {
                    ops.silu_scale_inplace(
                        stream,
                        scratch.hc_hid.device_ptr(),
                        t_u32 * config.hyper_rank,
                        1.0 / b as f32,
                    )?;
                }
                run_gated_up_mix(
                    ops,
                    linear,
                    stream,
                    in_up,
                    scratch,
                    scratch.x_norm.device_ptr(),
                    config,
                    t,
                )?;
            }
        }
    }
    Ok(())
}

/// Runs `GatedResidual` hyper-connection input when `scratch.hc_normed` was already computed
/// by a fused `ion_hc_inject_norm2048` on the preceding residual write-back.
fn run_hyperconn_in_from_normed(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    hc: &HyperConnWeights,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    let t_u32 = t as u32;
    let b = config.hyper_branches;
    match hc {
        HyperConnWeights::GatedResidual {
            in_down,
            in_up,
            block_inject,
            ..
        } => {
            // SAFETY: `scratch.hc_normed` was produced by `hc_inject_norm2048` on `stream`.
            unsafe {
                let fused_silu = linear.forward_pair_with_silu(
                    stream,
                    in_down,
                    scratch.hc_hid.device_ptr(),
                    block_inject,
                    scratch.hc_logits.device_ptr(),
                    scratch.hc_normed.device_ptr(),
                    t,
                    1.0 / b as f32,
                )?;
                if !fused_silu {
                    ops.silu_scale_inplace(
                        stream,
                        scratch.hc_hid.device_ptr(),
                        t_u32 * config.hyper_rank,
                        1.0 / b as f32,
                    )?;
                }
                run_gated_up_mix(
                    ops,
                    linear,
                    stream,
                    in_up,
                    scratch,
                    scratch.x_norm.device_ptr(),
                    config,
                    t,
                )?;
            }
            Ok(())
        }
        HyperConnWeights::Legacy { .. } => {
            run_hyperconn_in(ops, linear, stream, hc, scratch, config, t)
        }
    }
}

/// Runs residual write-back and, when `hc` and `next_hc` are both `GatedResidual` on the
/// `4 x 2048` Qwen4 shape, fuses the inject and next grouped RMSNorm into one kernel
/// (returning `true` when `scratch.hc_normed` is already populated for `next_hc`).
#[allow(clippy::too_many_arguments)]
fn run_hyperconn_out_and_norm(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    hc: &HyperConnWeights,
    y: DevicePtr,
    next_hc: Option<&HyperConnWeights>,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<bool> {
    if config.hyper_branches == 4
        && config.hidden_size == 2048
        && matches!(hc, HyperConnWeights::GatedResidual { .. })
        && let Some(HyperConnWeights::GatedResidual {
            hc_norm: next_norm, ..
        }) = next_hc
    {
        // SAFETY: `residual_stream`, `y`, `hc_logits`, `next_norm`, and `hc_normed` stay live on `stream`.
        unsafe {
            ops.hc_inject_norm2048(
                stream,
                scratch.residual_stream.device_ptr(),
                y,
                scratch.hc_logits.device_ptr(),
                *next_norm,
                scratch.hc_normed.device_ptr(),
                t as u32,
                config.rms_norm_eps,
            )?;
        }
        return Ok(true);
    }
    run_hyperconn_out(ops, linear, stream, hc, y, scratch, config, t)?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn run_hyperconn_out(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    hc: &HyperConnWeights,
    y: DevicePtr,
    scratch: &ForwardScratch,
    config: &ModelConfig,
    t: usize,
) -> Result<()> {
    let t_u32 = t as u32;
    match hc {
        HyperConnWeights::Legacy {
            out_down, out_up, ..
        } => {
            // SAFETY: scratch buffers, `y`, and `hc` weights are sized for `t <= scratch.max_tokens`.
            unsafe {
                linear.forward(stream, out_down, y, scratch.hc_hid.device_ptr(), t)?;
                ops.silu_inplace(
                    stream,
                    scratch.hc_hid.device_ptr(),
                    t_u32 * config.hyper_rank,
                )?;
                linear.forward(
                    stream,
                    out_up,
                    scratch.hc_hid.device_ptr(),
                    scratch.hc_logits.device_ptr(),
                    t,
                )?;
                ops.hyperconn_add(
                    stream,
                    HyperConnAddArgs {
                        residual_stream: scratch.residual_stream.device_ptr(),
                        y,
                        logits: scratch.hc_logits.device_ptr(),
                        tokens: t_u32,
                        branches: config.hyper_branches,
                        hidden: config.hidden_size,
                    },
                )?;
            }
        }
        HyperConnWeights::GatedResidual { .. } => {
            // `scratch.hc_logits` holds `block_inject(hc_normed)` computed in `run_hyperconn_in`.
            // SAFETY: scratch buffers and `y` remain live on `stream`.
            unsafe {
                ops.gated_residual_inject(
                    stream,
                    HyperConnAddArgs {
                        residual_stream: scratch.residual_stream.device_ptr(),
                        y,
                        logits: scratch.hc_logits.device_ptr(),
                        tokens: t_u32,
                        branches: config.hyper_branches,
                        hidden: config.hidden_size,
                    },
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_mixer(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    w: &super::weights::GdnWeights,
    conv_tail: &Region,
    rec_state: &Region,
    scratch: &ForwardScratch,
    t: usize,
    qk_heads: u32,
    v_heads: u32,
    head_dim: u32,
    conv_kernel: u32,
    eps: f32,
    use_sigmoid_gate: bool,
) -> Result<()> {
    let t_u32 = t as u32;
    let qkv_dim = (2 * qk_heads + v_heads) * head_dim;
    // SAFETY: GDN weights, recurrent state regions, and scratch buffers match layer dimensions.
    unsafe {
        linear.forward(
            stream,
            &w.in_proj_qkv,
            scratch.x_norm.device_ptr(),
            scratch.qkv.device_ptr(),
            t,
        )?;
        linear.forward(
            stream,
            &w.in_proj_z,
            scratch.x_norm.device_ptr(),
            scratch.z_raw.device_ptr(),
            t,
        )?;
        linear.forward(
            stream,
            &w.in_proj_ab,
            scratch.x_norm.device_ptr(),
            scratch.ab_raw.device_ptr(),
            t,
        )?;
        ops.gdn_conv1d_silu(
            stream,
            GdnConvArgs {
                qkv_in: scratch.qkv.device_ptr(),
                conv_w: w.conv_w,
                conv_tail: conv_tail.device_ptr(),
                qkv_out: scratch.qkv_conv.device_ptr(),
                tokens: t_u32,
                qkv_dim,
                conv_k: conv_kernel,
            },
        )?;
        if t == 1 {
            ops.gdn_decode_step(
                stream,
                GdnDecodeArgs {
                    qkv_conv: scratch.qkv_conv.device_ptr(),
                    z_raw: scratch.z_raw.device_ptr(),
                    ab_raw: scratch.ab_raw.device_ptr(),
                    a_log: w.a_log,
                    dt_bias: w.dt_bias,
                    norm_w: w.norm,
                    rec_state: rec_state.device_ptr(),
                    out: scratch.gdn_out.device_ptr(),
                    qk_heads,
                    v_heads,
                    head_dim,
                    eps,
                    use_sigmoid_gate,
                },
            )?;
        } else {
            ops.gdn_recurrence(
                stream,
                GdnRecurrenceArgs {
                    qkv_conv: scratch.qkv_conv.device_ptr(),
                    z_raw: scratch.z_raw.device_ptr(),
                    ab_raw: scratch.ab_raw.device_ptr(),
                    a_log: w.a_log,
                    dt_bias: w.dt_bias,
                    norm_w: w.norm,
                    rec_state: rec_state.device_ptr(),
                    out: scratch.gdn_out.device_ptr(),
                    tokens: t_u32,
                    qk_heads,
                    v_heads,
                    head_dim,
                    eps,
                    use_sigmoid_gate,
                },
            )?;
        }
        linear.forward(
            stream,
            &w.out_proj,
            scratch.gdn_out.device_ptr(),
            scratch.mixer_out.device_ptr(),
            t,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_qsa_mixer(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    w: &super::weights::QsaWeights,
    kv_layer: &PagedKvLayer,
    block_table: Option<DevicePtr>,
    qsa_idx_tail: Option<DevicePtr>,
    spec_idx_tail_backups: Option<(&SpeculativeRollbackRing, usize)>,
    scratch: &ForwardScratch,
    t: usize,
    start_pos: u32,
    pos_ptr: Option<DevicePtr>,
    for_graph: bool,
    all_hot: bool,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    indexer: &ion_model::arch::SparseIndexerSpec,
    eps: f32,
    rope_theta: f32,
) -> Result<()> {
    let t_u32 = t as u32;
    let scores_stride = scratch.max_num_blocks as u32;
    let grid_blocks = if for_graph {
        scores_stride.div_ceil(128).clamp(1, 256)
    } else {
        let max_seq_len = start_pos + t_u32;
        max_seq_len
            .div_ceil(indexer.block_tokens)
            .min(scores_stride)
            .div_ceil(128)
            .clamp(1, 256)
    };
    let kv_mode = match kv_layer.kv_precision {
        KvPrecision::Bf16 => 0u32,
        KvPrecision::Fp8 => 1u32,
        KvPrecision::Nvfp4 => 2u32,
    };
    let k_scale_ptr = kv_layer.k_scales.as_ref().map(Region::device_ptr);
    let v_scale_ptr = kv_layer.v_scales.as_ref().map(Region::device_ptr);
    let (cold_k, cold_v, cold_ks, cold_vs, hot_vram_tokens) = kv_layer.cold_ptrs();
    let qsa_kv_stage = scratch
        .qsa_kv_stage
        .as_ref()
        .filter(|_| kv_layer.needs_staging(all_hot));

    // SAFETY: QSA caches and scratch buffers are sized for `max_context` and `t <= scratch.max_tokens`.
    unsafe {
        let q_dst = if w.has_q_gate {
            scratch.q_gate_raw.device_ptr()
        } else {
            scratch.q.device_ptr()
        };
        linear.forward_triple(
            stream,
            &w.q_proj,
            q_dst,
            &w.k_proj,
            scratch.k.device_ptr(),
            &w.v_proj,
            scratch.v.device_ptr(),
            scratch.x_norm.device_ptr(),
            t,
        )?;
        if w.has_q_gate {
            ops.split_q_gate(
                stream,
                scratch.q_gate_raw.device_ptr(),
                scratch.q.device_ptr(),
                scratch.q_gate.device_ptr(),
                t_u32,
                q_heads,
                head_dim,
            )?;
        }
        ops.head_rmsnorm_rope(
            stream,
            HeadNormRopeArgs {
                x: scratch.q.device_ptr(),
                weight: w.q_norm,
                pos_ptr,
                tokens: t_u32,
                start_pos,
                heads: q_heads,
                head_dim,
                rope_dim,
                eps,
                rope_theta,
            },
        )?;
        ops.head_rmsnorm_rope(
            stream,
            HeadNormRopeArgs {
                x: scratch.k.device_ptr(),
                weight: w.k_norm,
                pos_ptr,
                tokens: t_u32,
                start_pos,
                heads: kv_heads,
                head_dim,
                rope_dim,
                eps,
                rope_theta,
            },
        )?;
        linear.forward_pair(
            stream,
            &w.index_q_proj,
            scratch.idx_q.device_ptr(),
            &w.index_k_proj,
            scratch.idx_k.device_ptr(),
            scratch.x_norm.device_ptr(),
            t,
        )?;
        if let Some(iqn) = w.idx_q_norm {
            ops.head_rmsnorm_rope(
                stream,
                HeadNormRopeArgs {
                    x: scratch.idx_q.device_ptr(),
                    weight: iqn,
                    pos_ptr,
                    tokens: t_u32,
                    start_pos,
                    heads: indexer.heads,
                    head_dim: indexer.head_dim,
                    rope_dim: rope_dim.min(indexer.head_dim),
                    eps,
                    rope_theta,
                },
            )?;
        }
        let use_compressed =
            kv_layer.compressed_block_size > 0 && w.idx_k_norm.is_some() && qsa_idx_tail.is_some();
        let append_idx_dim = if use_compressed { 0 } else { indexer.head_dim };
        if kv_mode == 0 {
            ops.kv_cache_append(
                stream,
                KvAppendArgs {
                    k_in: scratch.k.device_ptr(),
                    v_in: scratch.v.device_ptr(),
                    idx_k_in: scratch.idx_k.device_ptr(),
                    k_cache: kv_layer.k_cache.device_ptr(),
                    v_cache: kv_layer.v_cache.device_ptr(),
                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                    cold_k_cache: cold_k,
                    cold_v_cache: cold_v,
                    hot_vram_tokens,
                    pos_ptr,
                    block_table,
                    tokens: t_u32,
                    start_pos,
                    kv_dim: kv_heads * head_dim,
                    idx_dim: append_idx_dim,
                },
            )?;
        } else {
            ops.kv_cache_append_quant(
                stream,
                KvAppendQuantArgs {
                    k_in: scratch.k.device_ptr(),
                    v_in: scratch.v.device_ptr(),
                    idx_k_in: scratch.idx_k.device_ptr(),
                    k_cache: kv_layer.k_cache.device_ptr(),
                    v_cache: kv_layer.v_cache.device_ptr(),
                    k_scales: k_scale_ptr.expect("quantized KV always allocates k_scales"),
                    v_scales: v_scale_ptr.expect("quantized KV always allocates v_scales"),
                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                    cold_k_cache: cold_k,
                    cold_v_cache: cold_v,
                    cold_k_scales: cold_ks,
                    cold_v_scales: cold_vs,
                    hot_vram_tokens,
                    pos_ptr,
                    block_table,
                    tokens: t_u32,
                    start_pos,
                    kv_heads,
                    head_dim,
                    idx_dim: append_idx_dim,
                    kv_mode,
                },
            )?;
        }
        if use_compressed {
            let ikn = w.idx_k_norm.expect("checked above");
            let tail_ptr = qsa_idx_tail.expect("checked above");
            if let Some((ring, layer_idx)) = spec_idx_tail_backups {
                // Step token-by-token so linear speculative rollback restores exact QSA tails.
                let idx_row_bytes = indexer.head_dim as usize * 2;
                for r in 0..t {
                    ops.qsa_compress_idx_k(
                        stream,
                        QsaCompressIdxArgs {
                            idx_k_in: scratch.idx_k.device_ptr().offset(r * idx_row_bytes),
                            idx_k_tail: tail_ptr,
                            idx_k_norm: ikn,
                            idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                            pos_ptr,
                            block_table,
                            tokens: 1,
                            start_pos: if pos_ptr.is_some() {
                                r as u32
                            } else {
                                start_pos + r as u32
                            },
                            idx_dim: indexer.head_dim,
                            rope_dim: rope_dim.min(indexer.head_dim),
                            block_size: indexer.block_tokens,
                            eps,
                            rope_theta,
                        },
                    )?;
                    if let Some(backups) = ring.qsa_idx_tails.get(r)
                        && let Some((_, backup)) = backups.iter().find(|(idx, _)| *idx == layer_idx)
                    {
                        backup.device_ptr().copy_from_device_async(
                            tail_ptr,
                            backup.bytes(),
                            stream,
                        )?;
                    }
                }
            } else {
                ops.qsa_compress_idx_k(
                    stream,
                    QsaCompressIdxArgs {
                        idx_k_in: scratch.idx_k.device_ptr(),
                        idx_k_tail: tail_ptr,
                        idx_k_norm: ikn,
                        idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                        pos_ptr,
                        block_table,
                        tokens: t_u32,
                        start_pos: if pos_ptr.is_some() { 0 } else { start_pos },
                        idx_dim: indexer.head_dim,
                        rope_dim: rope_dim.min(indexer.head_dim),
                        block_size: indexer.block_tokens,
                        eps,
                        rope_theta,
                    },
                )?;
            }
        }
        let sel_stride = if w.idx_k_norm.is_some() {
            indexer.max_blocks + 1
        } else {
            indexer.max_blocks
        };
        let iq_row_bytes = (indexer.heads * indexer.head_dim) as usize * 2;
        let (index_chunk, index_stride) = if use_compressed
            && !for_graph
            && pos_ptr.is_none()
            && t > MAX_VERIFY_TOKENS
            && t % QSA_INDEX_CHUNK == 0
            && (indexer.heads, indexer.head_dim, indexer.block_tokens) == (4, 128, 4)
            && (start_pos / 4).min(scores_stride) >= 1024
        {
            let stride = ((start_pos + t_u32) / 4)
                .next_multiple_of(32)
                .min(scores_stride);
            let rows = scratch.block_scores.bytes() / (stride as usize * size_of::<f32>());
            (rows / QSA_INDEX_CHUNK * QSA_INDEX_CHUNK, stride)
        } else {
            (QSA_INDEX_CHUNK, scores_stride)
        };
        for row_off in (0..t).step_by(index_chunk) {
            let sub = (t - row_off).min(index_chunk);
            let sub_u32 = sub as u32;
            let sub_start_pos = start_pos + row_off as u32;
            let iq_ptr = scratch.idx_q.device_ptr().offset(row_off * iq_row_bytes);
            let sel_b_ptr = scratch
                .sel_blocks
                .device_ptr()
                .offset(row_off * sel_stride as usize * 4);
            let sel_c_ptr = scratch.sel_counts.device_ptr().offset(row_off * 4);
            if use_compressed {
                let comp_grid = if for_graph {
                    scores_stride.div_ceil(4).clamp(1, 512)
                } else {
                    ((sub_start_pos + sub_u32) / indexer.block_tokens)
                        .min(index_stride)
                        .div_ceil(4)
                        .clamp(1, 512)
                };
                ops.qsa_index_topk_compressed(
                    stream,
                    QsaIndexCompressedArgs {
                        idx_q: iq_ptr,
                        idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                        block_scores: scratch.block_scores.device_ptr(),
                        selected_blocks: sel_b_ptr,
                        selected_counts: sel_c_ptr,
                        pos_ptr,
                        block_table,
                        tokens: sub_u32,
                        start_pos: sub_start_pos,
                        idx_heads: indexer.heads,
                        idx_head_dim: indexer.head_dim,
                        block_size: indexer.block_tokens,
                        scores_stride: index_stride,
                        grid_blocks: comp_grid,
                        topk_blocks: indexer.max_blocks,
                        long_prefill: !for_graph && t > MAX_VERIFY_TOKENS,
                    },
                )?;
            } else if let Some(ikn) = w.idx_k_norm {
                let official_grid = if for_graph {
                    scores_stride.clamp(1, 256)
                } else {
                    ((sub_start_pos + sub_u32) / indexer.block_tokens)
                        .min(scores_stride)
                        .clamp(1, 256)
                };
                ops.qsa_index_topk_official(
                    stream,
                    QsaIndexOfficialArgs {
                        idx_q: iq_ptr,
                        idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                        idx_k_norm: ikn,
                        block_scores: scratch.block_scores.device_ptr(),
                        selected_blocks: sel_b_ptr,
                        selected_counts: sel_c_ptr,
                        pos_ptr,
                        block_table,
                        tokens: sub_u32,
                        start_pos: sub_start_pos,
                        idx_heads: indexer.heads,
                        idx_head_dim: indexer.head_dim,
                        rope_dim: rope_dim.min(indexer.head_dim),
                        block_size: indexer.block_tokens,
                        scores_stride,
                        grid_blocks: official_grid,
                        topk_blocks: indexer.max_blocks,
                        eps,
                        rope_theta,
                    },
                )?;
            } else {
                ops.qsa_index_topk(
                    stream,
                    QsaIndexArgs {
                        idx_q: iq_ptr,
                        idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                        idx_head_weights: w.index_head_weights,
                        block_scores: scratch.block_scores.device_ptr(),
                        selected_blocks: sel_b_ptr,
                        selected_counts: sel_c_ptr,
                        pos_ptr,
                        block_table,
                        tokens: sub_u32,
                        start_pos: sub_start_pos,
                        idx_heads: indexer.heads,
                        idx_head_dim: indexer.head_dim,
                        block_size: indexer.block_tokens,
                        scores_stride,
                        grid_blocks,
                        topk_blocks: indexer.max_blocks,
                    },
                )?;
            }
        }
        if t == 1 || (for_graph && t <= 8) {
            let (k_p, v_p, ks_p, vs_p, sb_p, bt_p, stage_orig) = if let Some(stage) = qsa_kv_stage {
                let (kv_row, sc_row) =
                    kv_row_and_scale_bytes(kv_heads, head_dim, kv_layer.kv_precision);
                ops.qsa_stage_sparse_kv(
                    stream,
                    QsaStageKvArgs {
                        src_k: kv_layer.k_cache.device_ptr(),
                        src_v: kv_layer.v_cache.device_ptr(),
                        src_k_scales: k_scale_ptr,
                        src_v_scales: v_scale_ptr,
                        cold_src_k: cold_k,
                        cold_src_v: cold_v,
                        cold_src_k_scales: cold_ks,
                        cold_src_v_scales: cold_vs,
                        hot_vram_tokens,
                        dst_k: stage.k.device_ptr(),
                        dst_v: stage.v.device_ptr(),
                        dst_k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                        dst_v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                        sel_blocks: scratch.sel_blocks.device_ptr(),
                        sel_counts: scratch.sel_counts.device_ptr(),
                        hash_key: stage.hash_key.device_ptr(),
                        hash_val: stage.hash_val.device_ptr(),
                        unique_blocks: stage.unique_blocks.device_ptr(),
                        staged_sel_blocks: stage.sel_blocks.device_ptr(),
                        stage_count: stage.stage_count.device_ptr(),
                        pos_ptr,
                        block_table,
                        start_pos,
                        rows: t_u32,
                        sel_stride,
                        hash_mask: stage.hash_mask,
                        prefix_only: false,
                        block_size: indexer.block_tokens,
                        kv_row_bytes: kv_row,
                        scale_row_bytes: sc_row,
                        max_unique_blocks: (t_u32 * sel_stride).min(stage.max_unique_blocks),
                    },
                )?;
                (
                    stage.k.device_ptr(),
                    stage.v.device_ptr(),
                    stage.k_scales.as_ref().map(Region::device_ptr),
                    stage.v_scales.as_ref().map(Region::device_ptr),
                    stage.sel_blocks.device_ptr(),
                    None,
                    Some(stage.unique_blocks.device_ptr()),
                )
            } else {
                (
                    kv_layer.k_cache.device_ptr(),
                    kv_layer.v_cache.device_ptr(),
                    k_scale_ptr,
                    v_scale_ptr,
                    scratch.sel_blocks.device_ptr(),
                    block_table,
                    None,
                )
            };
            ops.qsa_flash_decode(
                stream,
                QsaFlashDecodeArgs {
                    rows: t as u32,
                    selected_stride: sel_stride,
                    q: scratch.q.device_ptr(),
                    k_cache: k_p,
                    v_cache: v_p,
                    k_scales: ks_p,
                    v_scales: vs_p,
                    selected_blocks: sb_p,
                    selected_counts: scratch.sel_counts.device_ptr(),
                    partial_m: scratch.qsa_split_m.device_ptr(),
                    partial_l: scratch.qsa_split_l.device_ptr(),
                    partial_o: scratch.qsa_split_o.device_ptr(),
                    out: scratch.attn_out.device_ptr(),
                    pos_ptr,
                    block_table: bt_p,
                    stage_orig_blocks: stage_orig,
                    start_pos,
                    q_heads,
                    kv_heads,
                    head_dim,
                    block_size: indexer.block_tokens,
                    num_splits: QSA_DECODE_SPLITS as u32,
                    kv_mode,
                },
            )?;
        } else if let Some(stage) = qsa_kv_stage {
            let (kv_row, sc_row) =
                kv_row_and_scale_bytes(kv_heads, head_dim, kv_layer.kv_precision);
            let q_row_bytes = (q_heads * head_dim) as usize * 2;
            for row_off in (0..t).step_by(QSA_STAGE_ROWS) {
                let sub = (t - row_off).min(QSA_STAGE_ROWS);
                let sub_u32 = sub as u32;
                let sub_start_pos = start_pos + row_off as u32;
                let sel_b_ptr = scratch
                    .sel_blocks
                    .device_ptr()
                    .offset(row_off * sel_stride as usize * 4);
                let sel_c_ptr = scratch.sel_counts.device_ptr().offset(row_off * 4);
                ops.qsa_stage_sparse_kv(
                    stream,
                    QsaStageKvArgs {
                        src_k: kv_layer.k_cache.device_ptr(),
                        src_v: kv_layer.v_cache.device_ptr(),
                        src_k_scales: k_scale_ptr,
                        src_v_scales: v_scale_ptr,
                        cold_src_k: cold_k,
                        cold_src_v: cold_v,
                        cold_src_k_scales: cold_ks,
                        cold_src_v_scales: cold_vs,
                        hot_vram_tokens,
                        dst_k: stage.k.device_ptr(),
                        dst_v: stage.v.device_ptr(),
                        dst_k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                        dst_v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                        sel_blocks: sel_b_ptr,
                        sel_counts: sel_c_ptr,
                        hash_key: stage.hash_key.device_ptr(),
                        hash_val: stage.hash_val.device_ptr(),
                        unique_blocks: stage.unique_blocks.device_ptr(),
                        staged_sel_blocks: stage.sel_blocks.device_ptr(),
                        stage_count: stage.stage_count.device_ptr(),
                        pos_ptr,
                        block_table,
                        start_pos: sub_start_pos,
                        rows: sub_u32,
                        sel_stride,
                        hash_mask: stage.hash_mask,
                        prefix_only: false,
                        block_size: indexer.block_tokens,
                        kv_row_bytes: kv_row,
                        scale_row_bytes: sc_row,
                        max_unique_blocks: (sub_u32 * sel_stride).min(stage.max_unique_blocks),
                    },
                )?;
                ops.qsa_sparse_attn(
                    stream,
                    QsaSparseAttnArgs {
                        q: scratch.q.device_ptr().offset(row_off * q_row_bytes),
                        k_cache: stage.k.device_ptr(),
                        v_cache: stage.v.device_ptr(),
                        k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                        v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                        selected_blocks: stage.sel_blocks.device_ptr(),
                        selected_counts: sel_c_ptr,
                        out: scratch.attn_out.device_ptr().offset(row_off * q_row_bytes),
                        pos_ptr,
                        block_table: None,
                        stage_orig_blocks: Some(stage.unique_blocks.device_ptr()),
                        tokens: sub_u32,
                        start_pos: sub_start_pos,
                        q_heads,
                        kv_heads,
                        head_dim,
                        block_size: indexer.block_tokens,
                        topk_blocks: sel_stride,
                        kv_mode,
                    },
                )?;
            }
        } else {
            ops.qsa_sparse_attn(
                stream,
                QsaSparseAttnArgs {
                    q: scratch.q.device_ptr(),
                    k_cache: kv_layer.k_cache.device_ptr(),
                    v_cache: kv_layer.v_cache.device_ptr(),
                    k_scales: k_scale_ptr,
                    v_scales: v_scale_ptr,
                    selected_blocks: scratch.sel_blocks.device_ptr(),
                    selected_counts: scratch.sel_counts.device_ptr(),
                    out: scratch.attn_out.device_ptr(),
                    pos_ptr,
                    block_table,
                    stage_orig_blocks: None,
                    tokens: t_u32,
                    start_pos,
                    q_heads,
                    kv_heads,
                    head_dim,
                    block_size: indexer.block_tokens,
                    topk_blocks: sel_stride,
                    kv_mode,
                },
            )?;
        }
        if w.has_q_gate {
            ops.mul_sigmoid_inplace(
                stream,
                scratch.attn_out.device_ptr(),
                scratch.q_gate.device_ptr(),
                t_u32 * q_heads * head_dim,
            )?;
        }
        linear.forward(
            stream,
            &w.o_proj,
            scratch.attn_out.device_ptr(),
            scratch.mixer_out.device_ptr(),
            t,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_moe_ffn(
    ops: &KernelOps,
    linear: &LinearDispatcher,
    stream: &Stream,
    layer_idx: usize,
    moe: &MoeWeights,
    expert_cache: Option<&TieredExpertCache>,
    scratch: &ForwardScratch,
    t: usize,
    h: u32,
    routed_experts: u32,
    active_experts: u32,
    expert_inter: u32,
    shared_inter: u32,
    verify: bool,
    routing_policy: RoutingPolicy,
) -> Result<()> {
    let t_u32 = t as u32;
    let (route_threshold, route_min_experts) = match routing_policy {
        RoutingPolicy::ExactTopK => (0.0, active_experts),
        RoutingPolicy::AdaptiveThreshold {
            threshold,
            min_experts,
        } => (threshold, min_experts),
    };
    let adaptive_routes = routed_experts <= 256 && route_threshold > 0.0;

    // 1. Router logits (+ shared expert gate co-launched when present) and top-k selection on GPU.
    // SAFETY: router weights and routing buffers match `t` and `routed_experts`.
    unsafe {
        if let Some(shared) = &moe.shared {
            linear.forward_pair(
                stream,
                &moe.router,
                scratch.router_logits.device_ptr(),
                &shared.gate,
                scratch.shared_gate.device_ptr(),
                scratch.x_norm.device_ptr(),
                t,
            )?;
        } else {
            linear.forward(
                stream,
                &moe.router,
                scratch.x_norm.device_ptr(),
                scratch.router_logits.device_ptr(),
                t,
            )?;
        }
        ops.moe_route_topk(
            stream,
            MoeRouteArgs {
                router_logits: scratch.router_logits.device_ptr(),
                topk_ids: scratch.topk_ids.device_ptr(),
                topk_weights: scratch.topk_weights.device_ptr(),
                tokens: t_u32,
                num_experts: routed_experts,
                topk: active_experts,
                threshold: route_threshold,
                min_experts: route_min_experts,
            },
        )?;
    }

    // 2. Zero-sync async route logging for tiered expert promotion after the step finishes
    // (safe inside captured CUDA Graphs; tiled prefills use the GPU frequency histogram instead).
    let tile_shape = t >= 4 && routed_experts <= 512 && !(verify && t <= 16);
    let w3_tiled_max = if tile_shape
        && matches!(moe.expert_format, super::weights::RoutedFormat::W3(_))
        && ops.has_w3_fp4()
        && h == 2048
        && expert_inter == 512
        && active_experts == 8
    {
        ion_kernels::ops::KernelOps::w3_tiled_max_tokens(scratch.logits.bytes())
    } else {
        0
    };
    let use_w3_tiled = w3_tiled_max >= 16;
    let gate_format = moe.expert_format.kernel_tag();
    let down_format = moe.down_format.kernel_tag();
    let use_w3_prefill = use_w3_tiled
        && !verify
        && t > 16
        && gate_format == 68
        && down_format == 68
        && ops.w3_prefill_fits(t, scratch.logits.bytes());
    let use_tiles = tile_shape && !matches!(moe.expert_format, super::weights::RoutedFormat::W3(_));
    let use_prefill_hist =
        tile_shape && expert_cache.is_some_and(TieredExpertCache::has_prefill_hist);
    if !use_prefill_hist && let Some(cache) = expert_cache {
        let count = t.saturating_mul(active_experts as usize);
        if count <= cache.max_logged_ids_per_layer() {
            cache.record_layer_route_async(layer_idx, &scratch.topk_ids, count, stream)?;
        }
    }

    // 3. Shared expert on `stream` (`shared.gate` already computed alongside `moe.router`).
    let has_shared = if let Some(shared) = &moe.shared {
        // SAFETY: shared expert weights and scratch buffers match `t` and `shared_inter`.
        unsafe {
            linear.forward(
                stream,
                &shared.gate_up,
                scratch.x_norm.device_ptr(),
                scratch.shared_gu.device_ptr(),
                t,
            )?;
            ops.swiglu(
                stream,
                scratch.shared_gu.device_ptr(),
                scratch.shared_act.device_ptr(),
                t_u32,
                shared_inter,
            )?;
            linear.forward(
                stream,
                &shared.down,
                scratch.shared_act.device_ptr(),
                scratch.shared_out.device_ptr(),
                t,
            )?;
        }
        true
    } else {
        false
    };

    let up_format = moe.up_format.map(|format| format as u32);
    let total_items = t_u32 * active_experts;
    if use_tiles || (use_prefill_hist && !use_w3_prefill) {
        let out_expert_counts = if use_prefill_hist {
            expert_cache.and_then(|c| c.prefill_hist_layer_ptr(layer_idx))
        } else {
            None
        };
        // SAFETY: pointer tables, tile scratch, and activation buffers match `t` and layer dims.
        unsafe {
            ops.moe_build_expert_tiles(
                stream,
                MoeBuildTilesArgs {
                    topk_ids: scratch.topk_ids.device_ptr(),
                    sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                    tile_experts: scratch.moe_tile_experts.device_ptr(),
                    tile_starts: scratch.moe_tile_starts.device_ptr(),
                    tile_lens: scratch.moe_tile_lens.device_ptr(),
                    tile_count: scratch.moe_tile_count.device_ptr(),
                    out_expert_counts,
                    total_items,
                    num_experts: routed_experts,
                },
            )?;
        }
    }
    if use_tiles {
        let max_tiles = total_items.min(routed_experts + total_items / 8);
        scratch
            .moe_accum
            .subregion(0, t * h as usize * 4)?
            .zero_async(stream)?;
        // SAFETY: the route builder populated the tile arrays on this stream.
        unsafe {
            ops.moe_tiled_gate_up_swiglu_quant(
                stream,
                MoeTiledGateUpQuantArgs {
                    expert_data_ptrs: moe.gu_data_ptrs,
                    expert_scale_ptrs: moe.gu_scale_ptrs,
                    expert_meta_ptrs: moe.gu_meta_ptrs,
                    expert_tensor_scales: moe.gu_tensor_scales,
                    x_norm: scratch.x_norm.device_ptr(),
                    sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                    tile_experts: scratch.moe_tile_experts.device_ptr(),
                    tile_starts: scratch.moe_tile_starts.device_ptr(),
                    tile_lens: scratch.moe_tile_lens.device_ptr(),
                    tile_count: scratch.moe_tile_count.device_ptr(),
                    exp_act: scratch.exp_act.device_ptr(),
                    max_tiles,
                    topk: active_experts,
                    hidden: h,
                    inter: expert_inter,
                    format_tag: gate_format,
                    up_format_tag: up_format,
                },
            )?;
            ops.moe_tiled_down_accum_quant(
                stream,
                MoeTiledDownQuantArgs {
                    expert_data_ptrs: moe.down_data_ptrs,
                    expert_scale_ptrs: moe.down_scale_ptrs,
                    expert_meta_ptrs: moe.down_meta_ptrs,
                    expert_tensor_scales: moe.down_tensor_scales,
                    exp_act: scratch.exp_act.device_ptr(),
                    topk_weights: scratch.topk_weights.device_ptr(),
                    sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                    tile_experts: scratch.moe_tile_experts.device_ptr(),
                    tile_starts: scratch.moe_tile_starts.device_ptr(),
                    tile_lens: scratch.moe_tile_lens.device_ptr(),
                    tile_count: scratch.moe_tile_count.device_ptr(),
                    accum: scratch.moe_accum.device_ptr(),
                    max_tiles,
                    topk: active_experts,
                    hidden: h,
                    inter: expert_inter,
                    format_tag: down_format,
                },
            )?;
            ops.moe_finish(
                stream,
                MoeFinishArgs {
                    accum: scratch.moe_accum.device_ptr(),
                    shared_out: scratch.shared_out.device_ptr(),
                    shared_gate_logit: scratch.shared_gate.device_ptr(),
                    out: scratch.ffn_out.device_ptr(),
                    tokens: t_u32,
                    hidden: h,
                    has_shared,
                },
            )?;
        }
    } else {
        // SAFETY: pointer tables, activations, and scratch buffers match layer dims.
        unsafe {
            let gate_up = MoeGroupedGateUpQuantArgs {
                expert_data_ptrs: moe.gu_data_ptrs,
                expert_scale_ptrs: moe.gu_scale_ptrs,
                expert_meta_ptrs: moe.gu_meta_ptrs,
                expert_tensor_scales: moe.gu_tensor_scales,
                x_norm: scratch.x_norm.device_ptr(),
                topk_ids: scratch.topk_ids.device_ptr(),
                exp_act: scratch.exp_act.device_ptr(),
                tokens: t_u32,
                topk: active_experts,
                hidden: h,
                inter: expert_inter,
                format_tag: gate_format,
                up_format_tag: up_format,
                expert_splits: moe.gu_splits,
            };
            let down = MoeGroupedDownQuantArgs {
                expert_data_ptrs: moe.down_data_ptrs,
                expert_scale_ptrs: moe.down_scale_ptrs,
                expert_meta_ptrs: moe.down_meta_ptrs,
                expert_tensor_scales: moe.down_tensor_scales,
                exp_act: scratch.exp_act.device_ptr(),
                topk_ids: scratch.topk_ids.device_ptr(),
                topk_weights: scratch.topk_weights.device_ptr(),
                shared_out: scratch.shared_out.device_ptr(),
                shared_gate_logit: scratch.shared_gate.device_ptr(),
                out: scratch.ffn_out.device_ptr(),
                tokens: t_u32,
                topk: active_experts,
                hidden: h,
                inter: expert_inter,
                has_shared,
                format_tag: down_format,
                expert_splits: moe.down_splits,
            };
            // The LM projection follows every MoE layer, so its scratch can hold per-route down outputs.
            let down_bytes = t * active_experts as usize * h as usize * 2;
            let iq_scratch =
                down_bytes + t * active_experts as usize * expert_inter as usize / 32 * 36;
            if use_w3_prefill {
                let out_expert_counts = if use_prefill_hist {
                    expert_cache.and_then(|cache| cache.prefill_hist_layer_ptr(layer_idx))
                } else {
                    None
                };
                ops.w3_moe_prefill(
                    stream,
                    &gate_up,
                    &down,
                    MoeBuildTilesArgs {
                        topk_ids: scratch.topk_ids.device_ptr(),
                        sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                        tile_experts: scratch.moe_tile_experts.device_ptr(),
                        tile_starts: scratch.moe_tile_starts.device_ptr(),
                        tile_lens: scratch.moe_tile_lens.device_ptr(),
                        tile_count: scratch.moe_tile_count.device_ptr(),
                        out_expert_counts,
                        total_items,
                        num_experts: routed_experts,
                    },
                    &scratch.logits,
                )?;
            } else if use_w3_tiled {
                for start in (0..t).step_by(w3_tiled_max) {
                    let sub_t = (t - start).min(w3_tiled_max);
                    let sub_t_u32 = sub_t as u32;
                    let sub_items = sub_t_u32 * active_experts;
                    let sub_max_tiles = sub_items.min(routed_experts + sub_items / 8);
                    let route_off = start * active_experts as usize * 4;
                    ops.moe_build_expert_tiles(
                        stream,
                        MoeBuildTilesArgs {
                            topk_ids: scratch.topk_ids.device_ptr().offset(route_off),
                            sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                            tile_experts: scratch.moe_tile_experts.device_ptr(),
                            tile_starts: scratch.moe_tile_starts.device_ptr(),
                            tile_lens: scratch.moe_tile_lens.device_ptr(),
                            tile_count: scratch.moe_tile_count.device_ptr(),
                            out_expert_counts: None,
                            total_items: sub_items,
                            num_experts: routed_experts,
                        },
                    )?;
                    let sub_down = MoeGroupedDownQuantArgs {
                        tokens: sub_t_u32,
                        topk_weights: down.topk_weights.offset(route_off),
                        shared_out: down.shared_out.offset(start * h as usize * 2),
                        shared_gate_logit: down.shared_gate_logit.offset(start * 2),
                        out: down.out.offset(start * h as usize * 2),
                        ..down
                    };
                    if adaptive_routes {
                        scratch
                            .logits
                            .subregion(0, sub_items as usize * expert_inter as usize * 4)?
                            .zero_async(stream)?;
                    }
                    ops.w3_moe_tiled(
                        stream,
                        moe.gu_data_ptrs,
                        gate_format,
                        moe.gu_splits,
                        moe.gu_tensor_scales,
                        scratch.x_norm.device_ptr().offset(start * h as usize * 2),
                        &sub_down,
                        scratch.moe_sorted_routes.device_ptr(),
                        scratch.moe_tile_experts.device_ptr(),
                        scratch.moe_tile_starts.device_ptr(),
                        scratch.moe_tile_lens.device_ptr(),
                        scratch.moe_tile_count.device_ptr(),
                        &scratch.logits,
                        sub_max_tiles,
                    )?;
                }
            } else if matches!(moe.expert_format, super::weights::RoutedFormat::W3(_)) {
                if verify
                    && t == 16
                    && routed_experts <= 512
                    && active_experts == 8
                    && h == 2048
                    && expert_inter == 512
                    && ops.has_w3_fp4()
                {
                    ops.moe_build_expert_tiles_m16(
                        stream,
                        MoeBuildTilesArgs {
                            topk_ids: scratch.topk_ids.device_ptr(),
                            sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                            tile_experts: scratch.moe_tile_experts.device_ptr(),
                            tile_starts: scratch.moe_tile_starts.device_ptr(),
                            tile_lens: scratch.moe_tile_lens.device_ptr(),
                            tile_count: scratch.moe_tile_count.device_ptr(),
                            out_expert_counts: None,
                            total_items,
                            num_experts: routed_experts,
                        },
                    )?;
                    if adaptive_routes {
                        scratch
                            .logits
                            .subregion(0, total_items as usize * expert_inter as usize * 4)?
                            .zero_async(stream)?;
                    }
                    ops.w3_moe_compact_m16(
                        stream,
                        gate_up,
                        down,
                        ion_kernels::ops::W3CompactTiles {
                            sorted_routes: scratch.moe_sorted_routes.device_ptr(),
                            tile_experts: scratch.moe_tile_experts.device_ptr(),
                            tile_starts: scratch.moe_tile_starts.device_ptr(),
                            tile_lens: scratch.moe_tile_lens.device_ptr(),
                            tile_count: scratch.moe_tile_count.device_ptr(),
                        },
                        &scratch.logits,
                    )?;
                } else {
                    ops.w3_moe(stream, gate_up, down, &scratch.logits, verify)?;
                }
            } else if t <= 8
                && (1..=8).contains(&active_experts)
                && h == 2048
                && expert_inter == 512
                && matches!(moe.expert_format, super::weights::RoutedFormat::Ggml(_))
                && matches!(moe.down_format, super::weights::RoutedFormat::Ggml(_))
                && iq_scratch <= scratch.logits.bytes()
            {
                let workspace = scratch.logits.device_ptr();
                ops.moe_iq_gate_up(stream, gate_up, workspace, moe.iq_q8_decode)?;
                ops.moe_iq_down(stream, down, workspace, moe.iq_q8_decode)?;
            } else if verify && (2..=8).contains(&t) && down_bytes <= scratch.logits.bytes() {
                ops.moe_verify_nvfp4_gate_up(stream, gate_up)?;
                ops.moe_verify_nvfp4_down(stream, down, scratch.logits.device_ptr())?;
            } else {
                ops.moe_grouped_gate_up_swiglu_quant(stream, gate_up)?;
                ops.moe_grouped_down_accum_quant(stream, down)?;
            }
        }
    }
    Ok(())
}

fn capture_bf16(
    stream: &Stream,
    region: &Region,
    name: &str,
    shape: &[u64],
    sink: &mut Vec<CapturedTensor>,
) -> Result<()> {
    let elems: usize = shape.iter().map(|&d| d as usize).product();
    let mut raw = vec![0u8; elems * 2];
    region.read_to_host_on_stream(&mut raw, stream)?;
    sink.push(CapturedTensor {
        name: name.to_owned(),
        shape: shape.to_vec(),
        data_f32: bf16_bytes_to_f32(&raw),
    });
    Ok(())
}

/// Computes normalized temperature + top-k + top-p probabilities over `logits`,
/// matching the CUDA sampler's exact temperature handling and ascending token-ID
/// tie break (`crates/kernels/cuda/sample.cu`, F7).
/// Mirrors `block_reduce_sum` in `crates/kernels/cuda/sample.cu` (`blockDim.x == 256`)
/// so CPU stochastic verification and CUDA sampling perform identical FP32 reductions (F7).
fn cuda_block_reduce_sum(n: usize, elem: impl Fn(usize) -> f32) -> f32 {
    let mut lanes = [0.0f32; 256];
    for (tid, lane) in lanes.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < n {
            acc += elem(i);
            i += 256;
        }
        *lane = acc;
    }
    let mut stride = 128usize;
    while stride > 0 {
        for tid in 0..stride {
            lanes[tid] += lanes[tid + stride];
        }
        stride >>= 1;
    }
    lanes[0]
}

/// Applies temperature, ranked top-k, and nucleus top-p filtering on CPU logits,
/// matching `crates/kernels/cuda/sample.cu` bit-for-bit (including 256-lane tree
/// reduction order and ascending token-ID tie-breaks, F7).
pub(crate) fn filtered_probs(logits: &[f32], params: &SamplingParams) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    let mut best_id = 0usize;
    let mut max_l = logits[0];
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if val > max_l {
            max_l = val;
            best_id = idx;
        }
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut one_hot = vec![0.0f32; n];
        one_hot[best_id] = 1.0;
        return one_hot;
    }

    let inv_temp = 1.0f32 / params.temperature;
    let mut probs: Vec<f32> = logits
        .iter()
        .map(|&x| ((x - max_l) * inv_temp).exp())
        .collect();
    let sum = cuda_block_reduce_sum(n, |i| probs[i]);
    if sum <= 0.0 || !sum.is_finite() {
        probs.fill(0.0);
        probs[best_id] = 1.0;
        return probs;
    }
    let inv_sum = 1.0f32 / sum;
    for p in &mut probs {
        *p *= inv_sum;
    }

    if params.top_k > 0 && (params.top_k as usize) < n {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| {
            probs[b]
                .to_bits()
                .cmp(&probs[a].to_bits())
                .then_with(|| a.cmp(&b))
        });
        for &idx in &order[params.top_k as usize..] {
            probs[idx] = 0.0;
        }
    }

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let target_mass = cuda_block_reduce_sum(n, |i| probs[i]) * params.top_p;
        let mut lo = 0u32;
        let mut hi = 0x3F80_0000u32;
        for _ in 0..32 {
            let mid = lo + ((hi - lo + 1) >> 1);
            let above = cuda_block_reduce_sum(n, |i| {
                let p = probs[i];
                if p > 0.0 && p.to_bits() >= mid {
                    p
                } else {
                    0.0
                }
            });
            if above >= target_mass {
                lo = mid;
            } else {
                hi = mid.saturating_sub(1);
            }
        }
        let p_bits = lo;
        let strict_mass = cuda_block_reduce_sum(n, |i| {
            let p = probs[i];
            if p > 0.0 && p.to_bits() > p_bits {
                p
            } else {
                0.0
            }
        });
        if strict_mass >= target_mass {
            for p in &mut probs {
                if *p > 0.0 && p.to_bits() <= p_bits {
                    *p = 0.0;
                }
            }
        } else {
            let mut lo_id = 0usize;
            let mut hi_id = n - 1;
            for _ in 0..24 {
                if lo_id >= hi_id {
                    break;
                }
                let mid_id = lo_id + ((hi_id - lo_id) >> 1);
                let tie_mass = cuda_block_reduce_sum(mid_id + 1, |i| {
                    let p = probs[i];
                    if p > 0.0 && p.to_bits() == p_bits {
                        p
                    } else {
                        0.0
                    }
                });
                if strict_mass + tie_mass >= target_mass {
                    hi_id = mid_id;
                } else {
                    lo_id = mid_id + 1;
                }
            }
            let tie_id_cutoff = lo_id;
            for (idx, p) in probs.iter_mut().enumerate() {
                if *p > 0.0 {
                    let b = p.to_bits();
                    let keep = b > p_bits || (b == p_bits && idx <= tie_id_cutoff);
                    if !keep {
                        *p = 0.0;
                    }
                }
            }
        }
    }

    let kept_sum = cuda_block_reduce_sum(n, |i| probs[i]);
    if kept_sum > 0.0 {
        let inv_kept = 1.0f32 / kept_sum;
        for p in &mut probs {
            *p *= inv_kept;
        }
    }
    probs
}

/// Deterministic uniform `[0, 1)` draw from `(seed, step)` via SplitMix64.
pub(crate) fn uniform_f32(seed: Option<u64>, step: u64) -> f32 {
    let mut x = seed
        .unwrap_or(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(step.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Samples a token index from a normalized probability slice.
pub(crate) fn sample_from_probs(probs: &[f32], seed: Option<u64>, step: u64) -> u32 {
    let u = uniform_f32(seed, step);
    let mut acc = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return idx as u32;
        }
    }
    probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}
