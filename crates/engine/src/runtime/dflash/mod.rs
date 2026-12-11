//! DFlash2 uses the target's embeddings and LM head. Only accepted target
//! hidden states enter its per-sequence attention window.

mod graphs;
mod weights;

use std::mem::offset_of;

use ion_hal::{
    DevicePtr, DiscreteVramArena, Event, MemoryBackend, Region, Stream, TieredHostOffload,
};
use ion_kernels::KernelOps;
use ion_kernels::linear::{
    Bf16CublasLt, LinearBackend, LinearWeights, Nvfp4Gemv, WeightFormat, backend_for,
};
use ion_kernels::ops::{DflashScalar, DflashTreeParams, RmsNormArgs, SparseProposal};
use ion_model::ModelError;

use crate::error::{EngineError, Result};
use weights::{Layout, Resident, checkpoint};

pub(super) const TAPS: [usize; 5] = [19, 23, 27, 31, 35];
const HIDDEN: usize = 2048;
const KV: usize = 2 * 128;
const INTER: usize = 6144;
const BLOCK: usize = 8;
const DRAFT: usize = BLOCK - 1;
const LAYERS: usize = 5;
const RANK: usize = 256;
const VOCAB: usize = 248320;
// Draft-only vocabulary shortlist: BPE merges are ordered by frequency, so the
// prefix covers nearly all draft proposals while cutting draft `lm_head` + `top16`
// bandwidth proportionally. Target verification always stays full-vocab lossless.
const DRAFT_VOCAB_SHORTLIST: usize = 98_304;
const WINDOW: usize = 2048;
const MAX_POSITION: usize = 1 << 20;
const COMMIT_ROWS: usize = 128;
const KV_PLANE: usize = WINDOW * KV * size_of::<u16>();
const SLOT_BYTES: usize = LAYERS * 2 * KV_PLANE;
// Bf16CublasLt's shared per-handle cuBLASLt workspace in ion-hal.
const CUBLAS_BYTES: usize = 4 << 20;
const TOP16_PARTIAL: usize = DRAFT * VOCAB.div_ceil(1024) * 16;

// This type describes device memory only. It is never instantiated on the host.
#[repr(C, align(256))]
struct Buffers {
    commit_taps: [u16; BLOCK * TAPS.len() * HIDDEN],
    ctx: [u16; COMMIT_ROWS * HIDDEN],
    kv: [u16; COMMIT_ROWS * 2 * KV],
    residual: [u16; BLOCK * HIDDEN],
    normed: [u16; BLOCK * HIDDEN],
    coeffs: [u16; BLOCK * 512],
    conv: [u16; BLOCK * HIDDEN],
    qkv: [u16; BLOCK * (HIDDEN + 2 * KV)],
    attn: [u16; BLOCK * HIDDEN],
    projected: [u16; BLOCK * HIDDEN],
    gate_up: [u16; BLOCK * 2 * INTER],
    activated: [u16; BLOCK * INTER],
    logits: [u16; DRAFT * VOCAB],
    selector: [u16; DRAFT * RANK],
    top_ids: [u32; DRAFT * 16],
    top_values: [f32; DRAFT * 16],
    tile_ids: [u32; TOP16_PARTIAL],
    tile_values: [f32; TOP16_PARTIAL],
    block_ids: [u32; BLOCK],
    tree_ids: [u32; 16],
    tree_parents: [i32; 16],
    graph_params: [u64; 4],
    tree_params: DflashTreeParams,
}

#[derive(Default)]
pub(super) struct ProposalSampling {
    pub temperature: f32,
    pub seed: u64,
    pub draws: u64,
}

macro_rules! buf {
    ($this:expr, $field:ident) => {
        $this
            .buffers
            .device_ptr()
            .offset(offset_of!(Buffers, $field))
    };
}

fn workspace_bytes(max_context: usize, slots: usize) -> Result<usize> {
    if !(1..=MAX_POSITION).contains(&max_context) || slots == 0 {
        return Err(ModelError::InvalidConfig(format!(
            "DFlash2 requires 1..={MAX_POSITION} context positions and at least one cache slot, got {max_context} and {slots}"
        )).into());
    }
    slots
        .checked_mul(SLOT_BYTES)
        .and_then(|b| b.checked_add(size_of::<Buffers>()))
        .ok_or_else(|| {
            ModelError::InvalidConfig("DFlash2 cache exceeds the device address range".into())
                .into()
        })
}

fn resident_bytes(weights: &Layout<'_>, workspace: usize) -> Result<(u64, u64)> {
    let device = (weights.device_bytes() + CUBLAS_BYTES) as u64;
    let total = device
        .checked_add(workspace as u64)
        .ok_or_else(|| ModelError::InvalidConfig("DFlash2 plan size overflow".into()))?;
    Ok((total, weights.pinned_bytes() as u64))
}

/// Device and mapped pinned-host bytes required by the selected drafter. Includes
/// scratch, target-head logits, and all KV cache slots (including snapshots).
/// Target hidden-state tap capture is reserved by the caller.
pub fn dflash_memory(
    checkpoint_spec: &str,
    max_context: usize,
    slots: usize,
) -> Result<(u64, u64)> {
    let workspace = workspace_bytes(max_context, slots)?;
    let (index, format) = checkpoint(checkpoint_spec)?;
    let layout = Layout::read(&index, format)?;
    resident_bytes(&layout, workspace)
}

pub(super) struct Dflash {
    graphs: graphs::Graphs,
    weights: Resident,
    buffers: Region,
    cache: Region,
    _tree_host_arena: TieredHostOffload,
    tree_host_pinned: Region,
    tree_ready: Event,
    ops: KernelOps,
    bf16: Bf16CublasLt,
    nvfp4: Nvfp4Gemv,
    quant_head: Option<Box<dyn LinearBackend>>,
    max_context: usize,
    slots: usize,
    device_bytes: u64,
    host_bytes: u64,
}

impl Dflash {
    pub fn load(spec: &str, max_context: usize, slots: usize) -> Result<Self> {
        let workspace = workspace_bytes(max_context, slots)?;
        let (index, format) = checkpoint(spec)?;
        let layout = Layout::read(&index, format)?;
        let (device_bytes, host_bytes) = resident_bytes(&layout, workspace)?;
        let weights = layout.upload()?;
        let mut arena = DiscreteVramArena::new(workspace)?;
        let buffers = arena.reserve(size_of::<Buffers>(), 256)?;
        let cache = arena.reserve(slots * SLOT_BYTES, 256)?;
        let mut tree_host_arena = TieredHostOffload::new(512)?;
        let tree_host_pinned = tree_host_arena.reserve(128, 256)?;
        let tree_ready = Event::new_sync_only()?;
        let bf16 = Bf16CublasLt::new();
        bf16.warmup()?;
        Ok(Self {
            graphs: graphs::Graphs::default(),
            weights,
            buffers,
            cache,
            _tree_host_arena: tree_host_arena,
            tree_host_pinned,
            tree_ready,
            bf16,
            nvfp4: Nvfp4Gemv::without_dequant_workspace(),
            ops: KernelOps::load()?,
            quant_head: None,
            slots,
            max_context,
            device_bytes,
            host_bytes,
        })
    }

    pub fn vram_bytes(&self) -> u64 {
        self.device_bytes
    }
    pub fn pinned_bytes(&self) -> u64 {
        self.host_bytes
    }

    fn slot(&self, slot: usize) -> Result<DevicePtr> {
        if slot >= self.slots {
            return Err(ModelError::InvalidConfig(format!(
                "DFlash2 cache slot {slot} exceeds {} slots",
                self.slots
            ))
            .into());
        }
        Ok(self.cache.device_ptr().offset(slot * SLOT_BYTES))
    }

    pub fn copy_context(&self, src_slot: usize, dst_slot: usize, stream: &Stream) -> Result<()> {
        let src = self.slot(src_slot)?;
        let dst = self.slot(dst_slot)?;
        if src_slot != dst_slot {
            // SAFETY: both full slots belong to this cache and are disjoint.
            unsafe { dst.copy_from_device_async(src, SLOT_BYTES, stream)? };
        }
        Ok(())
    }

    fn check_context(&self, end: usize) -> Result<()> {
        if end > self.max_context {
            return Err(EngineError::SequenceOverflow {
                len: end,
                max: self.max_context,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn project(
        &self,
        stream: &Stream,
        matrix: weights::Matrix,
        input: usize,
        output: usize,
        x: DevicePtr,
        y: DevicePtr,
        rows: usize,
    ) -> Result<()> {
        let weights = self.weights.linear(matrix, input, output);
        let backend: &dyn LinearBackend = match weights.format {
            WeightFormat::Nvfp4 => &self.nvfp4,
            _ => &self.bf16,
        };
        unsafe { backend.forward(stream, &weights, x, y, rows)? };
        Ok(())
    }

    unsafe fn norm(
        &self,
        stream: &Stream,
        weight: usize,
        x: DevicePtr,
        out: DevicePtr,
        rows: usize,
    ) -> Result<()> {
        unsafe {
            self.ops.rmsnorm(
                stream,
                RmsNormArgs {
                    x,
                    weight: self.weights.at(weight),
                    out,
                    rows: rows as u32,
                    dim: HIDDEN as u32,
                    eps: 1e-6,
                },
            )?
        };
        Ok(())
    }

    /// Project accepted target rows into all five layer-specific draft KV windows.
    ///
    /// # Safety
    /// `taps` must contain `rows` contiguous rows of five BF16 target hidden
    /// states, live until the stream completes. Drive a drafter on one ordered stream.
    pub unsafe fn commit(
        &mut self,
        slot: usize,
        base_pos: usize,
        taps: DevicePtr,
        rows: usize,
        stream: &Stream,
    ) -> Result<()> {
        let cache = self.slot(slot)?;
        self.check_context(base_pos.saturating_add(rows))?;
        let tap_width = HIDDEN * TAPS.len();
        if slot == 0 && (1..=BLOCK).contains(&rows) {
            let params = buf!(self, graph_params);
            let staged = buf!(self, commit_taps);
            // Only the fixed device address enters the graph. Taps can come
            // from any offset of the verifier/prefill feature buffer.
            unsafe {
                staged.copy_from_device_async(taps, rows * tap_width * 2, stream)?;
                self.ops
                    .dflash_set_params(stream, params, base_pos as u32, 0)?;
            }
            let next = self.graphs.commit[rows - 1].execute(stream, || unsafe {
                self.commit_chunk(stream, cache, staged, rows, params.into())
            })?;
            if let Some(state) = next {
                self.graphs.commit[rows - 1] = state;
            }
            return Ok(());
        }
        // Rows older than the last complete window have no visible cache entries.
        let first = rows.saturating_sub(WINDOW);
        for start in (first..rows).step_by(COMMIT_ROWS) {
            let count = (rows - start).min(COMMIT_ROWS);
            let pos = (base_pos + start) as u32;
            unsafe {
                self.commit_chunk(
                    stream,
                    cache,
                    taps.offset(2 * start * tap_width),
                    count,
                    pos.into(),
                )?;
            }
        }
        Ok(())
    }

    /// Commits a non-contiguous accepted root-to-leaf tree path from `taps` into DFlash2 KV.
    ///
    /// # Safety
    /// `taps` holds `[<= 16, 5 * 2048]` BF16 target hidden states live on `stream`.
    pub unsafe fn commit_tree(
        &mut self,
        slot: usize,
        base_pos: usize,
        taps: DevicePtr,
        path: ion_kernels::ops::TreeAcceptedPath,
        stream: &Stream,
    ) -> Result<()> {
        let rows = path.len as usize;
        if rows == 0 {
            return Ok(());
        }
        let cache = self.slot(slot)?;
        self.check_context(base_pos.saturating_add(rows))?;
        let tap_width = HIDDEN * TAPS.len();
        let staged = buf!(self, commit_taps);
        unsafe {
            self.ops
                .gather_rows_bf16(stream, taps, staged, path, tap_width as u32)?;
        }
        if slot == 0 && (1..=BLOCK).contains(&rows) {
            let params = buf!(self, graph_params);
            unsafe {
                self.ops
                    .dflash_set_params(stream, params, base_pos as u32, 0)?;
            }
            let next = self.graphs.commit[rows - 1].execute(stream, || unsafe {
                self.commit_chunk(stream, cache, staged, rows, params.into())
            })?;
            if let Some(state) = next {
                self.graphs.commit[rows - 1] = state;
            }
            return Ok(());
        }
        unsafe {
            self.commit_chunk(stream, cache, staged, rows, (base_pos as u32).into())?;
        }
        Ok(())
    }

    /// Proposes a dynamic 16-node speculative tree (`[u32; 16]` tokens, `[i32; 16]` parents)
    /// using the already-computed DFlash2 top-16 unary + bigram selector in one captured graph.
    ///
    /// # Safety
    /// Same device-pointer contracts as `draft`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draft_tree(
        &mut self,
        slot: usize,
        base_pos: usize,
        last_token: u32,
        target_embedding: DevicePtr,
        target_lm_head: &LinearWeights,
        stream: &Stream,
        tree_temp: f32,
    ) -> Result<([u32; 16], [i32; 16])> {
        unsafe {
            self.propose_mode(
                slot,
                base_pos,
                last_token,
                target_embedding,
                target_lm_head,
                stream,
                ProposalSampling::default(),
                Some(tree_temp),
            )?
        };
        const IDS_BYTES: usize = size_of::<[u32; 16]>();
        const { assert!(offset_of!(Buffers, tree_parents) == offset_of!(Buffers, tree_ids) + IDS_BYTES) };
        let mut raw_tree = [0u8; IDS_BYTES + size_of::<[i32; 16]>()];
        self.buffers
            .subregion(offset_of!(Buffers, tree_ids), raw_tree.len())?
            .read_to_host_on_stream(&mut raw_tree, stream)?;
        let (raw_ids, raw_parents) = raw_tree.split_at(IDS_BYTES);
        let mut ids = [0u32; 16];
        let mut parents = [0i32; 16];
        for i in 0..16 {
            ids[i] = u32::from_le_bytes(raw_ids[i * 4..(i + 1) * 4].try_into().unwrap());
            parents[i] = i32::from_le_bytes(raw_parents[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        Ok((ids, parents))
    }

    /// Launches the fused DFlash2 draft + SAM branch merge + DFS + target `TreeVerifyMeta`
    /// graph and queues an asynchronous 128-byte D2H readout of `(dfs_tokens, dfs_parents)`
    /// with ZERO host synchronization, so target `pre_ple` (Layers 0..ple_split) can launch
    /// immediately on the same stream.
    ///
    /// Call [`Self::wait_tree_verify_nodes`] after launching target `pre_ple` to retrieve
    /// `(dfs_tokens, dfs_parents)` for host PLE gathering while Layer 0..1 run on GPU.
    ///
    /// # Safety
    /// All target device pointers must remain live on `stream` through the target verify step.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn propose_tree_verify_async(
        &mut self,
        slot: usize,
        params: DflashTreeParams,
        target_embedding: DevicePtr,
        target_lm_head: &LinearWeights,
        target_token_ids: DevicePtr,
        target_decode_pos: DevicePtr,
        target_tree_meta: DevicePtr,
        target_sample_seed: DevicePtr,
        stream: &Stream,
        tree_temp: f32,
    ) -> Result<()> {
        let cache = self.slot(slot)?;
        self.check_context((params.pos as usize).saturating_add(1))?;
        if params.anchor as usize >= VOCAB {
            return Err(EngineError::InvalidTokenId {
                token: params.anchor,
                vocab_size: VOCAB as u32,
            });
        }
        if (target_lm_head.in_features, target_lm_head.out_features) != (HIDDEN, VOCAB) {
            return Err(EngineError::InvalidWeight {
                name: "target lm_head".into(),
                detail: format!("DFlash2 requires [{VOCAB}, {HIDDEN}]"),
            });
        }
        self.graphs.bind_target(target_embedding, target_lm_head);
        self.graphs.bind_fused_tree(
            target_token_ids,
            target_decode_pos,
            target_tree_meta,
            target_sample_seed,
            tree_temp,
        );
        if target_lm_head.format != WeightFormat::Bf16
            && self
                .quant_head
                .as_ref()
                .is_none_or(|b| b.format() != target_lm_head.format)
        {
            self.quant_head = Some(backend_for(target_lm_head.format));
        }
        let tparams = buf!(self, tree_params);
        unsafe {
            self.ops.dflash_set_tree_params(stream, tparams, params)?;
        }
        if slot == 0 {
            let next = self.graphs.proposal[3].execute(stream, || unsafe {
                self.record_draft_tree_verify(
                    stream,
                    cache,
                    tparams,
                    target_embedding,
                    target_lm_head,
                    target_token_ids,
                    target_decode_pos,
                    target_tree_meta,
                    target_sample_seed,
                    tree_temp,
                )
            })?;
            if let Some(state) = next {
                self.graphs.proposal[3] = state;
            }
        } else {
            unsafe {
                self.record_draft_tree_verify(
                    stream,
                    cache,
                    tparams,
                    target_embedding,
                    target_lm_head,
                    target_token_ids,
                    target_decode_pos,
                    target_tree_meta,
                    target_sample_seed,
                    tree_temp,
                )?;
            }
        }
        const IDS_BYTES: usize = size_of::<[u32; 16]>();
        const { assert!(offset_of!(Buffers, tree_parents) == offset_of!(Buffers, tree_ids) + IDS_BYTES) };
        let src_tree = self.buffers.subregion(
            offset_of!(Buffers, tree_ids),
            IDS_BYTES + size_of::<[i32; 16]>(),
        )?;
        // SAFETY: `tree_host_pinned` is page-locked and only read after `tree_ready` completes.
        unsafe {
            self.tree_host_pinned
                .copy_from_region_async(&src_tree, src_tree.bytes(), stream)?;
        }
        self.tree_ready.record(stream)?;
        Ok(())
    }

    /// Waits on the lightweight DFlash2 tree readout event (while target Layer 0..1 run on GPU)
    /// and decodes the DFS-ordered `(tokens, parents)` from pinned host RAM.
    pub fn wait_tree_verify_nodes(&self) -> Result<([u32; 16], [i32; 16])> {
        self.tree_ready.synchronize()?;
        const IDS_BYTES: usize = size_of::<[u32; 16]>();
        let mut raw_tree = [0u8; IDS_BYTES + size_of::<[i32; 16]>()];
        // SAFETY: `tree_ready` completed so no GPU copy writes `tree_host_pinned`.
        unsafe {
            self.tree_host_pinned.read_host_mapped(&mut raw_tree)?;
        }
        let (raw_ids, raw_parents) = raw_tree.split_at(IDS_BYTES);
        let mut ids = [0u32; 16];
        let mut parents = [0i32; 16];
        for i in 0..16 {
            ids[i] = u32::from_le_bytes(raw_ids[i * 4..(i + 1) * 4].try_into().unwrap());
            parents[i] = i32::from_le_bytes(raw_parents[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        Ok((ids, parents))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn record_draft_tree_verify(
        &self,
        stream: &Stream,
        cache: DevicePtr,
        tparams: DevicePtr,
        target_embedding: DevicePtr,
        target_lm_head: &LinearWeights,
        target_token_ids: DevicePtr,
        target_decode_pos: DevicePtr,
        target_tree_meta: DevicePtr,
        target_sample_seed: DevicePtr,
        tree_temp: f32,
    ) -> Result<()> {
        let position: DflashScalar = tparams.into();
        let anchor: DflashScalar = tparams.offset(4).into();
        let x = buf!(self, residual);
        let n = buf!(self, normed);
        let w = &self.weights.layout;
        unsafe {
            self.ops.dflash_embed(stream, anchor, target_embedding, x)?;
            for (index, layer) in w.layers.iter().enumerate() {
                self.norm(stream, layer.input_norm, x, n, BLOCK)?;
                let keys = cache.offset(index * 2 * KV_PLANE);
                self.attention(stream, layer, keys, position)?;
                self.norm(stream, layer.post_norm, x, n, BLOCK)?;
                self.mlp(stream, layer)?;
            }
            self.norm(stream, w.norm, x, n, BLOCK)?;
            let masked = n.offset(HIDDEN * 2);
            self.project(
                stream,
                w.selector,
                HIDDEN,
                RANK,
                masked,
                buf!(self, selector),
                DRAFT,
            )?;
            let backend: &dyn LinearBackend = if target_lm_head.format == WeightFormat::Bf16 {
                &self.bf16
            } else {
                self.quant_head
                    .as_deref()
                    .expect("initialized target head backend")
            };
            let draft_vocab = if target_lm_head.out_features > 131_072
                && target_lm_head.tensor_scale == target_lm_head.tensor_scale_hi
            {
                DRAFT_VOCAB_SHORTLIST
            } else {
                target_lm_head.out_features
            };
            let draft_head = LinearWeights {
                out_features: draft_vocab,
                ..*target_lm_head
            };
            backend.forward(stream, &draft_head, masked, buf!(self, logits), DRAFT)?;
            self.ops.dflash_top16(
                stream,
                buf!(self, logits),
                buf!(self, top_ids),
                buf!(self, top_values),
                draft_vocab as u32,
                buf!(self, tile_ids),
                buf!(self, tile_values),
            )?;
            self.ops.dflash_select_tree_verify(
                stream,
                tparams,
                buf!(self, top_ids),
                buf!(self, top_values),
                buf!(self, selector),
                self.weights.predecessor(),
                self.weights.successor(),
                buf!(self, tree_ids),
                buf!(self, tree_parents),
                target_token_ids,
                target_decode_pos,
                target_tree_meta,
                target_sample_seed,
                tree_temp,
            )?;
        }
        Ok(())
    }

    unsafe fn commit_chunk(
        &self,
        stream: &Stream,
        cache: DevicePtr,
        taps: DevicePtr,
        count: usize,
        pos: DflashScalar,
    ) -> Result<()> {
        let w = &self.weights.layout;
        let ctx = buf!(self, ctx);
        let kv = buf!(self, kv);
        unsafe {
            self.project(stream, w.fc, HIDDEN * TAPS.len(), HIDDEN, taps, ctx, count)?;
            self.norm(stream, w.hidden_norm, ctx, ctx, count)?;
            for (index, layer) in w.layers.iter().enumerate() {
                let keys = cache.offset(index * 2 * KV_PLANE);
                self.project(stream, layer.kv, HIDDEN, 2 * KV, ctx, kv, count)?;
                self.ops.dflash_ctx_store(
                    stream,
                    kv,
                    self.weights.at(layer.k_norm),
                    keys,
                    keys.offset(KV_PLANE),
                    count as u32,
                    pos,
                )?;
            }
        }
        Ok(())
    }

    /// Propose seven successors to the anchor at `base_pos`. Positions strictly
    /// before the anchor must already be committed to this slot.
    ///
    /// # Safety
    /// The target embedding must be a BF16 [vocab, hidden] table. The LM head
    /// must own valid device-resident weights for its declared format. Both
    /// must remain live for the call. Use the same ordered stream as context commit.
    pub unsafe fn draft(
        &mut self,
        slot: usize,
        base_pos: usize,
        last_token: u32,
        target_embedding: DevicePtr,
        target_lm_head: &LinearWeights,
        stream: &Stream,
    ) -> Result<Vec<u32>> {
        unsafe {
            self.propose(
                slot,
                base_pos,
                last_token,
                target_embedding,
                target_lm_head,
                stream,
                ProposalSampling::default(),
            )?
        };
        let ids = self
            .buffers
            .subregion(offset_of!(Buffers, block_ids) + 4, DRAFT * 4)?;
        let mut bytes = [0u8; DRAFT * 4];
        ids.read_to_host_on_stream(&mut bytes, stream)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    /// Reads only the realized conditional distribution at each visited selector node.
    /// Uses the same device-pointer contracts and ordered stream as `draft`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draft_sparse(
        &mut self,
        slot: usize,
        base_pos: usize,
        last_token: u32,
        target_embedding: DevicePtr,
        target_lm_head: &LinearWeights,
        stream: &Stream,
        sampling: ProposalSampling,
    ) -> Result<Vec<SparseProposal>> {
        if !sampling.temperature.is_finite() || sampling.temperature <= 0.0 {
            return Err(ModelError::InvalidConfig(
                "DFlash stochastic proposals require positive finite temperature".into(),
            )
            .into());
        }
        unsafe {
            self.propose(
                slot,
                base_pos,
                last_token,
                target_embedding,
                target_lm_head,
                stream,
                sampling,
            )?
        };
        const BYTES: usize = DRAFT * size_of::<SparseProposal>();
        const _: () = assert!(size_of::<SparseProposal>() == 132);
        let mut rows = vec![
            SparseProposal {
                token: 0,
                ids: [0; 16],
                probs: [0.0; 16]
            };
            DRAFT
        ];
        // SAFETY: repr(C) of u32 and f32 fields with no padding. Every bit pattern is valid.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast::<u8>(), BYTES) };
        // The selector reuses the tile ID scratch after top-16 merge has finished.
        self.buffers
            .subregion(offset_of!(Buffers, tile_ids), BYTES)?
            .read_to_host_on_stream(bytes, stream)?;
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn propose(
        &mut self,
        slot: usize,
        base_pos: usize,
        last_token: u32,
        target_embedding: DevicePtr,
        target_lm_head: &LinearWeights,
        stream: &Stream,
        sampling: ProposalSampling,
    ) -> Result<()> {
        unsafe {
            self.propose_mode(
                slot,
                base_pos,
                last_token,
                target_embedding,
                target_lm_head,
                stream,
                sampling,
                None,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn propose_mode(
        &mut self,
        slot: usize,
        base_pos: usize,
        last_token: u32,
        target_embedding: DevicePtr,
        target_lm_head: &LinearWeights,
        stream: &Stream,
        sampling: ProposalSampling,
        tree_temp: Option<f32>,
    ) -> Result<()> {
        let cache = self.slot(slot)?;
        self.check_context(base_pos.saturating_add(1))?;
        if last_token as usize >= VOCAB {
            return Err(EngineError::InvalidTokenId {
                token: last_token,
                vocab_size: VOCAB as u32,
            });
        }
        if (target_lm_head.in_features, target_lm_head.out_features) != (HIDDEN, VOCAB) {
            return Err(EngineError::InvalidWeight {
                name: "target lm_head".into(),
                detail: format!("DFlash2 requires [{VOCAB}, {HIDDEN}]"),
            });
        }
        self.graphs.bind_target(target_embedding, target_lm_head);
        if target_lm_head.format != WeightFormat::Bf16
            && self
                .quant_head
                .as_ref()
                .is_none_or(|b| b.format() != target_lm_head.format)
        {
            self.quant_head = Some(backend_for(target_lm_head.format));
        }
        let params = buf!(self, graph_params);
        let sampled = tree_temp.is_none() && sampling.temperature > 0.0;
        let graph_idx = if tree_temp.is_some() {
            2usize
        } else {
            usize::from(sampled)
        };
        if sampled {
            unsafe {
                self.ops.dflash_proposal_params(
                    stream,
                    params,
                    base_pos as u32,
                    last_token,
                    sampling.temperature,
                    sampling.seed,
                    sampling.draws,
                )?;
            }
        } else if slot == 0 {
            unsafe {
                self.ops
                    .dflash_set_params(stream, params, base_pos as u32, last_token)?;
            }
        }
        if slot == 0 {
            let next = self.graphs.proposal[graph_idx].execute(stream, || unsafe {
                self.record_draft(
                    stream,
                    cache,
                    params.into(),
                    params.offset(4).into(),
                    target_embedding,
                    target_lm_head,
                    sampled,
                    tree_temp,
                )
            })?;
            if let Some(state) = next {
                self.graphs.proposal[graph_idx] = state;
            }
        } else {
            unsafe {
                self.record_draft(
                    stream,
                    cache,
                    (base_pos as u32).into(),
                    last_token.into(),
                    target_embedding,
                    target_lm_head,
                    sampled,
                    tree_temp,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn record_draft(
        &self,
        stream: &Stream,
        cache: DevicePtr,
        position: DflashScalar,
        anchor: DflashScalar,
        target_embedding: DevicePtr,
        target_lm_head: &LinearWeights,
        sampled: bool,
        tree_temp: Option<f32>,
    ) -> Result<()> {
        let x = buf!(self, residual);
        let n = buf!(self, normed);
        let w = &self.weights.layout;
        unsafe {
            self.ops.dflash_embed(stream, anchor, target_embedding, x)?;
            for (index, layer) in w.layers.iter().enumerate() {
                self.norm(stream, layer.input_norm, x, n, BLOCK)?;
                let keys = cache.offset(index * 2 * KV_PLANE);
                self.attention(stream, layer, keys, position)?;
                self.norm(stream, layer.post_norm, x, n, BLOCK)?;
                self.mlp(stream, layer)?;
            }
            self.norm(stream, w.norm, x, n, BLOCK)?;
            let masked = n.offset(HIDDEN * 2);
            self.project(
                stream,
                w.selector,
                HIDDEN,
                RANK,
                masked,
                buf!(self, selector),
                DRAFT,
            )?;
            let backend: &dyn LinearBackend = if target_lm_head.format == WeightFormat::Bf16 {
                &self.bf16
            } else {
                self.quant_head
                    .as_deref()
                    .expect("initialized target head backend")
            };
            let draft_vocab = if target_lm_head.out_features > 131_072
                && target_lm_head.tensor_scale == target_lm_head.tensor_scale_hi
            {
                DRAFT_VOCAB_SHORTLIST
            } else {
                target_lm_head.out_features
            };
            let draft_head = LinearWeights {
                out_features: draft_vocab,
                ..*target_lm_head
            };
            backend.forward(stream, &draft_head, masked, buf!(self, logits), DRAFT)?;
            self.ops.dflash_top16(
                stream,
                buf!(self, logits),
                buf!(self, top_ids),
                buf!(self, top_values),
                draft_vocab as u32,
                buf!(self, tile_ids),
                buf!(self, tile_values),
            )?;
            if let Some(t_temp) = tree_temp {
                self.ops.dflash_select_tree(
                    stream,
                    anchor,
                    buf!(self, top_ids),
                    buf!(self, top_values),
                    buf!(self, selector),
                    self.weights.predecessor(),
                    self.weights.successor(),
                    buf!(self, tree_ids),
                    buf!(self, tree_parents),
                    t_temp,
                )?;
            } else {
                self.ops.dflash_select_path(
                    stream,
                    anchor,
                    buf!(self, top_ids),
                    buf!(self, top_values),
                    buf!(self, selector),
                    self.weights.predecessor(),
                    self.weights.successor(),
                    buf!(self, block_ids),
                    sampled.then(|| (buf!(self, graph_params), buf!(self, tile_ids))),
                )?;
            }
        }
        Ok(())
    }

    unsafe fn attention(
        &self,
        stream: &Stream,
        layer: &weights::Layer,
        keys: DevicePtr,
        pos: DflashScalar,
    ) -> Result<()> {
        let qkv = buf!(self, qkv);
        unsafe {
            self.conv_input(stream, &layer.attention_conv)?;
            self.project(
                stream,
                layer.qkv,
                HIDDEN,
                HIDDEN + 2 * KV,
                buf!(self, conv),
                qkv,
                BLOCK,
            )?;
            self.ops.dflash_qk_rope(
                stream,
                qkv,
                self.weights.at(layer.q_norm),
                self.weights.at(layer.k_norm),
                pos,
            )?;
            self.ops.dflash_attn(
                stream,
                qkv,
                keys,
                keys.offset(KV_PLANE),
                buf!(self, logits),
                buf!(self, attn),
                pos,
            )?;
            self.project(
                stream,
                layer.output,
                HIDDEN,
                HIDDEN,
                buf!(self, attn),
                buf!(self, projected),
                BLOCK,
            )?;
            self.conv_residual(stream, &layer.attention_conv)
        }
    }

    unsafe fn mlp(&self, stream: &Stream, layer: &weights::Layer) -> Result<()> {
        unsafe {
            self.conv_input(stream, &layer.mlp_conv)?;
            self.project(
                stream,
                layer.gate_up,
                HIDDEN,
                2 * INTER,
                buf!(self, conv),
                buf!(self, gate_up),
                BLOCK,
            )?;
            self.ops.swiglu(
                stream,
                buf!(self, gate_up),
                buf!(self, activated),
                BLOCK as u32,
                INTER as u32,
            )?;
            self.project(
                stream,
                layer.down,
                INTER,
                HIDDEN,
                buf!(self, activated),
                buf!(self, projected),
                BLOCK,
            )?;
            self.conv_residual(stream, &layer.mlp_conv)
        }
    }

    unsafe fn conv_input(&self, stream: &Stream, conv: &weights::Conv) -> Result<()> {
        unsafe {
            self.project(
                stream,
                conv.projection,
                HIDDEN,
                512,
                buf!(self, normed),
                buf!(self, coeffs),
                BLOCK,
            )?;
            self.ops.dflash_conv(
                stream,
                buf!(self, normed),
                buf!(self, coeffs),
                self.weights.at(conv.base),
                buf!(self, conv),
                0,
            )?;
        }
        Ok(())
    }

    unsafe fn conv_residual(&self, stream: &Stream, conv: &weights::Conv) -> Result<()> {
        unsafe {
            self.ops.dflash_conv(
                stream,
                buf!(self, projected),
                buf!(self, coeffs),
                self.weights.at(conv.base),
                buf!(self, conv),
                1,
            )?;
            self.ops.add_inplace(
                stream,
                buf!(self, residual),
                buf!(self, conv),
                (BLOCK * HIDDEN) as u32,
            )?;
        }
        Ok(())
    }
}
