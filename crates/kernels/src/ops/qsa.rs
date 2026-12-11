//! Qwen Sparse Attention (QSA) kernel launchers (M0 + M2 split-K FlashDecoding
//! and device-pointer position support for CUDA Graphs).

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::{KernelOps, reduction_block};
use crate::error::Result;

/// Per-layer quantized KV tree commit descriptor passed by value via `__grid_constant__`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QsaCommitQuantLayer {
    pub k_in: u64,
    pub v_in: u64,
    pub idx_k_in: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub k_scales: u64,
    pub v_scales: u64,
    pub idx_k_cache: u64,
    pub cold_k_cache: u64,
    pub cold_v_cache: u64,
    pub cold_k_scales: u64,
    pub cold_v_scales: u64,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub idx_dim: u32,
    pub kv_mode: u32,
    pub hot_vram_tokens: u32,
    pub pad0: u32,
}
const _: () = assert!(size_of::<QsaCommitQuantLayer>() == 120);

/// Per-layer official QSA compressed indexer tree commit descriptor passed via `__grid_constant__`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QsaCompressIdxLayer {
    pub idx_k_in: u64,
    pub idx_k_tail: u64,
    pub idx_k_norm: u64,
    pub idx_k_cache: u64,
    pub idx_dim: u32,
    pub rope_dim: u32,
    pub block_size: u32,
    pub reserved: u32,
}
const _: () = assert!(size_of::<QsaCompressIdxLayer>() == 48);

pub struct HeadNormRopeArgs {
    pub x: DevicePtr,
    pub weight: DevicePtr,
    pub pos_ptr: Option<DevicePtr>,
    pub tokens: u32,
    pub start_pos: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub eps: f32,
    pub rope_theta: f32,
}

pub struct KvAppendArgs {
    pub k_in: DevicePtr,
    pub v_in: DevicePtr,
    pub idx_k_in: DevicePtr,
    pub k_cache: DevicePtr,
    pub v_cache: DevicePtr,
    pub idx_k_cache: DevicePtr,
    pub cold_k_cache: Option<DevicePtr>,
    pub cold_v_cache: Option<DevicePtr>,
    pub hot_vram_tokens: u32,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub tokens: u32,
    pub start_pos: u32,
    pub kv_dim: u32,
    pub idx_dim: u32,
}

pub struct KvAppendQuantArgs {
    pub k_in: DevicePtr,
    pub v_in: DevicePtr,
    pub idx_k_in: DevicePtr,
    pub k_cache: DevicePtr,
    pub v_cache: DevicePtr,
    pub k_scales: DevicePtr,
    pub v_scales: DevicePtr,
    pub idx_k_cache: DevicePtr,
    pub cold_k_cache: Option<DevicePtr>,
    pub cold_v_cache: Option<DevicePtr>,
    pub cold_k_scales: Option<DevicePtr>,
    pub cold_v_scales: Option<DevicePtr>,
    pub hot_vram_tokens: u32,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub tokens: u32,
    pub start_pos: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub idx_dim: u32,
    /// `1` = FP8 E4M3fn, `2` = NVFP4 E2M1 + per-16 FP8 scale.
    pub kv_mode: u32,
}

pub struct QsaIndexArgs {
    pub idx_q: DevicePtr,
    pub idx_k_cache: DevicePtr,
    pub idx_head_weights: DevicePtr,
    pub block_scores: DevicePtr,
    pub selected_blocks: DevicePtr,
    pub selected_counts: DevicePtr,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub tokens: u32,
    pub start_pos: u32,
    pub idx_heads: u32,
    pub idx_head_dim: u32,
    pub block_size: u32,
    /// Stride between token rows in `block_scores` (must be >= active blocks).
    pub scores_stride: u32,
    /// Grid blocks along the block dimension (grid-stride covers all active blocks).
    pub grid_blocks: u32,
    pub topk_blocks: u32,
}

pub struct QsaIndexOfficialArgs {
    pub idx_q: DevicePtr,
    pub idx_k_cache: DevicePtr,
    pub idx_k_norm: DevicePtr,
    pub block_scores: DevicePtr,
    pub selected_blocks: DevicePtr,
    pub selected_counts: DevicePtr,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub tokens: u32,
    pub start_pos: u32,
    pub idx_heads: u32,
    pub idx_head_dim: u32,
    pub rope_dim: u32,
    pub block_size: u32,
    pub scores_stride: u32,
    pub grid_blocks: u32,
    pub topk_blocks: u32,
    pub eps: f32,
    pub rope_theta: f32,
}

pub struct QsaCompressIdxArgs {
    pub idx_k_in: DevicePtr,
    pub idx_k_tail: DevicePtr,
    pub idx_k_norm: DevicePtr,
    pub idx_k_cache: DevicePtr,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub tokens: u32,
    pub start_pos: u32,
    pub idx_dim: u32,
    pub rope_dim: u32,
    pub block_size: u32,
    pub eps: f32,
    pub rope_theta: f32,
}

pub struct QsaIndexCompressedArgs {
    pub idx_q: DevicePtr,
    pub idx_k_cache: DevicePtr,
    pub block_scores: DevicePtr,
    pub selected_blocks: DevicePtr,
    pub selected_counts: DevicePtr,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub tokens: u32,
    pub start_pos: u32,
    pub idx_heads: u32,
    pub idx_head_dim: u32,
    pub block_size: u32,
    pub scores_stride: u32,
    pub grid_blocks: u32,
    pub topk_blocks: u32,
    pub long_prefill: bool,
}

pub struct QsaStageKvArgs {
    pub src_k: DevicePtr,
    pub src_v: DevicePtr,
    pub src_k_scales: Option<DevicePtr>,
    pub src_v_scales: Option<DevicePtr>,
    pub cold_src_k: Option<DevicePtr>,
    pub cold_src_v: Option<DevicePtr>,
    pub cold_src_k_scales: Option<DevicePtr>,
    pub cold_src_v_scales: Option<DevicePtr>,
    pub hot_vram_tokens: u32,
    pub dst_k: DevicePtr,
    pub dst_v: DevicePtr,
    pub dst_k_scales: Option<DevicePtr>,
    pub dst_v_scales: Option<DevicePtr>,
    pub sel_blocks: DevicePtr,
    pub sel_counts: DevicePtr,
    pub hash_key: DevicePtr,
    pub hash_val: DevicePtr,
    pub unique_blocks: DevicePtr,
    pub staged_sel_blocks: DevicePtr,
    pub stage_count: DevicePtr,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub start_pos: u32,
    pub rows: u32,
    pub sel_stride: u32,
    pub hash_mask: u32,
    pub prefix_only: bool,
    pub block_size: u32,
    pub kv_row_bytes: u32,
    pub scale_row_bytes: u32,
    pub max_unique_blocks: u32,
}

impl QsaStageKvArgs {
    pub const fn block_map_bytes(max_unique_blocks: usize) -> usize {
        48 + max_unique_blocks * size_of::<u32>()
    }
}

pub struct QsaSparseAttnArgs {
    pub q: DevicePtr,
    pub k_cache: DevicePtr,
    pub v_cache: DevicePtr,
    pub k_scales: Option<DevicePtr>,
    pub v_scales: Option<DevicePtr>,
    pub selected_blocks: DevicePtr,
    pub selected_counts: DevicePtr,
    pub out: DevicePtr,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub stage_orig_blocks: Option<DevicePtr>,
    pub tokens: u32,
    pub start_pos: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub topk_blocks: u32,
    pub kv_mode: u32,
}

pub struct QsaFlashDecodeArgs {
    pub q: DevicePtr,
    pub k_cache: DevicePtr,
    pub v_cache: DevicePtr,
    pub k_scales: Option<DevicePtr>,
    pub v_scales: Option<DevicePtr>,
    pub selected_blocks: DevicePtr,
    pub selected_counts: DevicePtr,
    pub partial_m: DevicePtr,
    pub partial_l: DevicePtr,
    pub partial_o: DevicePtr,
    pub out: DevicePtr,
    pub pos_ptr: Option<DevicePtr>,
    pub block_table: Option<DevicePtr>,
    pub stage_orig_blocks: Option<DevicePtr>,
    pub start_pos: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub num_splits: u32,
    pub kv_mode: u32,
    pub rows: u32,
    pub selected_stride: u32,
}

impl KernelOps {
    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn head_rmsnorm_rope(&self, stream: &Stream, args: HeadNormRopeArgs) -> Result<()> {
        let func = self.qsa.function(c"ion_head_rmsnorm_rope")?;
        let block = reduction_block(args.head_dim);
        let smem = (args.head_dim + block) * size_of::<f32>() as u32;
        let (mut x, mut weight, mut pos_ptr) =
            (args.x.0, args.weight.0, args.pos_ptr.map_or(0u64, |p| p.0));
        let (
            mut tokens,
            mut start_pos,
            mut heads,
            mut head_dim,
            mut rope_dim,
            mut eps,
            mut rope_theta,
        ) = (
            args.tokens,
            args.start_pos,
            args.heads,
            args.head_dim,
            args.rope_dim,
            args.eps,
            args.rope_theta,
        );
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut weight).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut rope_dim).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut rope_theta).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [tokens, heads, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Tree-depth RoPE variant (`pos = start_pos + node_depths[t]`).
    ///
    /// # Safety
    /// Same requirements as `head_rmsnorm_rope`; `node_depths` holds `tokens` u32 depths.
    pub unsafe fn head_rmsnorm_rope_tree(
        &self,
        stream: &Stream,
        args: HeadNormRopeArgs,
        node_depths: DevicePtr,
    ) -> Result<()> {
        let func = self.qsa.function(c"ion_head_rmsnorm_rope_tree")?;
        let block = reduction_block(args.head_dim);
        let smem = (args.head_dim + block) * size_of::<f32>() as u32;
        let (mut x, mut weight, mut pos_ptr, mut depths) = (
            args.x.0,
            args.weight.0,
            args.pos_ptr.map_or(0u64, |p| p.0),
            node_depths.0,
        );
        let (
            mut tokens,
            mut start_pos,
            mut heads,
            mut head_dim,
            mut rope_dim,
            mut eps,
            mut rope_theta,
        ) = (
            args.tokens,
            args.start_pos,
            args.heads,
            args.head_dim,
            args.rope_dim,
            args.eps,
            args.rope_theta,
        );
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut weight).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut depths).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut rope_dim).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut rope_theta).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [tokens, heads, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and sized for `start_pos + tokens` until `stream` finishes.
    pub unsafe fn kv_cache_append(&self, stream: &Stream, args: KvAppendArgs) -> Result<()> {
        let func = self.qsa.function(c"ion_kv_cache_append")?;
        let total = (args.tokens * args.kv_dim).max(args.tokens * args.idx_dim);
        let (mut k_in, mut v_in, mut idx_k_in, mut k_cache, mut v_cache, mut idx_k_cache) = (
            args.k_in.0,
            args.v_in.0,
            args.idx_k_in.0,
            args.k_cache.0,
            args.v_cache.0,
            args.idx_k_cache.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut tokens, mut start_pos, mut kv_dim, mut idx_dim) =
            (args.tokens, args.start_pos, args.kv_dim, args.idx_dim);
        let (mut cold_k, mut cold_v, mut hot_vram_tokens) = (
            args.cold_k_cache.map_or(0u64, |p| p.0),
            args.cold_v_cache.map_or(0u64, |p| p.0),
            args.hot_vram_tokens,
        );
        let mut params = [
            (&raw mut k_in).cast::<c_void>(),
            (&raw mut v_in).cast::<c_void>(),
            (&raw mut idx_k_in).cast::<c_void>(),
            (&raw mut k_cache).cast::<c_void>(),
            (&raw mut v_cache).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut kv_dim).cast::<c_void>(),
            (&raw mut idx_dim).cast::<c_void>(),
            (&raw mut cold_k).cast::<c_void>(),
            (&raw mut cold_v).cast::<c_void>(),
            (&raw mut hot_vram_tokens).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(256), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Quantized KV cache append for FP8 (`kv_mode=1`) and NVFP4 (`kv_mode=2`).
    ///
    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn kv_cache_append_quant(
        &self,
        stream: &Stream,
        args: KvAppendQuantArgs,
    ) -> Result<()> {
        let func = self.qsa.function(c"ion_kv_cache_append_quant")?;
        let block = reduction_block(args.head_dim);
        let smem = (2 * args.head_dim + block) * size_of::<f32>() as u32;
        let (
            mut k_in,
            mut v_in,
            mut idx_k_in,
            mut k_cache,
            mut v_cache,
            mut k_scales,
            mut v_scales,
            mut idx_k_cache,
        ) = (
            args.k_in.0,
            args.v_in.0,
            args.idx_k_in.0,
            args.k_cache.0,
            args.v_cache.0,
            args.k_scales.0,
            args.v_scales.0,
            args.idx_k_cache.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut tokens, mut start_pos, mut kv_heads, mut head_dim, mut idx_dim, mut kv_mode) = (
            args.tokens,
            args.start_pos,
            args.kv_heads,
            args.head_dim,
            args.idx_dim,
            args.kv_mode,
        );
        let (mut cold_k, mut cold_v, mut cold_ks, mut cold_vs, mut hot_vram_tokens) = (
            args.cold_k_cache.map_or(0u64, |p| p.0),
            args.cold_v_cache.map_or(0u64, |p| p.0),
            args.cold_k_scales.map_or(0u64, |p| p.0),
            args.cold_v_scales.map_or(0u64, |p| p.0),
            args.hot_vram_tokens,
        );
        let mut params = [
            (&raw mut k_in).cast::<c_void>(),
            (&raw mut v_in).cast::<c_void>(),
            (&raw mut idx_k_in).cast::<c_void>(),
            (&raw mut k_cache).cast::<c_void>(),
            (&raw mut v_cache).cast::<c_void>(),
            (&raw mut k_scales).cast::<c_void>(),
            (&raw mut v_scales).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut kv_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut idx_dim).cast::<c_void>(),
            (&raw mut kv_mode).cast::<c_void>(),
            (&raw mut cold_k).cast::<c_void>(),
            (&raw mut cold_v).cast::<c_void>(),
            (&raw mut cold_ks).cast::<c_void>(),
            (&raw mut cold_vs).cast::<c_void>(),
            (&raw mut hot_vram_tokens).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [tokens, kv_heads, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn qsa_index_topk(&self, stream: &Stream, args: QsaIndexArgs) -> Result<()> {
        let score_fn = self.qsa.function(c"ion_qsa_block_scores")?;
        let select_fn = self.qsa.function(c"ion_qsa_select_topk")?;

        let (mut idx_q, mut idx_k_cache, mut idx_w, mut block_scores) = (
            args.idx_q.0,
            args.idx_k_cache.0,
            args.idx_head_weights.0,
            args.block_scores.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut tokens, mut start_pos, mut idx_heads, mut idx_head_dim) = (
            args.tokens,
            args.start_pos,
            args.idx_heads,
            args.idx_head_dim,
        );
        let (mut block_size, mut scores_stride) = (args.block_size, args.scores_stride);

        let mut score_params = [
            (&raw mut idx_q).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut idx_w).cast::<c_void>(),
            (&raw mut block_scores).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut idx_heads).cast::<c_void>(),
            (&raw mut idx_head_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut scores_stride).cast::<c_void>(),
        ];
        let score_cfg = LaunchConfig {
            grid: [args.grid_blocks.max(1), tokens, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { score_fn.launch(stream, score_cfg, &mut score_params)? };

        let (mut sel_blocks, mut sel_counts, mut topk_blocks) = (
            args.selected_blocks.0,
            args.selected_counts.0,
            args.topk_blocks,
        );
        let mut select_params = [
            (&raw mut block_scores).cast::<c_void>(),
            (&raw mut sel_blocks).cast::<c_void>(),
            (&raw mut sel_counts).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut scores_stride).cast::<c_void>(),
            (&raw mut topk_blocks).cast::<c_void>(),
        ];
        let select_cfg = LaunchConfig {
            grid: [tokens, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { select_fn.launch(stream, select_cfg, &mut select_params)? };
        Ok(())
    }

    /// Official Qwen4 compressed-key indexer scoring (`mean -> k_layernorm -> group-start RoPE`)
    /// and complete-group top-k + outside-budget tail selection (F18).
    ///
    /// # Safety
    /// All device pointers in `args` must remain live and properly sized (`selected_blocks`
    /// row stride must be `topk_blocks + 1`) until `stream` finishes.
    pub unsafe fn qsa_index_topk_official(
        &self,
        stream: &Stream,
        args: QsaIndexOfficialArgs,
    ) -> Result<()> {
        let score_fn = self.qsa.function(c"ion_qsa_block_scores_official")?;
        let select_fn = self.qsa.function(c"ion_qsa_select_topk_official")?;

        let block = reduction_block(args.idx_head_dim);
        let smem = (args.idx_head_dim + block) * size_of::<f32>() as u32;
        let (mut idx_q, mut idx_k_cache, mut idx_k_norm, mut block_scores) = (
            args.idx_q.0,
            args.idx_k_cache.0,
            args.idx_k_norm.0,
            args.block_scores.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (
            mut tokens,
            mut start_pos,
            mut idx_heads,
            mut idx_head_dim,
            mut rope_dim,
            mut block_size,
            mut scores_stride,
            mut eps,
            mut rope_theta,
        ) = (
            args.tokens,
            args.start_pos,
            args.idx_heads,
            args.idx_head_dim,
            args.rope_dim,
            args.block_size,
            args.scores_stride,
            args.eps,
            args.rope_theta,
        );

        let mut score_params = [
            (&raw mut idx_q).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut idx_k_norm).cast::<c_void>(),
            (&raw mut block_scores).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut idx_heads).cast::<c_void>(),
            (&raw mut idx_head_dim).cast::<c_void>(),
            (&raw mut rope_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut scores_stride).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut rope_theta).cast::<c_void>(),
        ];
        let score_cfg = LaunchConfig {
            grid: [args.grid_blocks.max(1), tokens, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { score_fn.launch(stream, score_cfg, &mut score_params)? };

        let (mut sel_blocks, mut sel_counts, mut topk_blocks) = (
            args.selected_blocks.0,
            args.selected_counts.0,
            args.topk_blocks,
        );
        let mut select_params = [
            (&raw mut block_scores).cast::<c_void>(),
            (&raw mut sel_blocks).cast::<c_void>(),
            (&raw mut sel_counts).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut scores_stride).cast::<c_void>(),
            (&raw mut topk_blocks).cast::<c_void>(),
        ];
        let select_cfg = LaunchConfig {
            grid: [tokens, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { select_fn.launch(stream, select_cfg, &mut select_params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn qsa_sparse_attn(&self, stream: &Stream, args: QsaSparseAttnArgs) -> Result<()> {
        let use_nvfp4_prefill = args.tokens > 1
            && args.pos_ptr.is_none()
            && args.kv_mode == 2
            && args.k_scales.is_some()
            && args.v_scales.is_some()
            && (args.q_heads, args.kv_heads, args.head_dim, args.block_size) == (16, 2, 256, 4);
        let use_nvfp4_tc = use_nvfp4_prefill && args.tokens >= 64;
        let use_dense_tc = use_nvfp4_tc
            && args.stage_orig_blocks.is_none()
            && args.start_pos.saturating_add(args.tokens)
                <= args
                    .topk_blocks
                    .saturating_sub(1)
                    .saturating_mul(args.block_size);
        let (module, name, grid_x, grid_y, block, smem) = if use_dense_tc {
            (
                &self.qsa,
                c"ion_qsa_dense_attn_nvfp4_prefill_tc",
                args.tokens.div_ceil(8),
                2u32,
                128,
                0,
            )
        } else if use_nvfp4_tc {
            (
                &self.qsa_prefill,
                c"ion_qsa_sparse_attn_nvfp4_prefill_tc",
                args.tokens.div_ceil(2),
                2u32,
                128,
                0,
            )
        } else if use_nvfp4_prefill {
            (
                &self.qsa,
                c"ion_qsa_sparse_attn_nvfp4_prefill",
                args.tokens,
                args.q_heads,
                256,
                0,
            )
        } else {
            let block = reduction_block(args.head_dim);
            (
                &self.qsa,
                c"ion_qsa_sparse_attn",
                args.tokens,
                args.q_heads,
                block,
                (args.head_dim + block) * size_of::<f32>() as u32,
            )
        };
        let func = module.function(name)?;
        let (
            mut q,
            mut k_cache,
            mut v_cache,
            mut k_scales,
            mut v_scales,
            mut sel_blocks,
            mut sel_counts,
            mut out,
        ) = (
            args.q.0,
            args.k_cache.0,
            args.v_cache.0,
            args.k_scales.map_or(0u64, |p| p.0),
            args.v_scales.map_or(0u64, |p| p.0),
            args.selected_blocks.0,
            args.selected_counts.0,
            args.out.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let mut stage_orig_blocks = args.stage_orig_blocks.map_or(0u64, |p| p.0);
        let (
            mut tokens,
            mut start_pos,
            mut q_heads,
            mut kv_heads,
            mut head_dim,
            mut block_size,
            mut topk_blocks,
            mut kv_mode,
        ) = (
            args.tokens,
            args.start_pos,
            args.q_heads,
            args.kv_heads,
            args.head_dim,
            args.block_size,
            args.topk_blocks,
            args.kv_mode,
        );
        let mut params = [
            (&raw mut q).cast::<c_void>(),
            (&raw mut k_cache).cast::<c_void>(),
            (&raw mut v_cache).cast::<c_void>(),
            (&raw mut k_scales).cast::<c_void>(),
            (&raw mut v_scales).cast::<c_void>(),
            (&raw mut sel_blocks).cast::<c_void>(),
            (&raw mut sel_counts).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut stage_orig_blocks).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut q_heads).cast::<c_void>(),
            (&raw mut kv_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut topk_blocks).cast::<c_void>(),
            (&raw mut kv_mode).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [grid_x, grid_y, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Split-K FlashDecoding over selected blocks for single-token decode (M2 + M3 quantized KV).
    ///
    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn qsa_flash_decode(&self, stream: &Stream, args: QsaFlashDecodeArgs) -> Result<()> {
        let gqa8_nvfp4 = args.kv_mode == 2
            && args.k_scales.is_some()
            && args.v_scales.is_some()
            && (args.q_heads, args.kv_heads, args.head_dim, args.block_size) == (16, 2, 256, 4);
        let split_256 = args.head_dim == 256 && args.rows <= 8;
        let split_fn = self.qsa.function(if gqa8_nvfp4 {
            c"ion_qsa_flash_decode_split_256_nvfp4_gqa8"
        } else if split_256 {
            c"ion_qsa_flash_decode_split_256"
        } else {
            c"ion_qsa_flash_decode_split"
        })?;
        let combine_fn = self.qsa.function(c"ion_qsa_flash_decode_combine")?;
        let block = reduction_block(args.head_dim);
        let smem = (args.head_dim + block) * size_of::<f32>() as u32;

        let (
            mut q,
            mut k_cache,
            mut v_cache,
            mut k_scales,
            mut v_scales,
            mut sel_blocks,
            mut sel_counts,
            mut partial_m,
            mut partial_l,
            mut partial_o,
            mut out,
        ) = (
            args.q.0,
            args.k_cache.0,
            args.v_cache.0,
            args.k_scales.map_or(0u64, |p| p.0),
            args.v_scales.map_or(0u64, |p| p.0),
            args.selected_blocks.0,
            args.selected_counts.0,
            args.partial_m.0,
            args.partial_l.0,
            args.partial_o.0,
            args.out.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let mut stage_orig_blocks = args.stage_orig_blocks.map_or(0u64, |p| p.0);
        let (
            mut start_pos,
            mut q_heads,
            mut kv_heads,
            mut head_dim,
            mut block_size,
            mut num_splits,
            mut kv_mode,
        ) = (
            args.start_pos,
            args.q_heads,
            args.kv_heads,
            args.head_dim,
            args.block_size,
            args.num_splits.max(1),
            args.kv_mode,
        );

        let mut selected_stride = args.selected_stride;
        let mut split_params = [
            (&raw mut q).cast::<c_void>(),
            (&raw mut k_cache).cast::<c_void>(),
            (&raw mut v_cache).cast::<c_void>(),
            (&raw mut k_scales).cast::<c_void>(),
            (&raw mut v_scales).cast::<c_void>(),
            (&raw mut sel_blocks).cast::<c_void>(),
            (&raw mut sel_counts).cast::<c_void>(),
            (&raw mut partial_m).cast::<c_void>(),
            (&raw mut partial_l).cast::<c_void>(),
            (&raw mut partial_o).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut stage_orig_blocks).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut q_heads).cast::<c_void>(),
            (&raw mut kv_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut num_splits).cast::<c_void>(),
            (&raw mut kv_mode).cast::<c_void>(),
            (&raw mut selected_stride).cast::<c_void>(),
        ];
        let split_cfg = LaunchConfig {
            grid: [
                if gqa8_nvfp4 { kv_heads } else { q_heads },
                num_splits,
                args.rows,
            ],
            block: [if gqa8_nvfp4 { 256 } else { block }, 1, 1],
            shared_mem_bytes: if gqa8_nvfp4 || split_256 { 0 } else { smem },
        };
        unsafe { split_fn.launch(stream, split_cfg, &mut split_params)? };

        let mut combine_params = [
            (&raw mut partial_m).cast::<c_void>(),
            (&raw mut partial_l).cast::<c_void>(),
            (&raw mut partial_o).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut q_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut num_splits).cast::<c_void>(),
        ];
        let combine_cfg = LaunchConfig {
            grid: [q_heads, args.rows, 1],
            block: [block, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { combine_fn.launch(stream, combine_cfg, &mut combine_params)? };
        Ok(())
    }

    /// Official Qwen4 compressed-key indexer over committed prefix `0..start_pos` for tree nodes.
    ///
    /// # Safety
    /// Same buffer contracts as `qsa_index_topk_official`.
    pub unsafe fn qsa_index_topk_official_tree(
        &self,
        stream: &Stream,
        args: QsaIndexOfficialArgs,
    ) -> Result<()> {
        let score_fn = self.qsa.function(c"ion_qsa_block_scores_official_tree")?;
        let select_fn = self.qsa.function(c"ion_qsa_select_topk_official_tree")?;

        let block = reduction_block(args.idx_head_dim);
        let smem = (args.idx_head_dim + block) * size_of::<f32>() as u32;
        let (mut idx_q, mut idx_k_cache, mut idx_k_norm, mut block_scores) = (
            args.idx_q.0,
            args.idx_k_cache.0,
            args.idx_k_norm.0,
            args.block_scores.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (
            mut tokens,
            mut start_pos,
            mut idx_heads,
            mut idx_head_dim,
            mut rope_dim,
            mut block_size,
            mut scores_stride,
            mut eps,
            mut rope_theta,
        ) = (
            args.tokens,
            args.start_pos,
            args.idx_heads,
            args.idx_head_dim,
            args.rope_dim,
            args.block_size,
            args.scores_stride,
            args.eps,
            args.rope_theta,
        );

        let mut score_params = [
            (&raw mut idx_q).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut idx_k_norm).cast::<c_void>(),
            (&raw mut block_scores).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut idx_heads).cast::<c_void>(),
            (&raw mut idx_head_dim).cast::<c_void>(),
            (&raw mut rope_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut scores_stride).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut rope_theta).cast::<c_void>(),
        ];
        let score_cfg = LaunchConfig {
            grid: [args.grid_blocks.max(1), tokens, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { score_fn.launch(stream, score_cfg, &mut score_params)? };

        let (mut sel_blocks, mut sel_counts, mut topk_blocks) = (
            args.selected_blocks.0,
            args.selected_counts.0,
            args.topk_blocks,
        );
        let mut select_params = [
            (&raw mut block_scores).cast::<c_void>(),
            (&raw mut sel_blocks).cast::<c_void>(),
            (&raw mut sel_counts).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut scores_stride).cast::<c_void>(),
            (&raw mut topk_blocks).cast::<c_void>(),
        ];
        let select_cfg = LaunchConfig {
            grid: [tokens, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { select_fn.launch(stream, select_cfg, &mut select_params)? };
        Ok(())
    }

    /// Tree-aware split-K FlashDecoding (`head_dim == 256`, `rows <= 16`).
    ///
    /// # Safety
    /// Same contracts as `qsa_flash_decode`; `tree_k`/`tree_v` hold `[rows, kv_heads, 256]` BF16
    /// and `ancestor_masks` holds `rows` u32 ancestor bitmasks.
    pub unsafe fn qsa_flash_decode_tree(
        &self,
        stream: &Stream,
        args: QsaFlashDecodeArgs,
        tree_k: DevicePtr,
        tree_v: DevicePtr,
        ancestor_masks: DevicePtr,
    ) -> Result<()> {
        debug_assert_eq!(args.head_dim, 256);
        let gqa8_nvfp4 = args.kv_mode == 2
            && args.k_scales.is_some()
            && args.v_scales.is_some()
            && (args.q_heads, args.kv_heads, args.head_dim, args.block_size) == (16, 2, 256, 4);
        let split_fn = self
            .qsa
            .function(if gqa8_nvfp4 && args.stage_orig_blocks.is_some() {
                c"ion_qsa_flash_decode_split_256_tree_nvfp4_gqa8_staged"
            } else if gqa8_nvfp4 {
                c"ion_qsa_flash_decode_split_256_tree_nvfp4_gqa8"
            } else {
                c"ion_qsa_flash_decode_split_256_tree"
            })?;
        let combine_fn = self.qsa.function(c"ion_qsa_flash_decode_combine")?;
        let block = 256u32;

        let (
            mut q,
            mut k_cache,
            mut v_cache,
            mut k_scales,
            mut v_scales,
            mut sel_blocks,
            mut sel_counts,
            mut partial_m,
            mut partial_l,
            mut partial_o,
            mut out,
        ) = (
            args.q.0,
            args.k_cache.0,
            args.v_cache.0,
            args.k_scales.map_or(0u64, |p| p.0),
            args.v_scales.map_or(0u64, |p| p.0),
            args.selected_blocks.0,
            args.selected_counts.0,
            args.partial_m.0,
            args.partial_l.0,
            args.partial_o.0,
            args.out.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let mut stage_orig_blocks = args.stage_orig_blocks.map_or(0u64, |p| p.0);
        let (mut tk, mut tv, mut masks) = (tree_k.0, tree_v.0, ancestor_masks.0);
        let (
            mut start_pos,
            mut tree_nodes,
            mut q_heads,
            mut kv_heads,
            mut head_dim,
            mut block_size,
            mut num_splits,
            mut kv_mode,
            mut selected_stride,
        ) = (
            args.start_pos,
            args.rows,
            args.q_heads,
            args.kv_heads,
            args.head_dim,
            args.block_size,
            args.num_splits.max(1),
            args.kv_mode,
            args.selected_stride,
        );

        let mut split_params = [
            (&raw mut q).cast::<c_void>(),
            (&raw mut k_cache).cast::<c_void>(),
            (&raw mut v_cache).cast::<c_void>(),
            (&raw mut k_scales).cast::<c_void>(),
            (&raw mut v_scales).cast::<c_void>(),
            (&raw mut sel_blocks).cast::<c_void>(),
            (&raw mut sel_counts).cast::<c_void>(),
            (&raw mut partial_m).cast::<c_void>(),
            (&raw mut partial_l).cast::<c_void>(),
            (&raw mut partial_o).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut stage_orig_blocks).cast::<c_void>(),
            (&raw mut tk).cast::<c_void>(),
            (&raw mut tv).cast::<c_void>(),
            (&raw mut masks).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut tree_nodes).cast::<c_void>(),
            (&raw mut q_heads).cast::<c_void>(),
            (&raw mut kv_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut num_splits).cast::<c_void>(),
            (&raw mut kv_mode).cast::<c_void>(),
            (&raw mut selected_stride).cast::<c_void>(),
        ];
        let split_cfg = LaunchConfig {
            grid: [
                if gqa8_nvfp4 { kv_heads } else { q_heads },
                num_splits,
                args.rows,
            ],
            block: [block, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { split_fn.launch(stream, split_cfg, &mut split_params)? };

        let mut combine_params = [
            (&raw mut partial_m).cast::<c_void>(),
            (&raw mut partial_l).cast::<c_void>(),
            (&raw mut partial_o).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut q_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut num_splits).cast::<c_void>(),
        ];
        let combine_cfg = LaunchConfig {
            grid: [q_heads, args.rows, 1],
            block: [block, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { combine_fn.launch(stream, combine_cfg, &mut combine_params)? };
        Ok(())
    }

    /// Commits accepted BF16 tree K/V/idx_k rows into the paged KV cache.
    ///
    /// # Safety
    /// `k_in`, `v_in`, `idx_k_in` hold `[tree_nodes, ...]` BF16 rows and cache fits `start_pos + path.len`.
    pub unsafe fn kv_cache_append_tree(
        &self,
        stream: &Stream,
        args: KvAppendArgs,
        mut path: super::TreeAcceptedPath,
    ) -> Result<()> {
        if path.len == 0 {
            return Ok(());
        }
        let func = self.qsa.function(c"ion_kv_cache_append_tree")?;
        let total = (path.len * args.kv_dim).max(path.len * args.idx_dim);
        let (mut k_in, mut v_in, mut idx_k_in, mut k_cache, mut v_cache, mut idx_k_cache) = (
            args.k_in.0,
            args.v_in.0,
            args.idx_k_in.0,
            args.k_cache.0,
            args.v_cache.0,
            args.idx_k_cache.0,
        );
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut start_pos, mut kv_dim, mut idx_dim) = (args.start_pos, args.kv_dim, args.idx_dim);
        let (mut cold_k, mut cold_v, mut hot_vram_tokens) = (
            args.cold_k_cache.map_or(0u64, |p| p.0),
            args.cold_v_cache.map_or(0u64, |p| p.0),
            args.hot_vram_tokens,
        );
        let mut params = [
            (&raw mut k_in).cast::<c_void>(),
            (&raw mut v_in).cast::<c_void>(),
            (&raw mut idx_k_in).cast::<c_void>(),
            (&raw mut k_cache).cast::<c_void>(),
            (&raw mut v_cache).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut path).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut kv_dim).cast::<c_void>(),
            (&raw mut idx_dim).cast::<c_void>(),
            (&raw mut cold_k).cast::<c_void>(),
            (&raw mut cold_v).cast::<c_void>(),
            (&raw mut hot_vram_tokens).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(256), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Commits accepted quantized (FP8/NVFP4) tree K/V/idx_k rows into the paged KV cache.
    ///
    /// # Safety
    /// Same contracts as `kv_cache_append_quant` with `k_in`/`v_in`/`idx_k_in` holding tree nodes.
    pub unsafe fn kv_cache_append_quant_tree(
        &self,
        stream: &Stream,
        args: KvAppendQuantArgs,
        mut path: super::TreeAcceptedPath,
    ) -> Result<()> {
        if path.len == 0 {
            return Ok(());
        }
        let func = self.qsa.function(c"ion_kv_cache_append_quant_tree")?;
        let block = reduction_block(args.head_dim);
        let smem = (2 * args.head_dim + block) * size_of::<f32>() as u32;
        let (
            mut k_in,
            mut v_in,
            mut idx_k_in,
            mut k_cache,
            mut v_cache,
            mut k_scales,
            mut v_scales,
            mut idx_k_cache,
        ) = (
            args.k_in.0,
            args.v_in.0,
            args.idx_k_in.0,
            args.k_cache.0,
            args.v_cache.0,
            args.k_scales.0,
            args.v_scales.0,
            args.idx_k_cache.0,
        );
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut start_pos, mut kv_heads, mut head_dim, mut idx_dim, mut kv_mode) = (
            args.start_pos,
            args.kv_heads,
            args.head_dim,
            args.idx_dim,
            args.kv_mode,
        );
        let (mut cold_k, mut cold_v, mut cold_ks, mut cold_vs, mut hot_vram_tokens) = (
            args.cold_k_cache.map_or(0u64, |p| p.0),
            args.cold_v_cache.map_or(0u64, |p| p.0),
            args.cold_k_scales.map_or(0u64, |p| p.0),
            args.cold_v_scales.map_or(0u64, |p| p.0),
            args.hot_vram_tokens,
        );
        let mut params = [
            (&raw mut k_in).cast::<c_void>(),
            (&raw mut v_in).cast::<c_void>(),
            (&raw mut idx_k_in).cast::<c_void>(),
            (&raw mut k_cache).cast::<c_void>(),
            (&raw mut v_cache).cast::<c_void>(),
            (&raw mut k_scales).cast::<c_void>(),
            (&raw mut v_scales).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut path).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut kv_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut idx_dim).cast::<c_void>(),
            (&raw mut kv_mode).cast::<c_void>(),
            (&raw mut cold_k).cast::<c_void>(),
            (&raw mut cold_v).cast::<c_void>(),
            (&raw mut cold_ks).cast::<c_void>(),
            (&raw mut cold_vs).cast::<c_void>(),
            (&raw mut hot_vram_tokens).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [path.len, kv_heads, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Batched multi-layer quantized KV commit for accepted tree nodes (up to 16 layers per launch).
    ///
    /// # Safety
    /// Every layer descriptor must satisfy `kv_cache_append_quant_tree`'s pointer contracts and
    /// target disjoint KV buffers.
    pub unsafe fn kv_cache_append_quant_layers_tree(
        &self,
        stream: &Stream,
        layers: &[QsaCommitQuantLayer],
        block_table: Option<DevicePtr>,
        mut path: super::TreeAcceptedPath,
        mut start_pos: u32,
    ) -> Result<()> {
        if path.len == 0 || layers.is_empty() {
            return Ok(());
        }
        let func = self
            .qsa
            .function(c"ion_kv_cache_append_quant_layers_tree")?;
        let mut bt = block_table.map_or(0u64, |p| p.0);
        for chunk in layers.chunks(16) {
            let max_kv_heads = chunk.iter().map(|l| l.kv_heads).max().unwrap_or(1);
            let max_head_dim = chunk.iter().map(|l| l.head_dim).max().unwrap_or(32);
            let block = reduction_block(max_head_dim);
            let smem = (2 * max_head_dim + block) * size_of::<f32>() as u32;
            let mut batch = [QsaCommitQuantLayer::default(); 16];
            batch[..chunk.len()].copy_from_slice(chunk);
            let mut params = [
                batch.as_mut_ptr().cast::<c_void>(),
                (&raw mut bt).cast::<c_void>(),
                (&raw mut path).cast::<c_void>(),
                (&raw mut start_pos).cast::<c_void>(),
            ];
            let cfg = LaunchConfig {
                grid: [path.len, max_kv_heads, chunk.len() as u32],
                block: [block, 1, 1],
                shared_mem_bytes: smem,
            };
            unsafe { func.launch(stream, cfg, &mut params)? };
        }
        Ok(())
    }

    /// Online official QSA indexer compression (`4` raw tokens -> `1` normed+RoPE'd BF16 group).
    ///
    /// # Safety
    /// All device pointers in `args` must remain live until `stream` finishes; `idx_k_tail`
    /// holds `(block_size - 1) * idx_dim` BF16 elements for the active sequence.
    pub unsafe fn qsa_compress_idx_k(
        &self,
        stream: &Stream,
        args: QsaCompressIdxArgs,
    ) -> Result<()> {
        if args.tokens == 0 {
            return Ok(());
        }
        let func = self.qsa.function(c"ion_qsa_compress_idx_k")?;
        let block = reduction_block(args.idx_dim);
        let smem = (args.idx_dim + block) * size_of::<f32>() as u32;
        let max_groups = (args.tokens / args.block_size.max(1) + 1).clamp(1, 256);
        let (mut idx_k_in, mut idx_k_tail, mut idx_k_norm, mut idx_k_cache) = (
            args.idx_k_in.0,
            args.idx_k_tail.0,
            args.idx_k_norm.0,
            args.idx_k_cache.0,
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut tokens, mut start_pos, mut idx_dim, mut rope_dim, mut block_size) = (
            args.tokens,
            args.start_pos,
            args.idx_dim,
            args.rope_dim,
            args.block_size,
        );
        let (mut eps, mut rope_theta) = (args.eps, args.rope_theta);
        let mut params = [
            (&raw mut idx_k_in).cast::<c_void>(),
            (&raw mut idx_k_tail).cast::<c_void>(),
            (&raw mut idx_k_norm).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut idx_dim).cast::<c_void>(),
            (&raw mut rope_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut rope_theta).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [max_groups, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Commits and compresses accepted tree `idx_k` rows (`path.nodes[0..path.len]`).
    ///
    /// # Safety
    /// Same contracts as `qsa_compress_idx_k` with `idx_k_in` holding tree nodes.
    pub unsafe fn qsa_compress_idx_k_tree(
        &self,
        stream: &Stream,
        args: QsaCompressIdxArgs,
        mut path: super::TreeAcceptedPath,
    ) -> Result<()> {
        if path.len == 0 {
            return Ok(());
        }
        let func = self.qsa.function(c"ion_qsa_compress_idx_k_tree")?;
        let block = reduction_block(args.idx_dim);
        let smem = (args.idx_dim + block) * size_of::<f32>() as u32;
        let max_groups = (path.len / args.block_size.max(1) + 1).clamp(1, 16);
        let (mut idx_k_in, mut idx_k_tail, mut idx_k_norm, mut idx_k_cache) = (
            args.idx_k_in.0,
            args.idx_k_tail.0,
            args.idx_k_norm.0,
            args.idx_k_cache.0,
        );
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut start_pos, mut idx_dim, mut rope_dim, mut block_size) =
            (args.start_pos, args.idx_dim, args.rope_dim, args.block_size);
        let (mut eps, mut rope_theta) = (args.eps, args.rope_theta);
        let mut params = [
            (&raw mut idx_k_in).cast::<c_void>(),
            (&raw mut idx_k_tail).cast::<c_void>(),
            (&raw mut idx_k_norm).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut path).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut idx_dim).cast::<c_void>(),
            (&raw mut rope_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut rope_theta).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [max_groups, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Batched multi-layer official QSA indexer compression for accepted tree nodes (<= 16 layers/launch).
    ///
    /// # Safety
    /// Every layer descriptor must satisfy `qsa_compress_idx_k_tree`'s pointer contracts and
    /// target disjoint indexer buffers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_compress_idx_k_layers_tree(
        &self,
        stream: &Stream,
        layers: &[QsaCompressIdxLayer],
        block_table: Option<DevicePtr>,
        mut path: super::TreeAcceptedPath,
        mut start_pos: u32,
        mut eps: f32,
        mut rope_theta: f32,
    ) -> Result<()> {
        if path.len == 0 || layers.is_empty() {
            return Ok(());
        }
        let func = self.qsa.function(c"ion_qsa_compress_idx_k_layers_tree")?;
        let mut bt = block_table.map_or(0u64, |p| p.0);
        for chunk in layers.chunks(16) {
            let max_idx_dim = chunk.iter().map(|l| l.idx_dim).max().unwrap_or(32);
            let min_blk = chunk.iter().map(|l| l.block_size.max(1)).min().unwrap_or(1);
            let block = reduction_block(max_idx_dim);
            let smem = (max_idx_dim + block) * size_of::<f32>() as u32;
            let max_groups = (path.len / min_blk + 1).clamp(1, 16);
            let mut batch = [QsaCompressIdxLayer::default(); 16];
            batch[..chunk.len()].copy_from_slice(chunk);
            let mut params = [
                batch.as_mut_ptr().cast::<c_void>(),
                (&raw mut bt).cast::<c_void>(),
                (&raw mut path).cast::<c_void>(),
                (&raw mut start_pos).cast::<c_void>(),
                (&raw mut eps).cast::<c_void>(),
                (&raw mut rope_theta).cast::<c_void>(),
            ];
            let cfg = LaunchConfig {
                grid: [max_groups, chunk.len() as u32, 1],
                block: [block, 1, 1],
                shared_mem_bytes: smem,
            };
            unsafe { func.launch(stream, cfg, &mut params)? };
        }
        Ok(())
    }

    /// Multi-row warp-tiled scoring over pre-compressed official QSA indexer keys + exact radix top-k.
    ///
    /// # Safety
    /// All device pointers in `args` must remain live until `stream` finishes.
    pub unsafe fn qsa_index_topk_compressed(
        &self,
        stream: &Stream,
        args: QsaIndexCompressedArgs,
    ) -> Result<()> {
        unsafe { self.launch_qsa_index_compressed(stream, args, false) }
    }

    /// Tree-verify prefix-only (`0..start_pos`) scoring over pre-compressed official QSA indexer keys.
    ///
    /// # Safety
    /// All device pointers in `args` must remain live until `stream` finishes.
    pub unsafe fn qsa_index_topk_compressed_tree(
        &self,
        stream: &Stream,
        args: QsaIndexCompressedArgs,
    ) -> Result<()> {
        unsafe { self.launch_qsa_index_compressed(stream, args, true) }
    }

    unsafe fn launch_qsa_index_compressed(
        &self,
        stream: &Stream,
        args: QsaIndexCompressedArgs,
        prefix_only: bool,
    ) -> Result<()> {
        let max_seq = if prefix_only {
            args.start_pos
        } else {
            args.start_pos.saturating_add(args.tokens)
        };
        let groups = (max_seq / args.block_size).min(args.scores_stride);
        let use_tensor_cores = args.long_prefill
            && !prefix_only
            && args.pos_ptr.is_none()
            && args.tokens % 16 == 0
            && args.idx_heads == 4
            && args.idx_head_dim == 128
            && args.block_size == 4
            && groups >= 1024;
        let score_fn = if use_tensor_cores {
            self.qsa_prefill
                .function(c"ion_qsa_block_scores_compressed_prefill")?
        } else {
            self.qsa.function(if prefix_only {
                c"ion_qsa_block_scores_compressed_tree"
            } else {
                c"ion_qsa_block_scores_compressed"
            })?
        };
        let select_fn = if use_tensor_cores {
            self.qsa_prefill.function(c"ion_qsa_select_topk_prefill")?
        } else {
            self.qsa.function(if prefix_only {
                c"ion_qsa_select_topk_official_tree"
            } else {
                c"ion_qsa_select_topk_official"
            })?
        };

        let (mut idx_q, mut idx_k_cache, mut block_scores) =
            (args.idx_q.0, args.idx_k_cache.0, args.block_scores.0);
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut tokens, mut start_pos, mut idx_heads, mut idx_head_dim, mut block_size) = (
            args.tokens,
            args.start_pos,
            args.idx_heads,
            args.idx_head_dim,
            args.block_size,
        );
        let mut scores_stride = args.scores_stride;
        let mut topk_blocks = args.topk_blocks;
        let mut score_params = [
            (&raw mut idx_q).cast::<c_void>(),
            (&raw mut idx_k_cache).cast::<c_void>(),
            (&raw mut block_scores).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut idx_heads).cast::<c_void>(),
            (&raw mut idx_head_dim).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut scores_stride).cast::<c_void>(),
            (&raw mut topk_blocks).cast::<c_void>(),
        ];
        let score_cfg = LaunchConfig {
            grid: if use_tensor_cores {
                [groups.div_ceil(32), tokens / 16, 1]
            } else {
                [args.grid_blocks.max(1), 1, 1]
            },
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        // The official selector emits all complete groups and the tail without reading scores.
        if args.pos_ptr.is_some() || groups > topk_blocks {
            unsafe { score_fn.launch(stream, score_cfg, &mut score_params)? };
        }

        let (mut sel_blocks, mut sel_counts) = (args.selected_blocks.0, args.selected_counts.0);
        let mut select_params = [
            (&raw mut block_scores).cast::<c_void>(),
            (&raw mut sel_blocks).cast::<c_void>(),
            (&raw mut sel_counts).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut scores_stride).cast::<c_void>(),
            (&raw mut topk_blocks).cast::<c_void>(),
        ];
        let select_cfg = LaunchConfig {
            grid: [tokens, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { select_fn.launch(stream, select_cfg, &mut select_params)? };
        Ok(())
    }

    /// Deduplicates selected sparse block IDs across `rows` and coalesces them from mapped pinned
    /// host RAM into a contiguous VRAM staging buffer for full-speed GDDR7 FlashDecoding.
    ///
    /// # Safety
    /// All device pointers in `args` must remain live and sized for `max_unique_blocks` until
    /// `stream` finishes.
    pub unsafe fn qsa_stage_sparse_kv(&self, stream: &Stream, args: QsaStageKvArgs) -> Result<()> {
        let dedup_fn = self.qsa.function(c"ion_qsa_dedup_blocks")?;
        let gather_fn = self.qsa.function(c"ion_qsa_gather_sparse_kv")?;

        let (
            mut sel_blocks,
            mut sel_counts,
            mut hash_key,
            mut hash_val,
            mut unique_blocks,
            mut staged_sel_blocks,
            mut stage_count,
        ) = (
            args.sel_blocks.0,
            args.sel_counts.0,
            args.hash_key.0,
            args.hash_val.0,
            args.unique_blocks.0,
            args.staged_sel_blocks.0,
            args.stage_count.0,
        );
        let (mut rows, mut sel_stride, mut hash_mask) =
            (args.rows, args.sel_stride, args.hash_mask);
        let mut max_unique_blocks = args.max_unique_blocks;
        let mut dedup_params = [
            (&raw mut sel_blocks).cast::<c_void>(),
            (&raw mut sel_counts).cast::<c_void>(),
            (&raw mut hash_key).cast::<c_void>(),
            (&raw mut hash_val).cast::<c_void>(),
            (&raw mut unique_blocks).cast::<c_void>(),
            (&raw mut staged_sel_blocks).cast::<c_void>(),
            (&raw mut stage_count).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut sel_stride).cast::<c_void>(),
            (&raw mut hash_mask).cast::<c_void>(),
            (&raw mut max_unique_blocks).cast::<c_void>(),
        ];
        let dedup_cfg = LaunchConfig {
            grid: [1, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { dedup_fn.launch(stream, dedup_cfg, &mut dedup_params)? };

        let (mut src_k, mut src_v, mut src_ks, mut src_vs) = (
            args.src_k.0,
            args.src_v.0,
            args.src_k_scales.map_or(0u64, |p| p.0),
            args.src_v_scales.map_or(0u64, |p| p.0),
        );
        let (mut dst_k, mut dst_v, mut dst_ks, mut dst_vs) = (
            args.dst_k.0,
            args.dst_v.0,
            args.dst_k_scales.map_or(0u64, |p| p.0),
            args.dst_v_scales.map_or(0u64, |p| p.0),
        );
        let mut pos_ptr = args.pos_ptr.map_or(0u64, |p| p.0);
        let mut block_table = args.block_table.map_or(0u64, |p| p.0);
        let (mut start_pos, mut prefix_only, mut block_size, mut kv_row_bytes, mut scale_row_bytes) = (
            args.start_pos,
            u32::from(args.prefix_only),
            args.block_size,
            args.kv_row_bytes,
            args.scale_row_bytes,
        );
        let (mut cold_sk, mut cold_sv, mut cold_sks, mut cold_svs, mut hot_vram_tokens) = (
            args.cold_src_k.map_or(0u64, |p| p.0),
            args.cold_src_v.map_or(0u64, |p| p.0),
            args.cold_src_k_scales.map_or(0u64, |p| p.0),
            args.cold_src_v_scales.map_or(0u64, |p| p.0),
            args.hot_vram_tokens,
        );
        let mut gather_params = [
            (&raw mut src_k).cast::<c_void>(),
            (&raw mut src_v).cast::<c_void>(),
            (&raw mut src_ks).cast::<c_void>(),
            (&raw mut src_vs).cast::<c_void>(),
            (&raw mut dst_k).cast::<c_void>(),
            (&raw mut dst_v).cast::<c_void>(),
            (&raw mut dst_ks).cast::<c_void>(),
            (&raw mut dst_vs).cast::<c_void>(),
            (&raw mut unique_blocks).cast::<c_void>(),
            (&raw mut stage_count).cast::<c_void>(),
            (&raw mut pos_ptr).cast::<c_void>(),
            (&raw mut block_table).cast::<c_void>(),
            (&raw mut start_pos).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut prefix_only).cast::<c_void>(),
            (&raw mut block_size).cast::<c_void>(),
            (&raw mut kv_row_bytes).cast::<c_void>(),
            (&raw mut scale_row_bytes).cast::<c_void>(),
            (&raw mut cold_sk).cast::<c_void>(),
            (&raw mut cold_sv).cast::<c_void>(),
            (&raw mut cold_sks).cast::<c_void>(),
            (&raw mut cold_svs).cast::<c_void>(),
            (&raw mut hot_vram_tokens).cast::<c_void>(),
        ];
        let gather_cfg = LaunchConfig {
            grid: [args.max_unique_blocks.div_ceil(4).clamp(1, 512), 1, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { gather_fn.launch(stream, gather_cfg, &mut gather_params)? };
        Ok(())
    }
}
