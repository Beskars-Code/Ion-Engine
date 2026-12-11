//! Speculative decoding (tree mask, GDN rollback, MTP combine) and unified
//! GPU-side PLE gather kernel launchers (M5).

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::KernelOps;
use crate::error::Result;

pub const MAX_TREE_NODES: usize = 16;
pub const MAX_TREE_CHECKPOINTS: usize = 8;

/// Fixed-size device metadata uploaded once per speculative tree step so every dynamic
/// `M <= 16` tree shape replays through a single captured CUDA Graph.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TreeVerifyMeta {
    pub node_depths: [u32; MAX_TREE_NODES],
    pub ancestor_masks: [u32; MAX_TREE_NODES],
    pub gdn_parent: [i32; MAX_TREE_NODES],
    pub gdn_save_slot: [i32; MAX_TREE_NODES],
    pub gdn_load_slot: [i32; MAX_TREE_NODES],
    pub conv_anc: [[i32; 3]; MAX_TREE_NODES],
    pub ple_anc: [[i32; 4]; MAX_TREE_NODES],
}

/// Winning root-to-leaf accepted path passed by value to tree commit kernels (`<= 8` nodes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TreeAcceptedPath {
    pub nodes: [u32; 8],
    pub len: u32,
}

impl TreeAcceptedPath {
    pub fn from_nodes(accepted: &[usize]) -> Self {
        let mut path = Self::default();
        let len = accepted.len().min(8);
        for (dst, &src) in path.nodes[..len].iter_mut().zip(accepted[..len].iter()) {
            *dst = src as u32;
        }
        path.len = len as u32;
        path
    }
}

pub struct TreeMaskArgs {
    pub scores: DevicePtr,
    pub parent_idx: DevicePtr,
    pub heads: u32,
    pub tree_size: u32,
}

pub struct GdnRollbackArgs {
    pub dst_rec_state: DevicePtr,
    pub src_rec_state: DevicePtr,
    pub rec_f32_count: u32,
    pub dst_conv_tail: DevicePtr,
    pub src_conv_tail: DevicePtr,
    pub conv_bf16_count: u32,
}

pub struct MtpCombineArgs {
    pub embed: DevicePtr,
    pub hidden_state: DevicePtr,
    pub embed_norm_w: DevicePtr,
    pub hidden_norm_w: DevicePtr,
    pub out: DevicePtr,
    pub hidden: u32,
    pub eps: f32,
}

pub struct PleGatherGpuArgs {
    pub table: DevicePtr,
    pub scale_inv: DevicePtr,
    pub triples: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub row_dim: u32,
    pub num_entries: u64,
    pub rows_per_token: u32,
    pub is_fp8: bool,
}

impl KernelOps {
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn ple_gather_official_tree(
        &self,
        stream: &Stream,
        tables: [DevicePtr; 2],
        tree: [DevicePtr; 2],
        mut out: DevicePtr,
        mut prefix: u64,
        mut heads: u32,
    ) -> Result<()> {
        let func = self.speculative.function(c"ion_ple_gather_official_tree")?;
        let [mut metadata, mut lookup] = tables.map(|ptr| ptr.0);
        let [mut tokens, mut parents] = tree.map(|ptr| ptr.0);
        let mut params = [
            (&raw mut metadata).cast::<c_void>(),
            (&raw mut lookup).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut parents).cast::<c_void>(),
            (&raw mut out.0).cast::<c_void>(),
            (&raw mut prefix).cast::<c_void>(),
            (&raw mut heads).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [heads.div_ceil(4), MAX_TREE_NODES as u32, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Applies a draft-tree visibility mask to `scores[heads, tree_size, tree_size]`.
    ///
    /// # Safety
    /// `scores` must hold `heads * tree_size * tree_size` FP32 elements and
    /// `parent_idx` must hold `tree_size` INT32 elements until `stream` finishes.
    pub unsafe fn tree_attention_mask(&self, stream: &Stream, args: TreeMaskArgs) -> Result<()> {
        if args.tree_size == 0 || args.heads == 0 {
            return Ok(());
        }
        let func = self.speculative.function(c"ion_tree_attention_mask")?;
        let (mut scores, mut parent_idx) = (args.scores.0, args.parent_idx.0);
        let (mut heads, mut tree_size) = (args.heads, args.tree_size);
        let mut params = [
            (&raw mut scores).cast::<c_void>(),
            (&raw mut parent_idx).cast::<c_void>(),
            (&raw mut heads).cast::<c_void>(),
            (&raw mut tree_size).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [tree_size, heads, 1],
            block: [tree_size.next_power_of_two().clamp(32, 256), 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Copies one Gated DeltaNet layer's `rec_state` (FP32) and `conv_tail`
    /// (BF16) between live state and a speculative snapshot buffer on GPU.
    ///
    /// # Safety
    /// Source and destination device pointers must be valid, non-overlapping,
    /// and sized for `rec_f32_count * 4` and `conv_bf16_count * 2` bytes.
    pub unsafe fn gdn_rollback(&self, stream: &Stream, args: GdnRollbackArgs) -> Result<()> {
        let func = self.speculative.function(c"ion_gdn_rollback")?;
        let (mut dst_rec, mut src_rec) = (args.dst_rec_state.0, args.src_rec_state.0);
        let (mut dst_conv, mut src_conv) = (args.dst_conv_tail.0, args.src_conv_tail.0);
        let (mut rec_n, mut conv_n) = (args.rec_f32_count, args.conv_bf16_count);
        let mut params = [
            (&raw mut dst_rec).cast::<c_void>(),
            (&raw mut src_rec).cast::<c_void>(),
            (&raw mut rec_n).cast::<c_void>(),
            (&raw mut dst_conv).cast::<c_void>(),
            (&raw mut src_conv).cast::<c_void>(),
            (&raw mut conv_n).cast::<c_void>(),
        ];
        let work = (rec_n / 4).max(conv_n).max(1);
        let cfg = LaunchConfig {
            grid: [work.div_ceil(256).min(128), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Fused dual-RMSNorm + concatenation for the Qwen4 MTP head.
    ///
    /// # Safety
    /// `embed`, `hidden_state`, `embed_norm_w`, and `hidden_norm_w` must hold
    /// `hidden` BF16 elements, and `out` must hold `2 * hidden` BF16 elements.
    pub unsafe fn mtp_combine(&self, stream: &Stream, args: MtpCombineArgs) -> Result<()> {
        let func = self.speculative.function(c"ion_mtp_combine")?;
        let (mut embed, mut hidden_state, mut embed_norm_w, mut hidden_norm_w, mut out) = (
            args.embed.0,
            args.hidden_state.0,
            args.embed_norm_w.0,
            args.hidden_norm_w.0,
            args.out.0,
        );
        let (mut hidden, mut eps) = (args.hidden, args.eps);
        let mut params = [
            (&raw mut embed).cast::<c_void>(),
            (&raw mut hidden_state).cast::<c_void>(),
            (&raw mut embed_norm_w).cast::<c_void>(),
            (&raw mut hidden_norm_w).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [1, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Gathers and averages PLE rows directly on GPU from a unified-memory
    /// table (`Pool::Unified` on DGX Spark / GB10).
    ///
    /// # Safety
    /// `table`, optional `scale_inv` (`0` for null), `triples` (`tokens * 3`
    /// u32), and `out` (`tokens * row_dim` BF16) must stay live on `stream`.
    pub unsafe fn ple_gather_gpu(&self, stream: &Stream, args: PleGatherGpuArgs) -> Result<()> {
        if args.tokens == 0 || args.row_dim == 0 {
            return Ok(());
        }
        let func = self.speculative.function(c"ion_ple_gather_gpu")?;
        let (mut table, mut scale_inv, mut triples, mut out) =
            (args.table.0, args.scale_inv.0, args.triples.0, args.out.0);
        let (mut tokens, mut row_dim, mut num_entries, mut rows_per_token) = (
            args.tokens,
            args.row_dim,
            args.num_entries,
            args.rows_per_token,
        );
        let mut is_fp8: u32 = u32::from(args.is_fp8);
        let mut params = [
            (&raw mut table).cast::<c_void>(),
            (&raw mut scale_inv).cast::<c_void>(),
            (&raw mut triples).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut row_dim).cast::<c_void>(),
            (&raw mut num_entries).cast::<c_void>(),
            (&raw mut rows_per_token).cast::<c_void>(),
            (&raw mut is_fp8).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [row_dim.div_ceil(256), tokens, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
