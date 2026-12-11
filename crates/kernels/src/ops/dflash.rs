//! Native BF16 operations for the Qwen4 DFlash2 eight-token draft block.

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::KernelOps;
use crate::Result;

// The CUDA driver copies these argument values during launch. Take addresses
// of the underlying CUdeviceptr integers, not of their Rust wrappers.
macro_rules! launch {
    ($ops:expr, $stream:expr, $name:expr, $grid:expr, $threads:expr, $($arg:expr),+ $(,)?) => {{
        let function = $ops.dflash.function($name)?;
        let config = LaunchConfig {
            grid: $grid,
            block: [$threads, 1, 1],
            shared_mem_bytes: 0,
        };
        let mut params = [$(std::ptr::from_ref(&$arg).cast_mut().cast::<c_void>()),+];
        unsafe { function.launch($stream, config, &mut params) }.map_err(crate::KernelError::from)
    }};
}

/// A by-value launch argument or a scalar read on the device when a graph replays.
/// For a device argument, the caller of the unsafe launch must provide a live,
/// aligned u32 containing a valid token ID or absolute position on its stream.
#[derive(Clone, Copy)]
pub struct DflashScalar(u32, u64);

impl From<u32> for DflashScalar {
    fn from(value: u32) -> Self {
        Self(value, 0)
    }
}

impl From<DevicePtr> for DflashScalar {
    fn from(ptr: DevicePtr) -> Self {
        Self(0, ptr.0)
    }
}

/// Stream-ordered parameter block uploaded before the fused DFlash2 tree-verify graph.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DflashTreeParams {
    pub pos: u32,
    pub anchor: u32,
    pub sam_len: u32,
    pub conv_k: u32,
    pub ple_k: u32,
    pub ple_dilation: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub sample_seed: u64,
    pub sam_tokens: [u32; 8],
}
const _: () = assert!(size_of::<DflashTreeParams>() == 72);

impl KernelOps {
    /// # Safety
    /// `dst` must be an 8-byte aligned 72-byte writable device buffer live on `stream`.
    pub unsafe fn dflash_set_tree_params(
        &self,
        stream: &Stream,
        dst: DevicePtr,
        val: DflashTreeParams,
    ) -> Result<()> {
        launch!(
            self,
            stream,
            c"ion_dflash_set_tree_params",
            [1, 1, 1],
            1,
            dst.0,
            val,
        )
    }

    /// # Safety
    /// `params` must be an 8-byte aligned 32-byte buffer shared with the selector.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_proposal_params(
        &self,
        stream: &Stream,
        params: DevicePtr,
        pos: u32,
        anchor: u32,
        temperature: f32,
        seed: u64,
        draws: u64,
    ) -> Result<()> {
        launch!(
            self,
            stream,
            c"ion_dflash_proposal_params",
            [1, 1, 1],
            1,
            params.0,
            pos,
            anchor,
            temperature,
            seed,
            draws
        )
    }
    /// # Safety
    /// `params` must hold two writable u32 values until the stream finishes.
    pub unsafe fn dflash_set_params(
        &self,
        stream: &Stream,
        params: DevicePtr,
        pos: u32,
        anchor: u32,
    ) -> Result<()> {
        launch!(
            self,
            stream,
            c"ion_dflash_set_params",
            [1, 1, 1],
            1,
            params.0,
            pos,
            anchor
        )
    }

    /// Copies one target layer's hidden states into the draft input features.
    ///
    /// # Safety
    /// `x` and `taps` must cover disjoint BF16 buffers with shapes
    /// `[rows,hidden]` and `[rows,5,hidden]` until the stream finishes.
    pub unsafe fn dflash_copy_tap(
        &self,
        stream: &Stream,
        x: DevicePtr,
        taps: DevicePtr,
        rows: u32,
        hidden: u32,
        tap_index: u32,
    ) -> Result<()> {
        assert!(tap_index < 5);
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        launch!(
            self,
            stream,
            c"ion_dflash_copy_tap",
            [rows, hidden.div_ceil(256), 1],
            256,
            x.0,
            taps.0,
            hidden,
            tap_index,
        )
    }

    /// Embeds the anchor followed by seven DFlash2 mask tokens.
    ///
    /// # Safety
    /// `embedding` must contain 2048 BF16 values per vocabulary id, including
    /// `anchor` and mask id 248077. `out` must hold eight disjoint output rows.
    /// These buffers must remain live until `stream` completes.
    pub unsafe fn dflash_embed(
        &self,
        stream: &Stream,
        anchor: impl Into<DflashScalar>,
        embedding: DevicePtr,
        out: DevicePtr,
    ) -> Result<()> {
        let DflashScalar(anchor, dynamic) = anchor.into();
        launch!(
            self,
            stream,
            c"ion_dflash_embed",
            [8, 8, 1],
            256,
            anchor,
            dynamic,
            embedding.0,
            out.0,
        )
    }

    /// Applies one side of the grouped causal two-tap dynamic convolution.
    ///
    /// # Safety
    /// The distinct BF16 buffers `x`, `coeffs`, `base` and `out` must hold
    /// `[8,2048]`, `[8,2,2,128]`, `[2,2,2048]` and `[8,2048]` until completion.
    pub unsafe fn dflash_conv(
        &self,
        stream: &Stream,
        x: DevicePtr,
        coeffs: DevicePtr,
        base: DevicePtr,
        out: DevicePtr,
        side: u32,
    ) -> Result<()> {
        assert!(side < 2);
        launch!(
            self,
            stream,
            c"ion_dflash_conv",
            [8, 8, 1],
            256,
            x.0,
            coeffs.0,
            base.0,
            out.0,
            side,
        )
    }

    /// Commits projected context K/V at absolute positions starting at `pos`.
    ///
    /// # Safety
    /// `kv` must hold `[rows,512]` packed BF16 K/V, `k_norm` 128 BF16 values,
    /// and each disjoint cache `[2048,2,128]` BF16 elements until completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_ctx_store(
        &self,
        stream: &Stream,
        kv: DevicePtr,
        k_norm: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        rows: u32,
        pos: impl Into<DflashScalar>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let skip = rows.saturating_sub(2048);
        let kv = kv.offset(skip as usize * 512 * 2);
        let DflashScalar(pos, dynamic) = pos.into();
        let pos = pos + skip;
        launch!(
            self,
            stream,
            c"ion_dflash_ctx_store",
            [rows - skip, 2, 1],
            128,
            kv.0,
            k_norm.0,
            k_cache.0,
            v_cache.0,
            pos,
            dynamic,
        )
    }

    /// Normalizes and rotates the query and key heads of the draft block in place.
    ///
    /// # Safety
    /// `qkv` must hold `[8,2560]` packed BF16 Q/K/V. Each weight vector must
    /// hold 128 BF16 elements. All three buffers must remain live on `stream`.
    pub unsafe fn dflash_qk_rope(
        &self,
        stream: &Stream,
        qkv: DevicePtr,
        q_norm: DevicePtr,
        k_norm: DevicePtr,
        pos: impl Into<DflashScalar>,
    ) -> Result<()> {
        let DflashScalar(pos, dynamic) = pos.into();
        launch!(
            self,
            stream,
            c"ion_dflash_qk_rope",
            [8, 18, 1],
            128,
            qkv.0,
            q_norm.0,
            k_norm.0,
            pos,
            dynamic,
        )
    }

    /// Causal grouped attention over the context ring and the draft block
    /// (GQA-8 shared + 16-way split-KV using caller-supplied `partial` scratch >= 1,064,960 B).
    ///
    /// # Safety
    /// The BF16 buffers must hold packed, already rotated `qkv[8,2560]`,
    /// two committed K/V caches of `[2048,2,128]` and disjoint `out[8,2048]`
    /// until completion. `partial` must hold at least `8 * 16 * 16 * 130` f32s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_attn(
        &self,
        stream: &Stream,
        qkv: DevicePtr,
        k_cache: DevicePtr,
        v_cache: DevicePtr,
        partial: DevicePtr,
        out: DevicePtr,
        pos: impl Into<DflashScalar>,
    ) -> Result<()> {
        let DflashScalar(pos, dynamic) = pos.into();
        launch!(
            self,
            stream,
            c"ion_dflash_attn_split",
            [2, 4, 16],
            256,
            qkv.0,
            k_cache.0,
            v_cache.0,
            partial.0,
            pos,
            dynamic,
        )?;
        launch!(
            self,
            stream,
            c"ion_dflash_attn_combine",
            [8, 16, 1],
            128,
            partial.0,
            out.0,
        )
    }

    /// Extracts the 16 highest-scoring token IDs and logits for each draft row.
    ///
    /// # Safety
    /// `logits` holds seven contiguous BF16 rows of `vocab` elements. Outputs
    /// hold 7 * 16 u32 IDs and f32 scores. Each tile scratch buffer must hold
    /// 7 * ceil(vocab / 1024) * 16 elements of its corresponding output type.
    /// All buffers must be distinct and live until completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_top16(
        &self,
        stream: &Stream,
        logits: DevicePtr,
        candidate_ids: DevicePtr,
        unary: DevicePtr,
        vocab: u32,
        tiles_ids: DevicePtr,
        tiles_values: DevicePtr,
    ) -> Result<()> {
        let tiles = vocab.div_ceil(1024);
        assert!(vocab >= 16 && tiles <= 256);
        launch!(
            self,
            stream,
            c"ion_dflash_top16_tiles",
            [tiles, 7, 1],
            256,
            logits.0,
            vocab,
            tiles_ids.0,
            tiles_values.0,
        )?;
        launch!(
            self,
            stream,
            c"ion_dflash_top16_merge",
            [7, 1, 1],
            256,
            tiles_ids.0,
            tiles_values.0,
            tiles,
            candidate_ids.0,
            unary.0,
        )
    }

    /// Builds a dynamic 16-node best-first speculative tree over DFlash2's top-16
    /// unary scores and bigram selector inside the draft graph.
    ///
    /// # Safety
    /// Same buffer contracts as `dflash_select`; `out_tokens` and `out_parents` hold
    /// 16 u32 / i32 entries each and stay live until completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_select_tree(
        &self,
        stream: &Stream,
        anchor: impl Into<DflashScalar>,
        candidate_ids: DevicePtr,
        unary: DevicePtr,
        h_proj: DevicePtr,
        pred_cb: DevicePtr,
        succ_cb: DevicePtr,
        out_tokens: DevicePtr,
        out_parents: DevicePtr,
        tree_temp: f32,
    ) -> Result<()> {
        let DflashScalar(anchor, dynamic) = anchor.into();
        launch!(
            self,
            stream,
            c"ion_dflash_select_tree",
            [1, 1, 1],
            512,
            anchor,
            dynamic,
            candidate_ids.0,
            unary.0,
            h_proj.0,
            pred_cb.0,
            succ_cb.0,
            out_tokens.0,
            out_parents.0,
            tree_temp,
        )
    }

    /// Zero-sync fused DFlash2 tree selector + SAM branch merge + DFS ordering + target
    /// `TreeVerifyMeta` / `token_ids` / `decode_pos` / `sample_seed` writer.
    ///
    /// # Safety
    /// `tree_params` holds a live `DflashTreeParams`; all output/target buffers stay live on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_select_tree_verify(
        &self,
        stream: &Stream,
        tree_params: DevicePtr,
        candidate_ids: DevicePtr,
        unary: DevicePtr,
        h_proj: DevicePtr,
        pred_cb: DevicePtr,
        succ_cb: DevicePtr,
        out_tokens: DevicePtr,
        out_parents: DevicePtr,
        target_token_ids: DevicePtr,
        target_decode_pos: DevicePtr,
        target_tree_meta: DevicePtr,
        target_sample_seed: DevicePtr,
        tree_temp: f32,
    ) -> Result<()> {
        launch!(
            self,
            stream,
            c"ion_dflash_select_tree_verify",
            [1, 1, 1],
            512,
            tree_params.0,
            candidate_ids.0,
            unary.0,
            h_proj.0,
            pred_cb.0,
            succ_cb.0,
            out_tokens.0,
            out_parents.0,
            target_token_ids.0,
            target_decode_pos.0,
            target_tree_meta.0,
            target_sample_seed.0,
            tree_temp,
        )
    }

    /// Walks the learned predecessor/successor selector, seeded by the anchor.
    ///
    /// # Safety
    /// IDs and unary scores are `[7,16]` u32 and f32. `h_proj` is `[7,256]`
    /// BF16. Each codebook contains 256 BF16 values for every referenced token.
    /// The distinct output holds eight u32 IDs including the anchor. All buffers
    /// must remain live until completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_select(
        &self,
        stream: &Stream,
        anchor: impl Into<DflashScalar>,
        candidate_ids: DevicePtr,
        unary: DevicePtr,
        h_proj: DevicePtr,
        pred_cb: DevicePtr,
        succ_cb: DevicePtr,
        out_block: DevicePtr,
    ) -> Result<()> {
        unsafe {
            self.dflash_select_path(
                stream,
                anchor,
                candidate_ids,
                unary,
                h_proj,
                pred_cb,
                succ_cb,
                out_block,
                None,
            )
        }
    }

    /// Selects a conditional path. With a positive temperature in the device
    /// parameters, also writes seven realized 16-candidate probability rows.
    ///
    /// # Safety
    /// Same tensor contracts as `dflash_select`; the optional additional pointers
    /// must hold a live 32-byte parameter block and seven writable `SparseProposal` rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_select_path(
        &self,
        stream: &Stream,
        anchor: impl Into<DflashScalar>,
        candidate_ids: DevicePtr,
        unary: DevicePtr,
        h_proj: DevicePtr,
        pred_cb: DevicePtr,
        succ_cb: DevicePtr,
        out_block: DevicePtr,
        sampling: Option<(DevicePtr, DevicePtr)>,
    ) -> Result<()> {
        let DflashScalar(anchor, dynamic) = anchor.into();
        let Some((params, proposals)) = sampling else {
            return launch!(
                self,
                stream,
                c"ion_dflash_select",
                [1, 1, 1],
                512,
                anchor,
                dynamic,
                candidate_ids.0,
                unary.0,
                h_proj.0,
                pred_cb.0,
                succ_cb.0,
                out_block.0
            );
        };
        launch!(
            self,
            stream,
            c"ion_dflash_select_sample",
            [1, 1, 1],
            512,
            anchor,
            dynamic,
            candidate_ids.0,
            unary.0,
            h_proj.0,
            pred_cb.0,
            succ_cb.0,
            out_block.0,
            params.0,
            proposals.0,
        )
    }
}
