use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::KernelOps;
use crate::Result;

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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DflashTreeParams {
    pub pos: u32,
    pub anchor: u32,
    pub sam_len: u32,
    pub conv_k: u32,
    pub ple_k: u32,
    pub ple_dilation: u32,
    pub tree_temp: f32,
    pub root_width: u16,
    pub branch_width: u16,
    pub sample_seed: u64,
    pub proposal_seed_stride: u64,
    pub sam_tokens: [u32; 8],
}
const _: () = assert!(size_of::<DflashTreeParams>() == 80);

impl KernelOps {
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
            0u32,
        )
    }

    pub unsafe fn dflash_conv_add(
        &self,
        stream: &Stream,
        x: DevicePtr,
        coeffs: DevicePtr,
        base: DevicePtr,
        residual: DevicePtr,
    ) -> Result<()> {
        launch!(
            self,
            stream,
            c"ion_dflash_conv",
            [8, 8, 1],
            256,
            x.0,
            coeffs.0,
            base.0,
            residual.0,
            1u32,
            1u32,
        )
    }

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
        )
    }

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
