//! Elementwise, RMSNorm, HyperConnections, and activation kernel launchers.

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::{KernelOps, reduction_block};
use crate::error::Result;

const BLOCK_1D: u32 = 256;

pub struct RmsNormArgs {
    pub x: DevicePtr,
    pub weight: DevicePtr,
    pub out: DevicePtr,
    pub rows: u32,
    pub dim: u32,
    pub eps: f32,
}

pub struct HyperConnMixArgs {
    pub residual_stream: DevicePtr,
    pub logits: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub branches: u32,
    pub hidden: u32,
}

pub struct RmsNormHyperConnInArgs {
    pub residual_stream: DevicePtr,
    pub logits: DevicePtr,
    pub weight: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub branches: u32,
    pub hidden: u32,
    pub eps: f32,
}

pub struct HyperConnAddArgs {
    pub residual_stream: DevicePtr,
    pub y: DevicePtr,
    pub logits: DevicePtr,
    pub tokens: u32,
    pub branches: u32,
    pub hidden: u32,
}

pub struct GroupedRmsNormArgs {
    pub x: DevicePtr,
    pub weight: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub groups: u32,
    pub group_dim: u32,
    pub eps: f32,
}

pub struct GatedResidualMixArgs {
    pub h_norm: DevicePtr,
    pub mix_up: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub branches: u32,
    pub hidden: u32,
}

pub struct PleGatedValueArgs {
    pub key_normed: DevicePtr,
    pub query_normed: DevicePtr,
    pub value: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub branches: u32,
    pub hidden: u32,
}

pub struct DilatedConvArgs {
    pub x_in: DevicePtr,
    pub conv_w: DevicePtr,
    pub conv_tail: DevicePtr,
    pub x_out: DevicePtr,
    pub tokens: u32,
    pub channels: u32,
    pub conv_k: u32,
    pub dilation: u32,
}

impl KernelOps {
    /// # Safety
    /// All [`DevicePtr`] arguments must refer to live device allocations sized
    /// for `tokens` and `hidden` until `stream` finishes, and every token id in
    /// `token_ids` must be in bounds of `table`.
    pub unsafe fn embed_gather(
        &self,
        stream: &Stream,
        table: DevicePtr,
        token_ids: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        hidden: u32,
    ) -> Result<()> {
        let total = tokens * hidden;
        let func = self.elementwise.function(c"ion_embed_gather")?;
        let (mut table_p, mut ids_p, mut out_p) = (table.0, token_ids.0, out.0);
        let (mut tokens, mut hidden) = (tokens, hidden);
        let mut params = [
            (&raw mut table_p).cast::<c_void>(),
            (&raw mut ids_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x` and `residual_stream` must remain live and properly sized until `stream` finishes.
    pub unsafe fn expand_branches(
        &self,
        stream: &Stream,
        x: DevicePtr,
        residual_stream: DevicePtr,
        tokens: u32,
        branches: u32,
        hidden: u32,
    ) -> Result<()> {
        let total = tokens * branches * hidden;
        let func = self.elementwise.function(c"ion_expand_branches")?;
        let (mut x_p, mut s_p) = (x.0, residual_stream.0);
        let (mut tokens, mut branches, mut hidden) = (tokens, branches, hidden);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and sized for `rows * dim` until `stream` finishes.
    pub unsafe fn rmsnorm(&self, stream: &Stream, args: RmsNormArgs) -> Result<()> {
        let block = reduction_block(args.dim);
        let func = self.elementwise.function(c"ion_rmsnorm")?;
        let (mut x_p, mut w_p, mut out_p) = (args.x.0, args.weight.0, args.out.0);
        let (mut rows, mut dim, mut eps) = (args.rows, args.dim, args.eps);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut dim).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: block * size_of::<f32>() as u32,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x` must point to at least `n` live BF16 values until `stream` finishes.
    pub unsafe fn silu_inplace(&self, stream: &Stream, x: DevicePtr, n: u32) -> Result<()> {
        let func = self.elementwise.function(c"ion_silu_inplace")?;
        let (mut x_p, mut n) = (x.0, n);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn hyperconn_mix(&self, stream: &Stream, args: HyperConnMixArgs) -> Result<()> {
        let total = args.tokens * args.hidden;
        let func = self.elementwise.function(c"ion_hyperconn_mix")?;
        let (mut s_p, mut l_p, mut out_p) = (args.residual_stream.0, args.logits.0, args.out.0);
        let (mut tokens, mut branches, mut hidden) = (args.tokens, args.branches, args.hidden);
        let mut params = [
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut l_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Fused HyperConnections branch mix + RMSNorm (M2).
    ///
    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn rmsnorm_hyperconn_in(
        &self,
        stream: &Stream,
        args: RmsNormHyperConnInArgs,
    ) -> Result<()> {
        let block = reduction_block(args.hidden);
        let func = self.elementwise.function(c"ion_rmsnorm_hyperconn_in")?;
        let (mut s_p, mut l_p, mut w_p, mut out_p) = (
            args.residual_stream.0,
            args.logits.0,
            args.weight.0,
            args.out.0,
        );
        let (mut tokens, mut branches, mut hidden, mut eps) =
            (args.tokens, args.branches, args.hidden, args.eps);
        let mut params = [
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut l_p).cast::<c_void>(),
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [tokens, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: (branches + block) * size_of::<f32>() as u32,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn hyperconn_add(&self, stream: &Stream, args: HyperConnAddArgs) -> Result<()> {
        let total = args.tokens * args.branches * args.hidden;
        let func = self.elementwise.function(c"ion_hyperconn_add")?;
        let (mut s_p, mut y_p, mut l_p) = (args.residual_stream.0, args.y.0, args.logits.0);
        let (mut tokens, mut branches, mut hidden) = (args.tokens, args.branches, args.hidden);
        let mut params = [
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut y_p).cast::<c_void>(),
            (&raw mut l_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `residual_stream` and `out` must remain live and properly sized until `stream` finishes.
    pub unsafe fn branch_mean(
        &self,
        stream: &Stream,
        residual_stream: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        branches: u32,
        hidden: u32,
    ) -> Result<()> {
        let total = tokens * hidden;
        let func = self.elementwise.function(c"ion_branch_mean")?;
        let (mut s_p, mut out_p) = (residual_stream.0, out.0);
        let (mut tokens, mut branches, mut hidden) = (tokens, branches, hidden);
        let mut params = [
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `a` and `b` must point to at least `n` live BF16 values until `stream` finishes.
    pub unsafe fn add_inplace(
        &self,
        stream: &Stream,
        a: DevicePtr,
        b: DevicePtr,
        n: u32,
    ) -> Result<()> {
        let func = self.elementwise.function(c"ion_add_inplace")?;
        let (mut a_p, mut b_p, mut n) = (a.0, b.0, n);
        let mut params = [
            (&raw mut a_p).cast::<c_void>(),
            (&raw mut b_p).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `gate_up` and `out` must remain live and properly sized until `stream` finishes.
    pub unsafe fn swiglu(
        &self,
        stream: &Stream,
        gate_up: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        inter: u32,
    ) -> Result<()> {
        let total = tokens * inter;
        let func = self.elementwise.function(c"ion_swiglu")?;
        let (mut gu_p, mut out_p) = (gate_up.0, out.0);
        let (mut tokens, mut inter) = (tokens, inter);
        let mut params = [
            (&raw mut gu_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut inter).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn grouped_rmsnorm(&self, stream: &Stream, args: GroupedRmsNormArgs) -> Result<()> {
        if args.groups == 4 && args.group_dim == 2048 && matches!(args.tokens, 8 | 16) {
            let config = LaunchConfig {
                grid: [args.tokens, 4, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            };
            unsafe {
                self.elementwise.function(c"ion_hc_norm2048")?.launch(
                    stream,
                    config,
                    &mut [
                        (&raw const args.x.0).cast_mut().cast(),
                        (&raw const args.weight.0).cast_mut().cast(),
                        (&raw const args.out.0).cast_mut().cast(),
                        (&raw const args.eps).cast_mut().cast(),
                    ],
                )?;
            }
            return Ok(());
        }
        let block = reduction_block(args.group_dim);
        let func = self.elementwise.function(c"ion_grouped_rmsnorm")?;
        let (mut x_p, mut w_p, mut out_p) = (args.x.0, args.weight.0, args.out.0);
        let (mut tokens, mut groups, mut group_dim, mut eps) =
            (args.tokens, args.groups, args.group_dim, args.eps);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut groups).cast::<c_void>(),
            (&raw mut group_dim).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [tokens, groups, 1],
            block: [block, 1, 1],
            shared_mem_bytes: block * size_of::<f32>() as u32,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Projects `rows` (8 or 16) rank-256 rows to four branch gates and mixes the normalized residual.
    ///
    /// # Safety
    /// All pointers must be aligned to four bytes and live on the stream. The BF16
    /// weights, input, normalized residual and output span `[8192,256]`, `[rows,256]`,
    /// `[rows,4,2048]` and `[rows,2048]`, respectively.
    pub unsafe fn hc_upmix8_rows(
        &self,
        stream: &Stream,
        weights: DevicePtr,
        input: DevicePtr,
        normalized: DevicePtr,
        output: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        debug_assert!(rows == 8 || rows == 16);
        let use_m16 = rows == 16;
        let config = LaunchConfig {
            grid: [128, if use_m16 { 1 } else { rows / 8 }, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let fn_name = if use_m16 {
            c"ion_hc_upmix16"
        } else {
            c"ion_hc_upmix8"
        };
        unsafe {
            self.elementwise.function(fn_name)?.launch(
                stream,
                config,
                &mut [
                    (&raw const weights.0).cast_mut().cast(),
                    (&raw const input.0).cast_mut().cast(),
                    (&raw const normalized.0).cast_mut().cast(),
                    (&raw const output.0).cast_mut().cast(),
                ],
            )?;
        }
        Ok(())
    }

    /// Projects 8 or 16 rank-256 rows through FP8 Block-128 branch-gate weights and mixes
    /// the normalized residual in one wave (2x lower HyperConn DRAM bandwidth).
    ///
    /// # Safety
    /// `weights` holds `[8192, 256]` FP8 E4M3, `scales` holds `[64, 2]` FP32, and the BF16
    /// input/normalized/output buffers span `[rows, 256]`, `[rows, 4, 2048]`, and `[rows, 2048]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_upmix_fp8_rows(
        &self,
        stream: &Stream,
        weights: DevicePtr,
        scales: DevicePtr,
        input: DevicePtr,
        normalized: DevicePtr,
        output: DevicePtr,
        rows: u32,
    ) -> Result<()> {
        debug_assert!(rows == 8 || rows == 16);
        let config = LaunchConfig {
            grid: [128, 1, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let fn_name = if rows == 16 {
            c"ion_hc_upmix16_fp8"
        } else {
            c"ion_hc_upmix8_fp8"
        };
        unsafe {
            self.elementwise.function(fn_name)?.launch(
                stream,
                config,
                &mut [
                    (&raw const weights.0).cast_mut().cast(),
                    (&raw const scales.0).cast_mut().cast(),
                    (&raw const input.0).cast_mut().cast(),
                    (&raw const normalized.0).cast_mut().cast(),
                    (&raw const output.0).cast_mut().cast(),
                ],
            )?;
        }
        Ok(())
    }

    /// Projects eight rank-256 rows to four branch gates and mixes the normalized residual.
    ///
    /// # Safety
    /// Same requirements as `hc_upmix8_rows` for `rows = 8`.
    pub unsafe fn hc_upmix8(
        &self,
        stream: &Stream,
        weights: DevicePtr,
        input: DevicePtr,
        normalized: DevicePtr,
        output: DevicePtr,
    ) -> Result<()> {
        unsafe { self.hc_upmix8_rows(stream, weights, input, normalized, output, 8) }
    }

    /// Read-only tree dilated causal Conv1D + SiLU (`M <= 16`).
    ///
    /// # Safety
    /// `ple_anc` must point to `[16][4]` i32 entries; other pointers match `dilated_conv1d_silu`.
    pub unsafe fn dilated_conv1d_silu_tree(
        &self,
        stream: &Stream,
        args: DilatedConvArgs,
        ple_anc: DevicePtr,
    ) -> Result<()> {
        let func = self.elementwise.function(c"ion_dilated_conv1d_silu_tree")?;
        let (mut x_in, mut conv_w, mut conv_tail, mut x_out, mut anc) = (
            args.x_in.0,
            args.conv_w.0,
            args.conv_tail.0,
            args.x_out.0,
            ple_anc.0,
        );
        let (mut tokens, mut channels, mut conv_k, mut dilation) =
            (args.tokens, args.channels, args.conv_k, args.dilation);
        let mut params = [
            (&raw mut x_in).cast::<c_void>(),
            (&raw mut conv_w).cast::<c_void>(),
            (&raw mut conv_tail).cast::<c_void>(),
            (&raw mut x_out).cast::<c_void>(),
            (&raw mut anc).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut channels).cast::<c_void>(),
            (&raw mut conv_k).cast::<c_void>(),
            (&raw mut dilation).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [channels.div_ceil(256), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Commits the accepted tree path into the PLE dilated conv tail.
    ///
    /// # Safety
    /// `x_in` holds the tree's `ple_conv_in` rows and `conv_tail` holds `[state_len, channels]` BF16.
    pub unsafe fn dilated_conv1d_commit_tree(
        &self,
        stream: &Stream,
        x_in: DevicePtr,
        conv_tail: DevicePtr,
        mut path: super::TreeAcceptedPath,
        channels: u32,
        state_len: u32,
    ) -> Result<()> {
        if state_len == 0 || path.len == 0 {
            return Ok(());
        }
        let func = self
            .elementwise
            .function(c"ion_dilated_conv1d_commit_tree")?;
        let (mut x_p, mut t_p, mut ch, mut sl) = (x_in.0, conv_tail.0, channels, state_len);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut t_p).cast::<c_void>(),
            (&raw mut path).cast::<c_void>(),
            (&raw mut ch).cast::<c_void>(),
            (&raw mut sl).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [channels.div_ceil(256), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Gathers `path.len` BF16 rows of width `row_elems` indexed by `path.nodes`.
    ///
    /// # Safety
    /// `src` and `dst` must be non-overlapping and live until `stream` completes.
    pub unsafe fn gather_rows_bf16(
        &self,
        stream: &Stream,
        src: DevicePtr,
        dst: DevicePtr,
        mut path: super::TreeAcceptedPath,
        row_elems: u32,
    ) -> Result<()> {
        if path.len == 0 || row_elems == 0 {
            return Ok(());
        }
        let func = self.elementwise.function(c"ion_gather_rows_bf16")?;
        let (mut s_p, mut d_p, mut width) = (src.0, dst.0, row_elems);
        let mut params = [
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut d_p).cast::<c_void>(),
            (&raw mut path).cast::<c_void>(),
            (&raw mut width).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [row_elems.div_ceil(256), path.len, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x` must point to at least `n` live BF16 values until `stream` finishes.
    pub unsafe fn silu_scale_inplace(
        &self,
        stream: &Stream,
        x: DevicePtr,
        n: u32,
        scale: f32,
    ) -> Result<()> {
        let func = self.elementwise.function(c"ion_silu_scale_inplace")?;
        let (mut x_p, mut n, mut scale) = (x.0, n, scale);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
            (&raw mut scale).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn gated_residual_mix(
        &self,
        stream: &Stream,
        args: GatedResidualMixArgs,
    ) -> Result<()> {
        let total = args.tokens * args.hidden;
        let func = self.elementwise.function(c"ion_gated_residual_mix")?;
        let (mut h_p, mut m_p, mut out_p) = (args.h_norm.0, args.mix_up.0, args.out.0);
        let (mut tokens, mut branches, mut hidden) = (args.tokens, args.branches, args.hidden);
        let mut params = [
            (&raw mut h_p).cast::<c_void>(),
            (&raw mut m_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn gated_residual_inject(
        &self,
        stream: &Stream,
        args: HyperConnAddArgs,
    ) -> Result<()> {
        if args.branches == 4 && args.hidden == 2048 {
            let func = self.elementwise.function(c"ion_hc_inject2048")?;
            let (mut s_p, mut y_p, mut l_p) = (args.residual_stream.0, args.y.0, args.logits.0);
            let mut params = [
                (&raw mut s_p).cast::<c_void>(),
                (&raw mut y_p).cast::<c_void>(),
                (&raw mut l_p).cast::<c_void>(),
            ];
            let cfg = LaunchConfig {
                grid: [args.tokens, 4, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            };
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }
        let total = args.tokens * args.branches * args.hidden;
        let func = self.elementwise.function(c"ion_gated_residual_inject")?;
        let (mut s_p, mut y_p, mut l_p) = (args.residual_stream.0, args.y.0, args.logits.0);
        let (mut tokens, mut branches, mut hidden) = (args.tokens, args.branches, args.hidden);
        let mut params = [
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut y_p).cast::<c_void>(),
            (&raw mut l_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Fused 4-branch, 2048-hidden gated residual inject + next grouped RMSNorm.
    ///
    /// # Safety
    /// All pointers must be 16-byte aligned and sized for `[tokens, 4, 2048]` (`stream`, `output`),
    /// `[tokens, 2048]` (`y`), `[tokens, 4]` (`inject_logits`), and `[4, 2048]` (`norm_weight`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_inject_norm2048(
        &self,
        stream: &Stream,
        residual_stream: DevicePtr,
        y: DevicePtr,
        inject_logits: DevicePtr,
        norm_weight: DevicePtr,
        output: DevicePtr,
        tokens: u32,
        mut eps: f32,
    ) -> Result<()> {
        let func = self.elementwise.function(c"ion_hc_inject_norm2048")?;
        let (mut s_p, mut y_p, mut l_p, mut w_p, mut o_p) = (
            residual_stream.0,
            y.0,
            inject_logits.0,
            norm_weight.0,
            output.0,
        );
        let mut params = [
            (&raw mut s_p).cast::<c_void>(),
            (&raw mut y_p).cast::<c_void>(),
            (&raw mut l_p).cast::<c_void>(),
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut o_p).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [tokens, 4, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers must remain live and properly sized until `stream` finishes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_q_gate(
        &self,
        stream: &Stream,
        qg: DevicePtr,
        q_out: DevicePtr,
        gate_out: DevicePtr,
        tokens: u32,
        q_heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        let total = tokens * q_heads * head_dim;
        let func = self.elementwise.function(c"ion_split_q_gate")?;
        let (mut qg_p, mut q_p, mut g_p) = (qg.0, q_out.0, gate_out.0);
        let (mut tokens, mut q_heads, mut head_dim) = (tokens, q_heads, head_dim);
        let mut params = [
            (&raw mut qg_p).cast::<c_void>(),
            (&raw mut q_p).cast::<c_void>(),
            (&raw mut g_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut q_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x` and `gate` must point to at least `n` live BF16 values until `stream` finishes.
    pub unsafe fn mul_sigmoid_inplace(
        &self,
        stream: &Stream,
        x: DevicePtr,
        gate: DevicePtr,
        n: u32,
    ) -> Result<()> {
        let func = self.elementwise.function(c"ion_mul_sigmoid_inplace")?;
        let (mut x_p, mut g_p, mut n) = (x.0, gate.0, n);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut g_p).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn ple_gated_value(&self, stream: &Stream, args: PleGatedValueArgs) -> Result<()> {
        let block = reduction_block(args.hidden);
        let func = self.elementwise.function(c"ion_ple_gated_value")?;
        let (mut k_p, mut q_p, mut v_p, mut o_p) = (
            args.key_normed.0,
            args.query_normed.0,
            args.value.0,
            args.out.0,
        );
        let (mut tokens, mut branches, mut hidden) = (args.tokens, args.branches, args.hidden);
        let mut params = [
            (&raw mut k_p).cast::<c_void>(),
            (&raw mut q_p).cast::<c_void>(),
            (&raw mut v_p).cast::<c_void>(),
            (&raw mut o_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [tokens, branches, 1],
            block: [block, 1, 1],
            shared_mem_bytes: block * size_of::<f32>() as u32,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn dilated_conv1d_silu(&self, stream: &Stream, args: DilatedConvArgs) -> Result<()> {
        let func = self.elementwise.function(c"ion_dilated_conv1d_silu")?;
        let (mut x_p, mut w_p, mut tail_p, mut out_p) =
            (args.x_in.0, args.conv_w.0, args.conv_tail.0, args.x_out.0);
        let (mut tokens, mut channels, mut conv_k, mut dilation) =
            (args.tokens, args.channels, args.conv_k, args.dilation);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut tail_p).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut channels).cast::<c_void>(),
            (&raw mut conv_k).cast::<c_void>(),
            (&raw mut dilation).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [channels.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `dst` and `vec` must remain live and properly sized until `stream` finishes.
    pub unsafe fn broadcast_add(
        &self,
        stream: &Stream,
        dst: DevicePtr,
        vec: DevicePtr,
        tokens: u32,
        branches: u32,
        hidden: u32,
    ) -> Result<()> {
        let total = tokens * branches * hidden;
        let func = self.elementwise.function(c"ion_broadcast_add")?;
        let (mut d_p, mut v_p) = (dst.0, vec.0);
        let (mut tokens, mut branches, mut hidden) = (tokens, branches, hidden);
        let mut params = [
            (&raw mut d_p).cast::<c_void>(),
            (&raw mut v_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut branches).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
