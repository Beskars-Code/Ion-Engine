//! Gated DeltaNet kernel launchers.

use std::ffi::c_void;

use ion_hal::{DevicePtr, LaunchConfig, Stream};

use super::{KernelOps, reduction_block};
use crate::error::Result;

/// Per-layer parameters copied by the CUDA driver at launch, in the same layout as CUDA.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GdnCommitLayer {
    pub state: u64,
    pub tail: u64,
    pub updates: u64,
    pub raw: u64,
    pub heads: u32,
    pub channels: u32,
    pub kernel: u32,
    pub reserved: u32,
}
const _: () = assert!(size_of::<GdnCommitLayer>() == 48);

pub struct GdnConvArgs {
    pub qkv_in: DevicePtr,
    pub conv_w: DevicePtr,
    pub conv_tail: DevicePtr,
    pub qkv_out: DevicePtr,
    pub tokens: u32,
    pub qkv_dim: u32,
    pub conv_k: u32,
}

pub struct GdnRecurrenceArgs {
    pub qkv_conv: DevicePtr,
    pub z_raw: DevicePtr,
    pub ab_raw: DevicePtr,
    pub a_log: DevicePtr,
    pub dt_bias: DevicePtr,
    pub norm_w: DevicePtr,
    pub rec_state: DevicePtr,
    pub out: DevicePtr,
    pub tokens: u32,
    pub qk_heads: u32,
    pub v_heads: u32,
    pub head_dim: u32,
    pub eps: f32,
    pub use_sigmoid_gate: bool,
}

pub struct GdnDecodeArgs {
    pub qkv_conv: DevicePtr,
    pub z_raw: DevicePtr,
    pub ab_raw: DevicePtr,
    pub a_log: DevicePtr,
    pub dt_bias: DevicePtr,
    pub norm_w: DevicePtr,
    pub rec_state: DevicePtr,
    pub out: DevicePtr,
    pub qk_heads: u32,
    pub v_heads: u32,
    pub head_dim: u32,
    pub eps: f32,
    pub use_sigmoid_gate: bool,
}

impl KernelOps {
    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn gdn_conv1d_silu(&self, stream: &Stream, args: GdnConvArgs) -> Result<()> {
        unsafe { self.launch_gdn_conv(stream, args, DevicePtr(0), 0, false) }
    }

    /// Processes consecutive inputs for one slot, recording the post-token convolution tail.
    ///
    /// # Safety
    /// In addition to the convolution buffers, each snapshot at `snapshots + t * stride`
    /// must hold a disjoint, aligned tail of `qkv_dim * (conv_k - 1)` BF16 elements
    /// and remain valid until the stream finishes.
    pub unsafe fn gdn_verify_conv(
        &self,
        stream: &Stream,
        args: GdnConvArgs,
        snapshots: DevicePtr,
        snapshot_stride_bytes: u64,
    ) -> Result<()> {
        debug_assert!((1..=8).contains(&args.tokens));
        unsafe { self.launch_gdn_conv(stream, args, snapshots, snapshot_stride_bytes, false) }
    }

    /// Computes tentative convolution outputs without touching the live tail.
    ///
    /// # Safety
    /// The QKV inputs, convolution weights, live tail and output in `args` must
    /// be valid for the specified dimensions and live until the stream finishes.
    pub unsafe fn gdn_conv_readonly(&self, stream: &Stream, args: GdnConvArgs) -> Result<()> {
        unsafe { self.launch_gdn_conv(stream, args, DevicePtr(0), 0, true) }
    }

    unsafe fn launch_gdn_conv(
        &self,
        stream: &Stream,
        args: GdnConvArgs,
        snapshots: DevicePtr,
        mut snapshot_stride_bytes: u64,
        readonly: bool,
    ) -> Result<()> {
        let large_conv = !readonly && args.conv_k == 4 && snapshots.0 == 0 && args.tokens >= 64;
        let qkv_bytes = 2 * u64::from(args.qkv_dim) * u64::from(args.tokens);
        let (name, block, rows, count) = if readonly {
            (c"ion_gdn_conv_readonly", 256, 1, 7)
        } else if large_conv && args.qkv_in.0.abs_diff(args.qkv_out.0) >= qkv_bytes {
            (
                c"ion_gdn_conv1d_silu_prefill",
                64,
                args.tokens.div_ceil(16),
                6,
            )
        } else {
            (
                c"ion_gdn_conv1d_silu",
                if large_conv { 64 } else { 256 },
                1,
                9,
            )
        };
        let func = self.deltanet.function(name)?;
        let (mut qkv_in, mut conv_w, mut conv_tail, mut qkv_out) = (
            args.qkv_in.0,
            args.conv_w.0,
            args.conv_tail.0,
            args.qkv_out.0,
        );
        let (mut tokens, mut qkv_dim, mut conv_k) = (args.tokens, args.qkv_dim, args.conv_k);
        let mut snapshot_ptr = snapshots.0;
        let mut params = [
            (&raw mut qkv_in).cast::<c_void>(),
            (&raw mut conv_w).cast::<c_void>(),
            (&raw mut conv_tail).cast::<c_void>(),
            (&raw mut qkv_out).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut qkv_dim).cast::<c_void>(),
            (&raw mut conv_k).cast::<c_void>(),
            (&raw mut snapshot_ptr).cast::<c_void>(),
            (&raw mut snapshot_stride_bytes).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [qkv_dim.div_ceil(block), rows, 1],
            block: [block, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params[..count])? };
        Ok(())
    }

    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn gdn_recurrence(&self, stream: &Stream, args: GdnRecurrenceArgs) -> Result<()> {
        unsafe { self.launch_gdn_recurrence(stream, args, None, false) }
    }

    /// Applies one slot's verify block in one grid. The live state advances to
    /// the final position. Each snapshot and each gated output is post-token.
    ///
    /// # Safety
    /// Inputs and outputs must hold `tokens` contiguous rows as for `gdn_recurrence`.
    /// Each snapshot at `snapshots + t * stride` must hold an aligned FP32
    /// `[v_heads, head_dim, head_dim]` matrix disjoint from all other buffers.
    /// All buffers must remain live until the stream finishes.
    pub unsafe fn gdn_verify_recurrence(
        &self,
        stream: &Stream,
        args: GdnRecurrenceArgs,
        snapshots: DevicePtr,
        snapshot_stride_bytes: u64,
    ) -> Result<()> {
        debug_assert!((1..=8).contains(&args.tokens));
        unsafe {
            self.launch_gdn_recurrence(
                stream,
                args,
                Some((snapshots, snapshot_stride_bytes)),
                false,
            )
        }
    }

    /// Leaves the FP32 state intact and records the per-head factors needed to
    /// replay an accepted prefix of this verification block.
    ///
    /// # Safety
    /// `args` must describe 128-dimensional GDN heads with valid inputs for every row.
    /// `updates` must hold tokens * v_heads * 257 FP32 values and remain valid on the stream.
    pub unsafe fn gdn_verify_readonly128(
        &self,
        stream: &Stream,
        args: GdnRecurrenceArgs,
        updates: DevicePtr,
    ) -> Result<()> {
        debug_assert_eq!(args.head_dim, 128);
        let stride = u64::from(args.v_heads) * 257 * 4;
        unsafe { self.launch_gdn_recurrence(stream, args, Some((updates, stride)), true) }
    }

    /// Commits the first `rows` saved updates to one layer of the active slot.
    ///
    /// # Safety
    /// State is FP32 [heads,128,128], tail is BF16 [channels,kernel-1], and updates
    /// and raw QKV hold at least `rows` verification records. All are disjoint.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_commit128(
        &self,
        stream: &Stream,
        state: DevicePtr,
        tail: DevicePtr,
        updates: DevicePtr,
        raw: DevicePtr,
        rows: u32,
        heads: u32,
        channels: u32,
        kernel: u32,
    ) -> Result<()> {
        let func = self.deltanet.function(c"ion_gdn_commit128")?;
        let launch = LaunchConfig {
            grid: [(heads * 128 * 32).max(channels).div_ceil(256), 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let mut params = [
            (&raw const state.0).cast_mut().cast(),
            (&raw const tail.0).cast_mut().cast(),
            (&raw const updates.0).cast_mut().cast(),
            (&raw const raw.0).cast_mut().cast(),
            (&raw const rows).cast_mut().cast(),
            (&raw const heads).cast_mut().cast(),
            (&raw const channels).cast_mut().cast(),
            (&raw const kernel).cast_mut().cast(),
        ];
        unsafe {
            func.launch(stream, launch, &mut params)?;
        }
        Ok(())
    }

    /// Commits verification records for independent layers in the same slot.
    ///
    /// # Safety
    /// Each layer must meet `gdn_commit128`'s buffer contract, and the layers must be disjoint.
    pub unsafe fn gdn_commit_layers(
        &self,
        stream: &Stream,
        layers: &[GdnCommitLayer],
        rows: u32,
    ) -> Result<()> {
        let func = self.deltanet.function(c"ion_gdn_commit_layers")?;
        for chunk in layers.chunks(32) {
            let cells = chunk
                .iter()
                .map(|l| (l.heads * 128 * 32).max(l.channels))
                .max()
                .unwrap();
            let mut batch = [GdnCommitLayer::default(); 32];
            batch[..chunk.len()].copy_from_slice(chunk);
            let launch = LaunchConfig {
                grid: [cells.div_ceil(256), chunk.len() as u32, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            };
            let mut params = [
                batch.as_mut_ptr().cast(),
                (&raw const rows).cast_mut().cast(),
            ];
            unsafe { func.launch(stream, launch, &mut params)? };
        }
        Ok(())
    }

    /// Read-only tree causal conv1d + SiLU (`M <= 16`).
    ///
    /// # Safety
    /// `conv_anc` points to `[16][3]` i32 entries; other pointers match `gdn_conv_readonly`.
    pub unsafe fn gdn_conv_readonly_tree(
        &self,
        stream: &Stream,
        args: GdnConvArgs,
        conv_anc: DevicePtr,
    ) -> Result<()> {
        let func = self.deltanet.function(c"ion_gdn_conv_readonly_tree")?;
        let (mut raw, mut w, mut tail, mut out, mut anc) = (
            args.qkv_in.0,
            args.conv_w.0,
            args.conv_tail.0,
            args.qkv_out.0,
            conv_anc.0,
        );
        let (mut rows, mut channels, mut kernel) = (args.tokens, args.qkv_dim, args.conv_k);
        let mut params = [
            (&raw mut raw).cast::<c_void>(),
            (&raw mut w).cast::<c_void>(),
            (&raw mut tail).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut anc).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut channels).cast::<c_void>(),
            (&raw mut kernel).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [channels.div_ceil(64), 1, 1],
            block: [64, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Immutable-state zero-checkpoint read-only GDN tree verification (`head_dim == 128`, `M <= 16`).
    ///
    /// # Safety
    /// `gdn_parent` holds `MAX_TREE_NODES` topological parent indices (`gdn_parent[0] == -1`,
    /// `0 <= gdn_parent[t] < t` for `t > 0`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_verify_readonly128_tree(
        &self,
        stream: &Stream,
        args: GdnRecurrenceArgs,
        updates: DevicePtr,
        gdn_parent: DevicePtr,
    ) -> Result<()> {
        debug_assert_eq!(args.head_dim, 128);
        let func = self.deltanet.function(c"ion_gdn_verify_readonly128_tree")?;
        let gate = self.deltanet.function(c"ion_gdn_rms_gate128")?;
        let (mut qkv_conv, mut ab_raw, mut a_log, mut dt_bias, mut rec_state, mut out) = (
            args.qkv_conv.0,
            args.ab_raw.0,
            args.a_log.0,
            args.dt_bias.0,
            args.rec_state.0,
            args.out.0,
        );
        let (mut tokens, mut qk_heads, mut v_heads, mut eps) =
            (args.tokens, args.qk_heads, args.v_heads, args.eps);
        let mut updates_p = updates.0;
        let mut stride = (args.v_heads as u64) * 257 * size_of::<f32>() as u64;
        let mut parent_p = gdn_parent.0;
        let mut params = [
            (&raw mut qkv_conv).cast::<c_void>(),
            (&raw mut ab_raw).cast::<c_void>(),
            (&raw mut a_log).cast::<c_void>(),
            (&raw mut dt_bias).cast::<c_void>(),
            (&raw mut rec_state).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut qk_heads).cast::<c_void>(),
            (&raw mut v_heads).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut updates_p).cast::<c_void>(),
            (&raw mut stride).cast::<c_void>(),
            (&raw mut parent_p).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [v_heads, 4, 1],
            block: [16, 16, 1],
            shared_mem_bytes: 0,
        };
        let (mut z_raw, mut norm_w, mut use_sigmoid) = (
            args.z_raw.0,
            args.norm_w.0,
            u32::from(args.use_sigmoid_gate),
        );
        let mut gate_params = [
            (&raw mut z_raw).cast::<c_void>(),
            (&raw mut norm_w).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut v_heads).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut use_sigmoid).cast::<c_void>(),
        ];
        let gate_cfg = LaunchConfig {
            grid: [tokens, v_heads, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe {
            func.launch(stream, cfg, &mut params)?;
            gate.launch(stream, gate_cfg, &mut gate_params)?;
        }
        Ok(())
    }

    /// Commits ONLY the accepted tree path (`path.nodes[0..path.len]`) across all GDN layers.
    ///
    /// # Safety
    /// Same buffer contracts as `gdn_commit_layers` with `updates` and `raw` sized for the tree.
    pub unsafe fn gdn_commit_layers_tree(
        &self,
        stream: &Stream,
        layers: &[GdnCommitLayer],
        mut path: super::TreeAcceptedPath,
    ) -> Result<()> {
        if path.len == 0 {
            return Ok(());
        }
        let func = self.deltanet.function(c"ion_gdn_commit_layers_tree")?;
        for chunk in layers.chunks(32) {
            let cells = chunk
                .iter()
                .map(|l| (l.heads * 128 * 32).max(l.channels))
                .max()
                .unwrap();
            let mut batch = [GdnCommitLayer::default(); 32];
            batch[..chunk.len()].copy_from_slice(chunk);
            let launch = LaunchConfig {
                grid: [cells.div_ceil(256), chunk.len() as u32, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            };
            let mut params = [batch.as_mut_ptr().cast(), (&raw mut path).cast::<c_void>()];
            unsafe { func.launch(stream, launch, &mut params)? };
        }
        Ok(())
    }

    unsafe fn launch_gdn_recurrence(
        &self,
        stream: &Stream,
        args: GdnRecurrenceArgs,
        snapshots: Option<(DevicePtr, u64)>,
        readonly: bool,
    ) -> Result<()> {
        if !readonly && snapshots.is_none() && args.head_dim == 128 && args.tokens > 1 {
            let gate = self.deltanet.function(c"ion_gdn_rms_gate128")?;
            let (mut qkv_conv, mut ab_raw, mut a_log, mut dt_bias, mut rec_state, mut out) = (
                args.qkv_conv.0,
                args.ab_raw.0,
                args.a_log.0,
                args.dt_bias.0,
                args.rec_state.0,
                args.out.0,
            );
            let (mut tokens, mut qk_heads, mut v_heads, mut eps) =
                (args.tokens, args.qk_heads, args.v_heads, args.eps);
            let mut rec_params = [
                (&raw mut qkv_conv).cast::<c_void>(),
                (&raw mut ab_raw).cast::<c_void>(),
                (&raw mut a_log).cast::<c_void>(),
                (&raw mut dt_bias).cast::<c_void>(),
                (&raw mut rec_state).cast::<c_void>(),
                (&raw mut out).cast::<c_void>(),
                (&raw mut tokens).cast::<c_void>(),
                (&raw mut qk_heads).cast::<c_void>(),
                (&raw mut v_heads).cast::<c_void>(),
                (&raw mut eps).cast::<c_void>(),
            ];
            let rec_cfg = LaunchConfig {
                grid: [v_heads, 8, 1],
                block: [16, 8, 1],
                shared_mem_bytes: 0,
            };
            let (mut z_raw, mut norm_w, mut use_sigmoid) = (
                args.z_raw.0,
                args.norm_w.0,
                u32::from(args.use_sigmoid_gate),
            );
            let mut gate_params = [
                (&raw mut z_raw).cast::<c_void>(),
                (&raw mut norm_w).cast::<c_void>(),
                (&raw mut out).cast::<c_void>(),
                (&raw mut tokens).cast::<c_void>(),
                (&raw mut v_heads).cast::<c_void>(),
                (&raw mut eps).cast::<c_void>(),
                (&raw mut use_sigmoid).cast::<c_void>(),
            ];
            let gate_cfg = LaunchConfig {
                grid: [tokens, v_heads, 1],
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            unsafe {
                if !self.try_gdn_chunk(stream, &args)? {
                    self.deltanet
                        .function(c"ion_gdn_recurrence_reg128")?
                        .launch(stream, rec_cfg, &mut rec_params)?;
                }
                gate.launch(stream, gate_cfg, &mut gate_params)?;
            }
            return Ok(());
        }
        let (name, smem_vectors) = if readonly {
            (c"ion_gdn_verify_readonly128", 3)
        } else if snapshots.is_some() {
            (c"ion_gdn_verify", 3)
        } else {
            (c"ion_gdn_recurrence", 4)
        };
        let func = self.deltanet.function(name)?;
        let block = reduction_block(args.head_dim);
        let smem = (smem_vectors * args.head_dim + block) * size_of::<f32>() as u32;
        let (
            mut qkv_conv,
            mut z_raw,
            mut ab_raw,
            mut a_log,
            mut dt_bias,
            mut norm_w,
            mut rec_state,
            mut out,
        ) = (
            args.qkv_conv.0,
            args.z_raw.0,
            args.ab_raw.0,
            args.a_log.0,
            args.dt_bias.0,
            args.norm_w.0,
            args.rec_state.0,
            args.out.0,
        );
        let (mut tokens, mut qk_heads, mut v_heads, mut head_dim, mut eps, mut use_sigmoid) = (
            args.tokens,
            args.qk_heads,
            args.v_heads,
            args.head_dim,
            args.eps,
            u32::from(args.use_sigmoid_gate),
        );
        let (snapshot, mut snapshot_stride_bytes) = snapshots.unwrap_or((DevicePtr(0), 0));
        let mut snapshot_ptr = snapshot.0;
        let mut params = [
            (&raw mut qkv_conv).cast::<c_void>(),
            (&raw mut z_raw).cast::<c_void>(),
            (&raw mut ab_raw).cast::<c_void>(),
            (&raw mut a_log).cast::<c_void>(),
            (&raw mut dt_bias).cast::<c_void>(),
            (&raw mut norm_w).cast::<c_void>(),
            (&raw mut rec_state).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut qk_heads).cast::<c_void>(),
            (&raw mut v_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut use_sigmoid).cast::<c_void>(),
            (&raw mut snapshot_ptr).cast::<c_void>(),
            (&raw mut snapshot_stride_bytes).cast::<c_void>(),
        ];
        let (cfg, smem) = if readonly && args.head_dim == 128 {
            (
                LaunchConfig {
                    grid: [v_heads, 1, 1],
                    block: [128, 4, 1],
                    shared_mem_bytes: 0,
                },
                0,
            )
        } else {
            (
                LaunchConfig {
                    grid: [v_heads, 1, 1],
                    block: [block, 1, 1],
                    shared_mem_bytes: smem,
                },
                smem,
            )
        };
        let _ = smem;
        let count = if snapshots.is_some() { 16 } else { 14 };
        unsafe { func.launch(stream, cfg, &mut params[..count])? };
        Ok(())
    }

    /// Single-token coalesced Gated DeltaNet decode step (M2).
    ///
    /// # Safety
    /// All device pointers in `args` must remain live and properly sized until `stream` finishes.
    pub unsafe fn gdn_decode_step(&self, stream: &Stream, args: GdnDecodeArgs) -> Result<()> {
        let func = self.deltanet.function(c"ion_gdn_decode_step")?;
        let block = reduction_block(args.head_dim);
        let smem = (3 * args.head_dim + block) * size_of::<f32>() as u32;
        let (
            mut qkv_conv,
            mut z_raw,
            mut ab_raw,
            mut a_log,
            mut dt_bias,
            mut norm_w,
            mut rec_state,
            mut out,
        ) = (
            args.qkv_conv.0,
            args.z_raw.0,
            args.ab_raw.0,
            args.a_log.0,
            args.dt_bias.0,
            args.norm_w.0,
            args.rec_state.0,
            args.out.0,
        );
        let (mut qk_heads, mut v_heads, mut head_dim, mut eps, mut use_sigmoid) = (
            args.qk_heads,
            args.v_heads,
            args.head_dim,
            args.eps,
            u32::from(args.use_sigmoid_gate),
        );
        let mut params = [
            (&raw mut qkv_conv).cast::<c_void>(),
            (&raw mut z_raw).cast::<c_void>(),
            (&raw mut ab_raw).cast::<c_void>(),
            (&raw mut a_log).cast::<c_void>(),
            (&raw mut dt_bias).cast::<c_void>(),
            (&raw mut norm_w).cast::<c_void>(),
            (&raw mut rec_state).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut qk_heads).cast::<c_void>(),
            (&raw mut v_heads).cast::<c_void>(),
            (&raw mut head_dim).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut use_sigmoid).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [v_heads, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
