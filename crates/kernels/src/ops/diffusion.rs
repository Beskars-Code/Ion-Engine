//! Launch wrappers for `diffusion.cu` (dense bidirectional / block-causal SDPA,
//! LayerNorm, AdaLN, GeLU-tanh, fused SwiGLU, table RoPE, Philox RNG, FlowMatch).

use std::ffi::c_void;
use std::sync::OnceLock;

use ion_hal::{DevicePtr, Function, HalError, LaunchConfig, Stream};

use super::{KernelOps, RmsNormArgs, SageScratch, reduction_block};
use crate::error::{KernelError, Result};

const BLOCK_1D: u32 = 256;
const CUDA_ERROR_NOT_FOUND: i32 = 500;

fn use_fp8_attn() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        !std::env::var("ION_FP8_ATTN")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    })
}

#[derive(Clone, Copy, Debug)]
pub enum AttentionMaskMode {
    Bidirectional,
    Causal { q_offset: u32 },
    BlockCausalPrefix { prefix_len: u32 },
}

pub struct DenseSdpaArgs {
    pub q: DevicePtr,
    pub k: DevicePtr,
    pub v: DevicePtr,
    pub out: DevicePtr,
    pub q_len: u32,
    pub kv_len: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub mask: AttentionMaskMode,
}

pub struct DiTSdpaWorkspace {
    scratch: Option<SageScratch>,
    stream: usize,
}

impl DiTSdpaWorkspace {
    pub fn new(stream: &Stream, head_dim: u32, kv_heads: u32, kv_len: u32) -> Self {
        let scratch = if head_dim == 128 && kv_len >= 512 && use_fp8_attn() {
            SageScratch::allocate(kv_heads as usize, kv_len.div_ceil(32) as usize).ok()
        } else {
            None
        };
        Self {
            scratch,
            stream: stream.as_raw() as usize,
        }
    }
}

pub struct LayerNormArgs {
    pub x: DevicePtr,
    pub weight: Option<DevicePtr>,
    pub bias: Option<DevicePtr>,
    pub out: DevicePtr,
    pub rows: u32,
    pub dim: u32,
    pub eps: f32,
}

pub struct AdalnModulateArgs {
    pub x_norm: DevicePtr,
    pub scale: DevicePtr,
    pub shift: Option<DevicePtr>,
    pub mod_indices: Option<DevicePtr>,
    pub out: DevicePtr,
    pub tokens: u32,
    pub dim: u32,
    pub mod_stride: u32,
}

pub struct AdalnGateAddArgs {
    pub residual: DevicePtr,
    pub sublayer: DevicePtr,
    pub gate: DevicePtr,
    pub mod_indices: Option<DevicePtr>,
    pub tokens: u32,
    pub dim: u32,
    pub mod_stride: u32,
    pub use_tanh: bool,
}

pub struct RopeTableArgs {
    pub x: DevicePtr,
    pub cos_table: DevicePtr,
    pub sin_table: DevicePtr,
    pub tokens: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub rot_half: u32,
    pub interleaved: bool,
}

impl KernelOps {
    /// # Safety
    /// All device buffers must be live and appropriately sized until `stream` completes.
    pub unsafe fn layernorm_bf16(&self, stream: &Stream, args: &LayerNormArgs) -> Result<()> {
        unsafe { self.launch_norm_bf16(stream, args, None) }
    }

    #[doc = "# Safety
All pointers must remain valid for the given rows and dimension until the stream completes."]
    pub unsafe fn layernorm_adaln_bf16(
        &self,
        stream: &Stream,
        args: &LayerNormArgs,
        scale: DevicePtr,
        shift: Option<DevicePtr>,
    ) -> Result<()> {
        unsafe { self.launch_norm_bf16(stream, args, Some((scale, shift, false))) }
    }

    #[doc = "# Safety
All pointers must remain valid for the given rows and dimension until the stream completes."]
    pub unsafe fn rmsnorm_adaln_bf16(
        &self,
        stream: &Stream,
        args: RmsNormArgs,
        scale: DevicePtr,
    ) -> Result<()> {
        let norm = LayerNormArgs {
            x: args.x,
            weight: Some(args.weight),
            bias: None,
            out: args.out,
            rows: args.rows,
            dim: args.dim,
            eps: args.eps,
        };
        unsafe { self.launch_norm_bf16(stream, &norm, Some((scale, None, true))) }
    }

    unsafe fn launch_norm_bf16(
        &self,
        stream: &Stream,
        args: &LayerNormArgs,
        modulation: Option<(DevicePtr, Option<DevicePtr>, bool)>,
    ) -> Result<()> {
        if args.rows == 0 {
            return Ok(());
        }
        let name = if modulation.is_some() {
            c"ion_norm_adaln_bf16"
        } else {
            c"ion_layernorm_bf16"
        };
        let func = self.diffusion.function(name)?;
        let (mut scale, mut shift, mut rms) = modulation
            .map_or((0, 0, 0), |(scale, shift, rms)| {
                (scale.0, shift.map_or(0, |ptr| ptr.0), u32::from(rms))
            });
        let (mut x, mut w, mut b, mut out) = (
            args.x.0,
            args.weight.map_or(0, |p| p.0),
            args.bias.map_or(0, |p| p.0),
            args.out.0,
        );
        let (mut rows, mut dim, mut eps) = (args.rows, args.dim, args.eps);
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut w).cast::<c_void>(),
            (&raw mut b).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut dim).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
            (&raw mut scale).cast::<c_void>(),
            (&raw mut shift).cast::<c_void>(),
            (&raw mut rms).cast::<c_void>(),
        ];
        let block = reduction_block(args.dim);
        let cfg = LaunchConfig {
            grid: [args.rows, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: block * if rms == 0 { 8 } else { 4 },
        };
        let arg_count = if modulation.is_some() {
            params.len()
        } else {
            7
        };
        unsafe { func.launch(stream, cfg, &mut params[..arg_count])? };
        Ok(())
    }

    /// # Safety
    /// Buffers must remain live until `stream` finishes.
    pub unsafe fn adaln_modulate_bf16(
        &self,
        stream: &Stream,
        args: &AdalnModulateArgs,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_adaln_modulate_bf16")?;
        let (mut x, mut s, mut sh, mut idx, mut out) = (
            args.x_norm.0,
            args.scale.0,
            args.shift.map_or(0, |p| p.0),
            args.mod_indices.map_or(0, |p| p.0),
            args.out.0,
        );
        let (mut tokens, mut dim, mut stride) = (args.tokens, args.dim, args.mod_stride);
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut s).cast::<c_void>(),
            (&raw mut sh).cast::<c_void>(),
            (&raw mut idx).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut dim).cast::<c_void>(),
            (&raw mut stride).cast::<c_void>(),
        ];
        let total = (args.tokens as u64) * (args.dim as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// Buffers must remain live until `stream` finishes.
    pub unsafe fn adaln_gate_add_bf16(
        &self,
        stream: &Stream,
        args: &AdalnGateAddArgs,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_adaln_gate_add_bf16")?;
        let (mut res, mut sub, mut gate, mut idx) = (
            args.residual.0,
            args.sublayer.0,
            args.gate.0,
            args.mod_indices.map_or(0, |p| p.0),
        );
        let (mut tokens, mut dim, mut stride, mut use_tanh) = (
            args.tokens,
            args.dim,
            args.mod_stride,
            u32::from(args.use_tanh),
        );
        let mut params = [
            (&raw mut res).cast::<c_void>(),
            (&raw mut sub).cast::<c_void>(),
            (&raw mut gate).cast::<c_void>(),
            (&raw mut idx).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut dim).cast::<c_void>(),
            (&raw mut stride).cast::<c_void>(),
            (&raw mut use_tanh).cast::<c_void>(),
        ];
        let total = (args.tokens as u64) * (args.dim as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x` must point to at least `n` BF16 elements.
    pub unsafe fn gelu_tanh_inplace_bf16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        n: u64,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_gelu_tanh_inplace_bf16")?;
        let (mut x_p, mut n_val) = (x.0, n);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `gate_up` holds `[tokens, 2*hidden]` BF16, `out` holds `[tokens, hidden]` BF16.
    pub unsafe fn swiglu_fused_bf16(
        &self,
        stream: &Stream,
        gate_up: DevicePtr,
        out: DevicePtr,
        tokens: u32,
        hidden: u32,
        gate_first: bool,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_swiglu_fused_bf16")?;
        let (mut gu, mut out_p) = (gate_up.0, out.0);
        let (mut tokens, mut hidden, mut gf) = (tokens, hidden, u32::from(gate_first));
        let mut params = [
            (&raw mut gu).cast::<c_void>(),
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut hidden).cast::<c_void>(),
            (&raw mut gf).cast::<c_void>(),
        ];
        let total = (tokens as u64) * (hidden as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `gate`, `up`, and `out` hold `n` BF16 elements (`out` may alias `gate`).
    pub unsafe fn swiglu_pair_bf16(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u64,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_swiglu_pair_bf16")?;
        let (mut g, mut u, mut o, mut n_val) = (gate.0, up.0, out.0, n);
        let mut params = [
            (&raw mut g).cast::<c_void>(),
            (&raw mut u).cast::<c_void>(),
            (&raw mut o).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// Exactly one of `bias_bf16` or `bias_f32` must be `Some`.
    pub unsafe fn bias_add_bf16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        bias_bf16: Option<DevicePtr>,
        bias_f32: Option<DevicePtr>,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_bias_add_bf16")?;
        let (mut x_p, mut b16, mut b32) = (
            x.0,
            bias_bf16.map_or(0, |p| p.0),
            bias_f32.map_or(0, |p| p.0),
        );
        let (mut rows, mut cols) = (rows, cols);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut b16).cast::<c_void>(),
            (&raw mut b32).cast::<c_void>(),
            (&raw mut rows).cast::<c_void>(),
            (&raw mut cols).cast::<c_void>(),
        ];
        let total = (rows as u64) * (cols as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `cos_table`/`sin_table` hold `[tokens, rot_half]` F32, `x` holds `[tokens, heads, head_dim]` BF16.
    pub unsafe fn rope_table_bf16(&self, stream: &Stream, args: &RopeTableArgs) -> Result<()> {
        let func = self.diffusion.function(c"ion_rope_table_bf16")?;
        let (mut x, mut c, mut s) = (args.x.0, args.cos_table.0, args.sin_table.0);
        let (mut tokens, mut heads, mut hd, mut rh, mut inter) = (
            args.tokens,
            args.heads,
            args.head_dim,
            args.rot_half,
            u32::from(args.interleaved),
        );
        let mut params = [
            (&raw mut x).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
            (&raw mut s).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut heads).cast::<c_void>(),
            (&raw mut hd).cast::<c_void>(),
            (&raw mut rh).cast::<c_void>(),
            (&raw mut inter).cast::<c_void>(),
        ];
        let total = (args.tokens as u64) * (args.heads as u64) * (args.rot_half as u64);
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `x` holds `[tokens, heads, head_dim]` BF16; `weight` (when `Some`) holds `[head_dim]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn head_rmsnorm_bf16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        weight: Option<DevicePtr>,
        tokens: u32,
        heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_head_rmsnorm_bf16")?;
        let (mut x_p, mut w_p) = (x.0, weight.map_or(0, |p| p.0));
        let (mut tokens, mut heads, mut hd, mut eps) = (tokens, heads, head_dim, eps);
        let mut params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut tokens).cast::<c_void>(),
            (&raw mut heads).cast::<c_void>(),
            (&raw mut hd).cast::<c_void>(),
            (&raw mut eps).cast::<c_void>(),
        ];
        let head_count = tokens
            .checked_mul(heads)
            .ok_or_else(|| KernelError::InvalidArgs("head count overflow".into()))?;
        if head_count == 0 || head_dim == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid: [head_count.div_ceil(BLOCK_1D / 32), 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    #[doc = "# Safety\nQ/K/V/O buffers must match `DenseSdpaArgs` shapes."]
    pub unsafe fn dense_sdpa_bf16(&self, stream: &Stream, args: &DenseSdpaArgs) -> Result<()> {
        unsafe { self.dense_sdpa(stream, args, None) }
    }

    #[doc = "# Safety\nQ/K/V/O buffers and the workspace must remain live until the stream finishes."]
    pub unsafe fn dense_sdpa_with_workspace_bf16(
        &self,
        stream: &Stream,
        args: &DenseSdpaArgs,
        workspace: &DiTSdpaWorkspace,
    ) -> Result<()> {
        if workspace.stream != stream.as_raw() as usize {
            return Err(KernelError::InvalidArgs(
                "DiT attention workspace belongs to a different stream".into(),
            ));
        }
        unsafe { self.dense_sdpa(stream, args, Some(workspace)) }
    }

    unsafe fn dense_sdpa(
        &self,
        stream: &Stream,
        args: &DenseSdpaArgs,
        workspace: Option<&DiTSdpaWorkspace>,
    ) -> Result<()> {
        if args.head_dim > 128 && args.head_dim != 256 {
            return Err(KernelError::InvalidArgs(format!(
                "dense SDPA requires head_dim <= 128 or head_dim = 256, got {}",
                args.head_dim
            )));
        }
        if args.q_len == 0 || args.q_heads == 0 {
            return Ok(());
        }
        let (mut q, mut k, mut v, mut out) = (args.q.0, args.k.0, args.v.0, args.out.0);
        let (mut ql, mut kvl, mut qh, mut kvh, mut hd, mut scale) = (
            args.q_len,
            args.kv_len,
            args.q_heads,
            args.kv_heads,
            args.head_dim,
            args.scale,
        );
        let (mut mode, mut aux) = match args.mask {
            AttentionMaskMode::Bidirectional => (0u32, 0u32),
            AttentionMaskMode::Causal { q_offset } => (1u32, q_offset),
            AttentionMaskMode::BlockCausalPrefix { prefix_len } => (2u32, prefix_len),
        };
        if args.head_dim == 128
            && args.q_len >= 512
            && args.kv_len >= 512
            && use_fp8_attn()
            && unsafe { self.try_dense_sdpa_fp8_d128(stream, args, mode, aux, workspace)? }
        {
            return Ok(());
        }
        if args.head_dim == 256 {
            let func = self.diffusion.function(c"ion_flash_attn_mma_d256_bf16")?;
            let mut params = [
                (&raw mut q).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
                (&raw mut v).cast::<c_void>(),
                (&raw mut out).cast::<c_void>(),
                (&raw mut ql).cast::<c_void>(),
                (&raw mut kvl).cast::<c_void>(),
                (&raw mut qh).cast::<c_void>(),
                (&raw mut kvh).cast::<c_void>(),
                (&raw mut scale).cast::<c_void>(),
                (&raw mut mode).cast::<c_void>(),
                (&raw mut aux).cast::<c_void>(),
            ];
            let cfg = LaunchConfig {
                grid: [args.q_len.div_ceil(64), args.q_heads, 1],
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }
        if args.head_dim == 128 || args.head_dim == 64 {
            let sym = if args.head_dim == 128 {
                c"ion_flash_attn_mma_d128_bf16"
            } else {
                c"ion_flash_attn_mma_d64_bf16"
            };
            let func = self.diffusion.function(sym)?;
            let mut params = [
                (&raw mut q).cast::<c_void>(),
                (&raw mut k).cast::<c_void>(),
                (&raw mut v).cast::<c_void>(),
                (&raw mut out).cast::<c_void>(),
                (&raw mut ql).cast::<c_void>(),
                (&raw mut kvl).cast::<c_void>(),
                (&raw mut qh).cast::<c_void>(),
                (&raw mut kvh).cast::<c_void>(),
                (&raw mut scale).cast::<c_void>(),
                (&raw mut mode).cast::<c_void>(),
                (&raw mut aux).cast::<c_void>(),
            ];
            let cfg = LaunchConfig {
                grid: [args.q_len.div_ceil(128), args.q_heads, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            };
            unsafe { func.launch(stream, cfg, &mut params)? };
            return Ok(());
        }
        let func = self.diffusion.function(c"ion_dense_sdpa_bf16")?;
        let mut params = [
            (&raw mut q).cast::<c_void>(),
            (&raw mut k).cast::<c_void>(),
            (&raw mut v).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut ql).cast::<c_void>(),
            (&raw mut kvl).cast::<c_void>(),
            (&raw mut qh).cast::<c_void>(),
            (&raw mut kvh).cast::<c_void>(),
            (&raw mut hd).cast::<c_void>(),
            (&raw mut scale).cast::<c_void>(),
            (&raw mut mode).cast::<c_void>(),
            (&raw mut aux).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [args.q_len.div_ceil(16), args.q_heads, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Runs Blackwell/Ada FP8 Tensor-Core FlashAttention (SageAttention2-style) for `head_dim = 128`.
    /// Returns `Ok(false)` if transient scratch cannot be allocated (falling back cleanly to BF16 FA2).
    unsafe fn try_dense_sdpa_fp8_d128(
        &self,
        stream: &Stream,
        args: &DenseSdpaArgs,
        mode: u32,
        aux: u32,
        workspace: Option<&DiTSdpaWorkspace>,
    ) -> Result<bool> {
        let f_fa = match self.diffusion.function(c"ion_flash_attn_fp8_d128") {
            Ok(func) => func,
            Err(HalError::Driver {
                code: CUDA_ERROR_NOT_FOUND,
                ..
            }) => return Ok(false),
            Err(err) => return Err(err.into()),
        };
        let num_tiles = args.kv_len.div_ceil(32) as usize;
        let kv_heads = args.kv_heads as usize;
        if let Some(workspace) = workspace {
            let Some(scratch) = workspace
                .scratch
                .as_ref()
                .filter(|s| s.fits(kv_heads, num_tiles))
            else {
                return Ok(false);
            };
            unsafe { self.launch_dense_sdpa_fp8_d128(stream, args, mode, aux, f_fa, scratch)? };
            return Ok(true);
        }
        let mut guard = self.sage_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|s| !s.fits(kv_heads, num_tiles)) {
            if let Some(scratch) = guard.as_mut() {
                scratch.finish()?;
            }
            *guard = None;
            match SageScratch::allocate(kv_heads, num_tiles) {
                Ok(s) => *guard = Some(s),
                Err(_) => return Ok(false),
            }
        }
        let scratch = guard.as_mut().expect("just initialized");
        scratch.wait_in(stream)?;
        let launched =
            unsafe { self.launch_dense_sdpa_fp8_d128(stream, args, mode, aux, f_fa, scratch) };
        let recorded = scratch.record_use(stream);
        launched?;
        recorded?;
        Ok(true)
    }

    unsafe fn launch_dense_sdpa_fp8_d128(
        &self,
        stream: &Stream,
        args: &DenseSdpaArgs,
        mut mode: u32,
        mut aux: u32,
        f_fa: Function<'_>,
        scratch: &SageScratch,
    ) -> Result<()> {
        let (k_fp8, v_fp8_t, k_scales, k_mean, v_amax) = scratch.ptrs();
        let mut num_tiles = args.kv_len.div_ceil(32);

        let mean_bytes = args.kv_heads as usize * 128 * 4;
        unsafe {
            k_mean.zero_async(mean_bytes, stream)?;
            v_amax.zero_async(mean_bytes, stream)?;
        }

        let (mut q, mut k, mut v, mut out) = (args.q.0, args.k.0, args.v.0, args.out.0);
        let (mut k_fp8_p, mut v_fp8_p, mut k_sc_p, mut k_mean_p, mut v_amax_p) =
            (k_fp8.0, v_fp8_t.0, k_scales.0, k_mean.0, v_amax.0);
        let (mut ql, mut kvl, mut qh, mut kvh, mut scale) = (
            args.q_len,
            args.kv_len,
            args.q_heads,
            args.kv_heads,
            args.scale,
        );
        let chunks = args.kv_len.div_ceil(2048).clamp(1, 16);

        // Pass 1a: K channel mean
        let f_kmean = self.diffusion.function(c"ion_sage_k_mean_d128")?;
        let mut p_kmean = [
            (&raw mut k).cast::<c_void>(),
            (&raw mut k_mean_p).cast::<c_void>(),
            (&raw mut kvl).cast::<c_void>(),
            (&raw mut kvh).cast::<c_void>(),
        ];
        unsafe {
            f_kmean.launch(
                stream,
                LaunchConfig {
                    grid: [args.kv_heads, chunks, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut p_kmean,
            )?;
        }

        // Pass 1b: K smooth + per-32-key-tile FP8 quantize
        let f_kq = self.diffusion.function(c"ion_sage_quantize_k_fp8_d128")?;
        let mut p_kq = [
            (&raw mut k).cast::<c_void>(),
            (&raw mut k_mean_p).cast::<c_void>(),
            (&raw mut k_fp8_p).cast::<c_void>(),
            (&raw mut k_sc_p).cast::<c_void>(),
            (&raw mut kvl).cast::<c_void>(),
            (&raw mut kvh).cast::<c_void>(),
            (&raw mut num_tiles).cast::<c_void>(),
        ];
        unsafe {
            f_kq.launch(
                stream,
                LaunchConfig {
                    grid: [num_tiles, args.kv_heads, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut p_kq,
            )?;
        }

        // Pass 2a: V per-channel amax
        let f_vam = self.diffusion.function(c"ion_sage_v_amax_d128")?;
        let mut p_vam = [
            (&raw mut v).cast::<c_void>(),
            (&raw mut v_amax_p).cast::<c_void>(),
            (&raw mut kvl).cast::<c_void>(),
            (&raw mut kvh).cast::<c_void>(),
        ];
        unsafe {
            f_vam.launch(
                stream,
                LaunchConfig {
                    grid: [args.kv_heads, chunks, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut p_vam,
            )?;
        }

        // Pass 2b: V per-channel FP8 quantize + tile transpose
        let f_vq = self
            .diffusion
            .function(c"ion_sage_quantize_v_trans_fp8_d128")?;
        let mut p_vq = [
            (&raw mut v).cast::<c_void>(),
            (&raw mut v_amax_p).cast::<c_void>(),
            (&raw mut v_fp8_p).cast::<c_void>(),
            (&raw mut kvl).cast::<c_void>(),
            (&raw mut kvh).cast::<c_void>(),
            (&raw mut num_tiles).cast::<c_void>(),
        ];
        unsafe {
            f_vq.launch(
                stream,
                LaunchConfig {
                    grid: [num_tiles, args.kv_heads, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut p_vq,
            )?;
        }

        // Pass 3: FP8 Tensor-Core FlashAttention
        let mut p_fa = [
            (&raw mut q).cast::<c_void>(),
            (&raw mut k_fp8_p).cast::<c_void>(),
            (&raw mut k_sc_p).cast::<c_void>(),
            (&raw mut v_fp8_p).cast::<c_void>(),
            (&raw mut v_amax_p).cast::<c_void>(),
            (&raw mut out).cast::<c_void>(),
            (&raw mut ql).cast::<c_void>(),
            (&raw mut kvl).cast::<c_void>(),
            (&raw mut qh).cast::<c_void>(),
            (&raw mut kvh).cast::<c_void>(),
            (&raw mut scale).cast::<c_void>(),
            (&raw mut mode).cast::<c_void>(),
            (&raw mut aux).cast::<c_void>(),
        ];
        unsafe {
            f_fa.launch(
                stream,
                LaunchConfig {
                    grid: [args.q_len.div_ceil(128), args.q_heads, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut p_fa,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// `out` must hold at least `n` F32 values.
    pub unsafe fn philox_randn_f32(
        &self,
        stream: &Stream,
        out: DevicePtr,
        n: u64,
        seed: u64,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_philox_randn_f32")?;
        let (mut out_p, mut n_val, mut seed_val) = (out.0, n, seed);
        let mut params = [
            (&raw mut out_p).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
            (&raw mut seed_val).cast::<c_void>(),
        ];
        let pairs = n.div_ceil(2);
        let cfg = LaunchConfig {
            grid: [pairs.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// # Safety
    /// `sample`, `v_cond`, and optional `v_uncond` must hold `n` F32 values.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flow_euler_step_f32(
        &self,
        stream: &Stream,
        sample: DevicePtr,
        v_cond: DevicePtr,
        v_uncond: Option<DevicePtr>,
        guidance_scale: f32,
        dt: f32,
        n: u64,
    ) -> Result<()> {
        let func = self.diffusion.function(c"ion_flow_euler_step_f32")?;
        let (mut s, mut vc, mut vu) = (sample.0, v_cond.0, v_uncond.map_or(0, |p| p.0));
        let (mut g, mut dt_val, mut n_val) = (guidance_scale, dt, n);
        let mut params = [
            (&raw mut s).cast::<c_void>(),
            (&raw mut vc).cast::<c_void>(),
            (&raw mut vu).cast::<c_void>(),
            (&raw mut g).cast::<c_void>(),
            (&raw mut dt_val).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    #[doc = "# Safety\nEach device pointer must remain valid for n elements until the stream completes."]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dit_euler_step(
        &self,
        stream: &Stream,
        sample: DevicePtr,
        velocity: DevicePtr,
        uncond: Option<DevicePtr>,
        mut guidance: f32,
        mut dt: f32,
        preview: Option<DevicePtr>,
        mut preview_dt: f32,
        mut n: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let func = self.diffusion.function(c"ion_dit_euler_step")?;
        let (mut sample, mut velocity) = (sample.0, velocity.0);
        let mut uncond = uncond.map_or(0, |ptr| ptr.0);
        let mut preview = preview.map_or(0, |ptr| ptr.0);
        let mut params = [
            (&raw mut sample).cast::<c_void>(),
            (&raw mut velocity).cast::<c_void>(),
            (&raw mut uncond).cast::<c_void>(),
            (&raw mut guidance).cast::<c_void>(),
            (&raw mut dt).cast::<c_void>(),
            (&raw mut preview).cast::<c_void>(),
            (&raw mut preview_dt).cast::<c_void>(),
            (&raw mut n).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Computes `out[i] = a[i] - b[i]` in BF16.
    ///
    /// # Safety
    /// Buffers must hold at least `n` BF16 elements until `stream` completes.
    pub unsafe fn sub_bf16(
        &self,
        stream: &Stream,
        a: DevicePtr,
        b: DevicePtr,
        out: DevicePtr,
        n: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let func = self.diffusion.function(c"ion_sub_bf16")?;
        let (mut ap, mut bp, mut op, mut n_val) = (a.0, b.0, out.0, n);
        let mut params = [
            (&raw mut ap).cast::<c_void>(),
            (&raw mut bp).cast::<c_void>(),
            (&raw mut op).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Reduces `sum(|a - b|)` into `sums_f32[0]` and `sum(|b|)` into `sums_f32[1]` on GPU.
    ///
    /// # Safety
    /// `a`/`b` must hold `n` BF16 elements and `sums_f32` must hold 2 F32 floats.
    pub unsafe fn l1_diff_bf16(
        &self,
        stream: &Stream,
        a: DevicePtr,
        b: DevicePtr,
        sums_f32: DevicePtr,
        n: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        unsafe {
            sums_f32.zero_async(8, stream)?;
        }
        let func = self.diffusion.function(c"ion_l1_diff_bf16")?;
        let (mut ap, mut bp, mut sp, mut n_val) = (a.0, b.0, sums_f32.0, n);
        let mut params = [
            (&raw mut ap).cast::<c_void>(),
            (&raw mut bp).cast::<c_void>(),
            (&raw mut sp).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let blocks = n.div_ceil(1024).clamp(1, 256) as u32;
        let cfg = LaunchConfig {
            grid: [blocks, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// In-place row softmax on `x[rows, cols]` BF16 with pre-scale `scale`.
    ///
    /// # Safety
    /// `x` must hold `rows * cols` BF16 elements until `stream` completes.
    pub unsafe fn softmax_rows_bf16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        rows: u32,
        cols: u32,
        scale: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let func = self.diffusion.function(c"ion_softmax_rows_bf16")?;
        let (mut xp, mut r, mut c, mut sc) = (x.0, rows, cols, scale);
        let mut params = [
            (&raw mut xp).cast::<c_void>(),
            (&raw mut r).cast::<c_void>(),
            (&raw mut c).cast::<c_void>(),
            (&raw mut sc).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [rows, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Elementwise SiLU `out[i] = silu(x[i])` in BF16 (`out` may alias `x`).
    ///
    /// # Safety
    /// `x` and `out` must hold at least `n` BF16 elements until `stream` completes.
    pub unsafe fn silu_bf16(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        n: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let func = self.diffusion.function(c"ion_silu_bf16")?;
        let (mut xp, mut op, mut n_val) = (x.0, out.0, n);
        let mut params = [
            (&raw mut xp).cast::<c_void>(),
            (&raw mut op).cast::<c_void>(),
            (&raw mut n_val).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [n.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }

    /// Concatenates `a[rows, cols_a]` and `b[rows, cols_b]` along columns into
    /// `out[rows, cols_a + cols_b]` in BF16.
    ///
    /// # Safety
    /// Buffers must hold the specified BF16 shapes until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn concat_cols_bf16(
        &self,
        stream: &Stream,
        a: DevicePtr,
        b: DevicePtr,
        out: DevicePtr,
        rows: u32,
        cols_a: u32,
        cols_b: u32,
    ) -> Result<()> {
        let total = (rows as u64) * ((cols_a as u64) + (cols_b as u64));
        if total == 0 {
            return Ok(());
        }
        let func = self.diffusion.function(c"ion_concat_cols_bf16")?;
        let (mut ap, mut bp, mut op) = (a.0, b.0, out.0);
        let (mut r, mut ca, mut cb) = (rows, cols_a, cols_b);
        let mut params = [
            (&raw mut ap).cast::<c_void>(),
            (&raw mut bp).cast::<c_void>(),
            (&raw mut op).cast::<c_void>(),
            (&raw mut r).cast::<c_void>(),
            (&raw mut ca).cast::<c_void>(),
            (&raw mut cb).cast::<c_void>(),
        ];
        let cfg = LaunchConfig {
            grid: [total.div_ceil(BLOCK_1D as u64) as u32, 1, 1],
            block: [BLOCK_1D, 1, 1],
            shared_mem_bytes: 0,
        };
        unsafe { func.launch(stream, cfg, &mut params)? };
        Ok(())
    }
}
