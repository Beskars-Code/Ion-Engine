//! Row-chunked Tensor-Core linear executor for diffusion, vision, and VLM layers.
//!
//! Handles BF16, FP16, F32, per-tensor FP8 (`qwen-image-2.1`), per-channel INT8
//! plus optional Regular-Hadamard `convrot` (`qwen3vl-8b`), ComfyUI NVFP4-AWQ
//! (`qwen3vl-32b`), Sfumato NVFP4 plus SmoothQuant and Rank-32 BF16 SVDQuant
//! (`minimax-h3`), and runtime LoRA deltas in bounded disjoint scratch arenas.

use std::ffi::c_void;
use std::sync::OnceLock;

use ion_hal::{
    CublasLt, DevicePtr, DiscreteVramArena, LaunchConfig, MemoryBackend, Module, Region, Stream,
};

use crate::error::{KernelError, Result};
use crate::images;
use crate::ops::KernelOps;

const SCRATCH_DEQUANT_BYTES: usize = 64 << 20;
const SCRATCH_ACT_BYTES: usize = 32 << 20;
const SCRATCH_LORA_MID_BYTES: usize = 32 << 20;
const FP8_SCALARS_BYTES: usize = 256;

fn force_fp8_dequant() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("ION_FP8_DEQUANT")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

fn force_nvfp4_dequant() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("ION_NVFP4_DEQUANT")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Quantized or dense weight descriptor for one media projection.
#[derive(Clone, Copy, Debug)]
pub enum MediaWeightEncoding {
    Bf16,
    Fp16,
    F32,
    Fp8Tensorwise {
        scale: f32,
    },
    Int8Channelwise {
        scales: DevicePtr,
        convrot_256: bool,
    },
    Nvfp4 {
        scales: DevicePtr,
        tensor_scale: f32,
        /// Swap high/low 4-bit nibbles on GPU (true for ComfyUI NVFP4-AWQ, false for Sfumato).
        nibble_swap: bool,
        /// Optional SmoothQuant (`smooth_scale`, divide) or AWQ (`pre_quant_scale`, multiply).
        input_scale: Option<(DevicePtr, bool)>,
        /// Optional Rank-R BF16 SVDQuant residual branch (`lora_down [r, in]`, `lora_up [out, r]`).
        svd_branch: Option<LoraBranch>,
    },
}

/// Optional BF16 low-rank branch `y[:, col_offset..col_offset+out] += scale * (x @ a^T) @ b^T`.
#[derive(Clone, Copy, Debug)]
pub struct LoraBranch {
    pub a: DevicePtr,
    pub b: DevicePtr,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub col_offset: usize,
    pub scale: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MediaLinearWeight {
    pub out_features: usize,
    pub in_features: usize,
    pub data: DevicePtr,
    pub bias_bf16: Option<DevicePtr>,
    pub bias_f32: Option<DevicePtr>,
    pub encoding: MediaWeightEncoding,
}

#[derive(Clone, Copy)]
pub struct ScaledMediaWeight {
    pub weight: MediaLinearWeight,
    pub output_scales: Option<DevicePtr>,
}

impl From<&MediaLinearWeight> for ScaledMediaWeight {
    fn from(weight: &MediaLinearWeight) -> Self {
        Self {
            weight: *weight,
            output_scales: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputTransform {
    None,
    ConvRot,
    ChannelScale(DevicePtr, bool),
    Fp8,
    Nvfp4 {
        scale: Option<(DevicePtr, bool)>,
        residual: bool,
    },
}

struct PackedNvfp4 {
    codes: DevicePtr,
    scales: DevicePtr,
    row_scales: DevicePtr,
    residual: bool,
}

type Projection<'a> = (ScaledMediaWeight, DevicePtr, &'a [LoraBranch]);

/// Reusable scratch + `cuBLASLt` runner for media/VLM linear projections.
pub struct MediaLinearRunner {
    cublas: CublasLt,
    dense_a4: Option<Module>,
    _arena: DiscreteVramArena,
    dequant_buf: Region,
    act_buf: Region,
    lora_mid_buf: Region,
    /// 256-byte scratch holding `[amax_f32 @ 0, act_scale_f32 @ 64, one_f32 @ 128]`.
    fp8_scalars: Region,
}

impl MediaLinearRunner {
    pub fn new() -> Result<Self> {
        let cublas = CublasLt::new()?;
        let dense_a4 = images::load_embedded("dense_a4").ok();
        let total = SCRATCH_DEQUANT_BYTES
            + SCRATCH_ACT_BYTES
            + SCRATCH_LORA_MID_BYTES
            + FP8_SCALARS_BYTES
            + 4096;
        let mut arena = DiscreteVramArena::new(total)?;
        let dequant_buf = arena.reserve(SCRATCH_DEQUANT_BYTES, 256)?;
        let act_buf = arena.reserve(SCRATCH_ACT_BYTES, 256)?;
        let lora_mid_buf = arena.reserve(SCRATCH_LORA_MID_BYTES, 256)?;
        let fp8_scalars = arena.reserve(FP8_SCALARS_BYTES, 256)?;
        fp8_scalars
            .subregion(128, 4)?
            .write_from_host(&1.0f32.to_le_bytes())?;
        Ok(Self {
            cublas,
            dense_a4,
            _arena: arena,
            dequant_buf,
            act_buf,
            lora_mid_buf,
            fp8_scalars,
        })
    }

    pub fn cublas(&self) -> &CublasLt {
        &self.cublas
    }

    /// Computes `y[tokens, out] = x[tokens, in] @ W^T + bias + sum(loras)` in BF16.
    ///
    /// Automatically chunks along the token dimension so transformed activations
    /// and low-rank intermediates always stay inside their disjoint 32 MiB scratch
    /// arenas regardless of sequence length.
    ///
    /// # Safety
    /// All device pointers in `w`, `loras`, `x`, and `y` must be valid until `stream` finishes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        w: impl Into<ScaledMediaWeight>,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
        loras: &[LoraBranch],
    ) -> Result<()> {
        unsafe { self.forward_shared(ops, stream, x, tokens, &[(w.into(), y, loras)]) }
    }

    /// Projects three weight matrices sharing the same input activation `x` (`to_q`, `to_k`, `to_v`).
    ///
    /// # Safety
    /// All pointers must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_triple_shared_x(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: DevicePtr,
        tokens: usize,
        w0: impl Into<ScaledMediaWeight>,
        y0: DevicePtr,
        l0: &[LoraBranch],
        w1: impl Into<ScaledMediaWeight>,
        y1: DevicePtr,
        l1: &[LoraBranch],
        w2: impl Into<ScaledMediaWeight>,
        y2: DevicePtr,
        l2: &[LoraBranch],
    ) -> Result<()> {
        unsafe {
            self.forward_shared(
                ops,
                stream,
                x,
                tokens,
                &[
                    (w0.into(), y0, l0),
                    (w1.into(), y1, l1),
                    (w2.into(), y2, l2),
                ],
            )
        }
    }

    #[doc = "# Safety
Projection weights, input and distinct outputs must remain valid until the stream completes."]
    pub unsafe fn forward_pair_shared_x(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: DevicePtr,
        tokens: usize,
        first: (impl Into<ScaledMediaWeight>, DevicePtr, &[LoraBranch]),
        second: (impl Into<ScaledMediaWeight>, DevicePtr, &[LoraBranch]),
    ) -> Result<()> {
        let (w0, y0, l0) = first;
        let (w1, y1, l1) = second;
        unsafe {
            self.forward_shared(
                ops,
                stream,
                x,
                tokens,
                &[(w0.into(), y0, l0), (w1.into(), y1, l1)],
            )
        }
    }

    unsafe fn forward_shared(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        x: DevicePtr,
        tokens: usize,
        projections: &[Projection<'_>],
    ) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        let first = &projections[0].0.weight;
        let in_features = first.in_features;
        let transform = self.input_transform(first);
        if projections[1..].iter().any(|(w, _, _)| {
            w.weight.in_features != in_features || self.input_transform(&w.weight) != transform
        }) {
            for &(weight, out, loras) in projections {
                unsafe { self.forward(ops, stream, weight, x, out, tokens, loras)? };
            }
            return Ok(());
        }

        let mut max_rank = 0usize;
        for &(scaled, _, loras) in projections {
            let w = &scaled.weight;
            if w.in_features == 0 || w.out_features == 0 {
                return Err(KernelError::InvalidArgs(format!(
                    "zero linear dimension ({}x{})",
                    w.out_features, w.in_features
                )));
            }
            for branch in svd_branch(w).iter().chain(loras) {
                validate_lora_branch(branch, w)?;
                max_rank = max_rank.max(branch.rank);
            }
            if tokens
                .checked_mul(w.out_features)
                .and_then(|n| n.checked_mul(2))
                .is_none()
            {
                return Err(KernelError::InvalidArgs(
                    "linear output size overflow".into(),
                ));
            }
        }
        let in_row_bytes = in_features
            .checked_mul(2)
            .ok_or_else(|| KernelError::InvalidArgs("linear input row size overflow".into()))?;
        let mut chunk_tokens = tokens;
        if matches!(
            transform,
            InputTransform::ConvRot
                | InputTransform::ChannelScale(..)
                | InputTransform::Nvfp4 { scale: Some(_), .. }
        ) {
            chunk_tokens = chunk_tokens.min(SCRATCH_ACT_BYTES / in_row_bytes);
        }
        match transform {
            InputTransform::Fp8 => {
                chunk_tokens = chunk_tokens.min((SCRATCH_ACT_BYTES / in_features) & !15);
            }
            InputTransform::Nvfp4 { .. } => {
                let packed_bytes_per_row = in_features + in_features / 8 + 4;
                chunk_tokens =
                    chunk_tokens.min((SCRATCH_DEQUANT_BYTES - 1024) / packed_bytes_per_row);
            }
            _ => {}
        }
        if max_rank != 0 {
            let rank_row_bytes = max_rank
                .checked_mul(2)
                .ok_or_else(|| KernelError::InvalidArgs("LoRA rank byte overflow".into()))?;
            chunk_tokens = chunk_tokens.min(SCRATCH_LORA_MID_BYTES / rank_row_bytes);
        }
        if chunk_tokens == 0 {
            return Err(KernelError::InvalidArgs(
                "one media projection row exceeds scratch capacity".into(),
            ));
        }

        for start in (0..tokens).step_by(chunk_tokens) {
            let n = (tokens - start).min(chunk_tokens);
            let x_off = start
                .checked_mul(in_row_bytes)
                .ok_or_else(|| KernelError::InvalidArgs("linear input offset overflow".into()))?;
            let x = x.offset(x_off);
            let x_eff = unsafe { self.prepare_input(ops, stream, first, x, n)? };
            let nvfp4 = match transform {
                InputTransform::Nvfp4 { residual, .. } => {
                    Some(unsafe { self.pack_nvfp4(stream, x_eff, n, in_features, residual)? })
                }
                _ => None,
            };
            if transform == InputTransform::Fp8 {
                let x_fp8 = self.act_buf.device_ptr();
                let amax = self.fp8_scalars.device_ptr();
                let elements = n * in_features;
                let pad = (n.next_multiple_of(16) - n) * in_features;
                unsafe {
                    ops.quantize_bf16_to_fp8_e4m3(
                        stream,
                        x,
                        x_fp8,
                        amax,
                        amax.offset(64),
                        elements as u64,
                    )?;
                    x_fp8.offset(elements).zero_async(pad, stream)?;
                }
            }
            for &(scaled, y, loras) in projections {
                let w = &scaled.weight;
                let y = y.offset(start * w.out_features * 2);
                unsafe {
                    let used_native = match (&nvfp4, transform) {
                        (Some(packed), _) => {
                            self.matmul_nvfp4(ops, stream, w, packed, y, n)?;
                            true
                        }
                        (_, InputTransform::Fp8) => self.matmul_fp8(stream, w, y, n)?,
                        _ => false,
                    };
                    if !used_native {
                        self.matmul_base(ops, stream, w, x_eff, y, n)?;
                    }
                    if let Some(scales) = scaled.output_scales {
                        ops.channel_scale_bf16(
                            stream,
                            y,
                            scales,
                            y,
                            n as u32,
                            w.out_features as u32,
                            false,
                        )?;
                    }
                    if let Some(branch) = svd_branch(w) {
                        self.apply_lora(stream, &branch, x_eff, y, n, in_features, w.out_features)?;
                    }
                    for branch in loras {
                        self.apply_lora(stream, branch, x, y, n, in_features, w.out_features)?;
                    }
                    if w.bias_bf16.is_some() || w.bias_f32.is_some() {
                        ops.bias_add_bf16(
                            stream,
                            y,
                            w.bias_bf16,
                            w.bias_f32,
                            n as u32,
                            w.out_features as u32,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn input_transform(&self, w: &MediaLinearWeight) -> InputTransform {
        match w.encoding {
            MediaWeightEncoding::Fp8Tensorwise { .. }
                if !force_fp8_dequant()
                    && w.in_features > 0
                    && w.in_features % 16 == 0
                    && w.in_features <= SCRATCH_ACT_BYTES / 16
                    && w.out_features > 0
                    && w.out_features % 16 == 0
                    && w.out_features <= SCRATCH_DEQUANT_BYTES / 32
                    && w.data.0 % 16 == 0 =>
            {
                InputTransform::Fp8
            }
            MediaWeightEncoding::Int8Channelwise {
                convrot_256: true, ..
            } => InputTransform::ConvRot,
            MediaWeightEncoding::Nvfp4 {
                input_scale,
                svd_branch,
                nibble_swap,
                ..
            } if self.can_use_native_nvfp4(w)
                && w.in_features < (SCRATCH_DEQUANT_BYTES - 1024) / 2 =>
            {
                InputTransform::Nvfp4 {
                    scale: input_scale,
                    residual: svd_branch.is_none() || nibble_swap,
                }
            }
            MediaWeightEncoding::Nvfp4 {
                input_scale: Some((scale, invert)),
                ..
            } => InputTransform::ChannelScale(scale, invert),
            _ => InputTransform::None,
        }
    }

    unsafe fn matmul_fp8(
        &self,
        stream: &Stream,
        w: &MediaLinearWeight,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<bool> {
        let MediaWeightEncoding::Fp8Tensorwise { scale } = w.encoding else {
            unreachable!()
        };
        let x = self.act_buf.device_ptr();
        let amax = self.fp8_scalars.device_ptr();
        let whole = tokens & !15;
        let tail = tokens - whole;
        let gemm = |n, x, out| unsafe {
            self.cublas.try_gemm_fp8_e4m3_tn_ex(
                stream,
                w.out_features,
                n,
                w.in_features,
                w.data,
                x,
                out,
                w.out_features,
                amax.offset(128),
                amax.offset(64),
                scale,
                0.0,
            )
        };
        if whole != 0 && !gemm(whole, x, y)? {
            return Ok(false);
        }
        if tail != 0 {
            let scratch = self.dequant_buf.device_ptr();
            if !gemm(16, x.offset(whole * w.in_features), scratch)? {
                return Ok(false);
            }
            unsafe {
                y.offset(whole * w.out_features * 2)
                    .copy_from_device_async(scratch, tail * w.out_features * 2, stream)?;
            }
        }
        Ok(true)
    }

    fn can_use_native_nvfp4(&self, w: &MediaLinearWeight) -> bool {
        let MediaWeightEncoding::Nvfp4 { scales, .. } = w.encoding else {
            return false;
        };
        self.dense_a4.is_some()
            && !force_nvfp4_dequant()
            && w.in_features >= 64
            && w.in_features % 64 == 0
            && w.out_features >= 16
            && w.out_features % 16 == 0
            && w.data.0 % 16 == 0
            && scales.0 % 4 == 0
    }

    unsafe fn pack_nvfp4(
        &self,
        stream: &Stream,
        x: DevicePtr,
        tokens: usize,
        in_features: usize,
        residual: bool,
    ) -> Result<PackedNvfp4> {
        let module = self.dense_a4.as_ref().expect("native NVFP4 module loaded");
        let passes = if residual { 2 } else { 1 };
        let code_bytes = (tokens * (in_features / 2) * passes).next_multiple_of(256);
        let scale_bytes = (tokens * (in_features / 16) * passes).next_multiple_of(256);

        let base = self.dequant_buf.device_ptr();
        let x_codes = base;
        let x_scales = base.offset(code_bytes);
        let x_row_scales = base.offset(code_bytes + scale_bytes);

        let pack_fn = module.function(if residual {
            c"ion_pack_a4r"
        } else {
            c"ion_pack_a4"
        })?;
        let (mut x_p, mut xc_p, mut xs_p, mut xt_p) = (x.0, x_codes.0, x_scales.0, x_row_scales.0);
        let (mut m_u32, mut k_u32) = (tokens as u32, in_features as u32);
        let mut pack_params = [
            (&raw mut x_p).cast::<c_void>(),
            (&raw mut xc_p).cast::<c_void>(),
            (&raw mut xs_p).cast::<c_void>(),
            (&raw mut xt_p).cast::<c_void>(),
            (&raw mut m_u32).cast::<c_void>(),
            (&raw mut k_u32).cast::<c_void>(),
        ];
        unsafe {
            pack_fn.launch(
                stream,
                LaunchConfig {
                    grid: [m_u32, 1, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut pack_params,
            )?;
        }

        Ok(PackedNvfp4 {
            codes: x_codes,
            scales: x_scales,
            row_scales: x_row_scales,
            residual,
        })
    }

    unsafe fn matmul_nvfp4(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        w: &MediaLinearWeight,
        packed: &PackedNvfp4,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        let module = self.dense_a4.as_ref().expect("native NVFP4 module loaded");
        let MediaWeightEncoding::Nvfp4 {
            scales,
            tensor_scale,
            nibble_swap,
            ..
        } = w.encoding
        else {
            unreachable!()
        };
        let (mut xc_p, mut xs_p, mut xt_p) = (packed.codes.0, packed.scales.0, packed.row_scales.0);
        let (mut m_u32, mut k_u32) = (tokens as u32, w.in_features as u32);
        let (mut w_p, mut ws_p, mut y_p) = (w.data.0, scales.0, y.0);
        let (mut ts, mut n_u32) = (tensor_scale, w.out_features as u32);
        if !packed.residual {
            let gemm_fn = module.function(c"ion_media_nvfp4_gemm_1pass_bf16")?;
            let mut gemm_params = [
                (&raw mut w_p).cast::<c_void>(),
                (&raw mut ws_p).cast::<c_void>(),
                (&raw mut ts).cast::<c_void>(),
                (&raw mut xc_p).cast::<c_void>(),
                (&raw mut xs_p).cast::<c_void>(),
                (&raw mut xt_p).cast::<c_void>(),
                (&raw mut y_p).cast::<c_void>(),
                (&raw mut m_u32).cast::<c_void>(),
                (&raw mut n_u32).cast::<c_void>(),
                (&raw mut k_u32).cast::<c_void>(),
            ];
            unsafe {
                gemm_fn.launch(
                    stream,
                    LaunchConfig {
                        grid: [n_u32.div_ceil(128), m_u32.div_ceil(64), 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &mut gemm_params,
                )?;
            }
            return Ok(());
        }

        let (gemm_fn, tile_width) = if tokens >= 128
            && w.out_features >= 128
            && w.in_features >= 1024
            && let Ok(function) = ops
                .quant_media
                .function(c"ion_media_nvfp4_gemm_pipelined_bf16")
        {
            (function, 128)
        } else {
            (module.function(c"ion_media_nvfp4_gemm_bf16")?, 64)
        };
        let mut swap_u32 = u32::from(nibble_swap);
        let mut gemm_params = [
            (&raw mut w_p).cast::<c_void>(),
            (&raw mut ws_p).cast::<c_void>(),
            (&raw mut ts).cast::<c_void>(),
            (&raw mut xc_p).cast::<c_void>(),
            (&raw mut xs_p).cast::<c_void>(),
            (&raw mut xt_p).cast::<c_void>(),
            (&raw mut y_p).cast::<c_void>(),
            (&raw mut m_u32).cast::<c_void>(),
            (&raw mut n_u32).cast::<c_void>(),
            (&raw mut k_u32).cast::<c_void>(),
            (&raw mut swap_u32).cast::<c_void>(),
        ];
        unsafe {
            gemm_fn.launch(
                stream,
                LaunchConfig {
                    grid: [n_u32.div_ceil(tile_width), m_u32.div_ceil(64), 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut gemm_params,
            )?;
        }
        Ok(())
    }

    unsafe fn prepare_input(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        w: &MediaLinearWeight,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<DevicePtr> {
        let act_ptr = self.act_buf.device_ptr();
        match w.encoding {
            MediaWeightEncoding::Int8Channelwise {
                convrot_256: true, ..
            } => {
                if w.in_features % 256 != 0 {
                    return Err(KernelError::InvalidArgs(format!(
                        "convrot_256 requires in_features divisible by 256, got {}",
                        w.in_features
                    )));
                }
                unsafe {
                    ops.fwht_256_bf16(stream, x, act_ptr, tokens as u32, w.in_features as u32)?;
                }
                Ok(act_ptr)
            }
            MediaWeightEncoding::Nvfp4 {
                input_scale: Some((scale_ptr, invert)),
                ..
            } => {
                unsafe {
                    ops.channel_scale_bf16(
                        stream,
                        x,
                        scale_ptr,
                        act_ptr,
                        tokens as u32,
                        w.in_features as u32,
                        invert,
                    )?;
                }
                Ok(act_ptr)
            }
            _ => Ok(x),
        }
    }

    unsafe fn matmul_base(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        w: &MediaLinearWeight,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        if let MediaWeightEncoding::Bf16 = w.encoding {
            return unsafe {
                self.cublas
                    .gemm_bf16_tn(stream, w.out_features, tokens, w.in_features, w.data, x, y)
                    .map_err(Into::into)
            };
        }
        let row_bytes = w
            .in_features
            .checked_mul(2)
            .ok_or_else(|| KernelError::InvalidArgs("dequant row byte overflow".into()))?;
        let max_rows = SCRATCH_DEQUANT_BYTES / row_bytes;
        if max_rows == 0 {
            return Err(KernelError::InvalidArgs(format!(
                "single weight row ({row_bytes} bytes) exceeds {} byte dequant scratch",
                SCRATCH_DEQUANT_BYTES
            )));
        }
        let deq_ptr = self.dequant_buf.device_ptr();
        let mut row = 0usize;
        while row < w.out_features {
            let chunk = (w.out_features - row).min(max_rows);
            let alpha = unsafe { self.dequant_chunk(ops, stream, w, deq_ptr, row, chunk)? };
            let y_slice = y.offset(row * 2);
            unsafe {
                self.cublas.gemm_bf16_tn_ex(
                    stream,
                    chunk,
                    tokens,
                    w.in_features,
                    deq_ptr,
                    x,
                    y_slice,
                    w.out_features,
                    alpha,
                    0.0,
                )?;
            }
            row += chunk;
        }
        Ok(())
    }

    unsafe fn dequant_chunk(
        &self,
        ops: &KernelOps,
        stream: &Stream,
        w: &MediaLinearWeight,
        deq_ptr: DevicePtr,
        row: usize,
        chunk: usize,
    ) -> Result<f32> {
        let elems = (chunk as u64) * (w.in_features as u64);
        match w.encoding {
            MediaWeightEncoding::Fp16 => {
                let src = w.data.offset(row * w.in_features * 2);
                unsafe { ops.fp16_to_bf16(stream, src, deq_ptr, elems)? };
                Ok(1.0)
            }
            MediaWeightEncoding::F32 => {
                let src = w.data.offset(row * w.in_features * 4);
                unsafe { ops.f32_to_bf16(stream, src, deq_ptr, elems)? };
                Ok(1.0)
            }
            MediaWeightEncoding::Fp8Tensorwise { scale } => {
                unsafe {
                    ops.fp8_tensorwise_dequant_rows(
                        stream,
                        w.data,
                        1.0,
                        deq_ptr,
                        row as u32,
                        chunk as u32,
                        w.in_features as u32,
                    )?;
                }
                Ok(scale)
            }
            MediaWeightEncoding::Int8Channelwise { scales, .. } => {
                unsafe {
                    ops.int8_channelwise_dequant_rows(
                        stream,
                        w.data,
                        scales,
                        deq_ptr,
                        row as u32,
                        chunk as u32,
                        w.in_features as u32,
                    )?;
                }
                Ok(1.0)
            }
            MediaWeightEncoding::Nvfp4 {
                scales,
                tensor_scale,
                nibble_swap,
                ..
            } => {
                unsafe {
                    ops.nvfp4_dequant_rows(
                        stream,
                        w.data,
                        scales,
                        1.0,
                        deq_ptr,
                        row as u32,
                        chunk as u32,
                        w.in_features as u32,
                        nibble_swap,
                    )?;
                }
                Ok(tensor_scale)
            }
            MediaWeightEncoding::Bf16 => Ok(1.0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn apply_lora(
        &self,
        stream: &Stream,
        lora: &LoraBranch,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
        in_features: usize,
        total_out: usize,
    ) -> Result<()> {
        let mid_ptr = self.lora_mid_buf.device_ptr();
        let y_slice = y.offset(lora.col_offset * 2);
        unsafe {
            self.cublas
                .gemm_bf16_tn(stream, lora.rank, tokens, in_features, lora.a, x, mid_ptr)?;
            self.cublas.gemm_bf16_tn_ex(
                stream,
                lora.out_features,
                tokens,
                lora.rank,
                lora.b,
                mid_ptr,
                y_slice,
                total_out,
                lora.scale,
                1.0,
            )?;
        }
        Ok(())
    }
}

fn svd_branch(w: &MediaLinearWeight) -> Option<LoraBranch> {
    match w.encoding {
        MediaWeightEncoding::Nvfp4 { svd_branch, .. } => svd_branch,
        _ => None,
    }
}

fn validate_lora_branch(lora: &LoraBranch, w: &MediaLinearWeight) -> Result<()> {
    if lora.rank == 0 || lora.out_features == 0 {
        return Err(KernelError::InvalidArgs(format!(
            "LoRA branch has zero dimension (rank={}, out={})",
            lora.rank, lora.out_features
        )));
    }
    if lora.in_features != w.in_features {
        return Err(KernelError::InvalidArgs(format!(
            "LoRA in_features {} does not match projection in_features {}",
            lora.in_features, w.in_features
        )));
    }
    let end = lora
        .col_offset
        .checked_add(lora.out_features)
        .ok_or_else(|| KernelError::InvalidArgs("LoRA col_offset overflow".into()))?;
    if end > w.out_features {
        return Err(KernelError::InvalidArgs(format!(
            "LoRA slice {}..{} exceeds projection out_features {}",
            lora.col_offset, end, w.out_features
        )));
    }
    Ok(())
}
