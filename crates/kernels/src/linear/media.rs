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
        w: &MediaLinearWeight,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
        loras: &[LoraBranch],
    ) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        if w.in_features == 0 || w.out_features == 0 {
            return Err(KernelError::InvalidArgs(format!(
                "zero linear dimension ({}x{})",
                w.out_features, w.in_features
            )));
        }
        let in_row_bytes = w
            .in_features
            .checked_mul(2)
            .ok_or_else(|| KernelError::InvalidArgs("in_features byte overflow".into()))?;
        let out_row_bytes = w
            .out_features
            .checked_mul(2)
            .ok_or_else(|| KernelError::InvalidArgs("out_features byte overflow".into()))?;

        let svd_branch = match w.encoding {
            MediaWeightEncoding::Nvfp4 { svd_branch, .. } => svd_branch,
            _ => None,
        };
        let mut max_rank = 0usize;
        for b in svd_branch.iter().chain(loras.iter()) {
            validate_lora_branch(b, w)?;
            max_rank = max_rank.max(b.rank);
        }

        let use_native_nvfp4 = self.can_use_native_nvfp4(w);
        let use_native_fp8 = matches!(w.encoding, MediaWeightEncoding::Fp8Tensorwise { .. })
            && !force_fp8_dequant()
            && tokens >= 16
            && tokens % 16 == 0
            && w.in_features % 16 == 0
            && w.out_features % 16 == 0;
        let needs_act_scratch = matches!(
            w.encoding,
            MediaWeightEncoding::Int8Channelwise {
                convrot_256: true,
                ..
            } | MediaWeightEncoding::Nvfp4 {
                input_scale: Some(_),
                ..
            }
        );
        let mut chunk_tokens = tokens;
        if needs_act_scratch {
            let max_by_act = SCRATCH_ACT_BYTES / in_row_bytes;
            if max_by_act == 0 {
                return Err(KernelError::InvalidArgs(format!(
                    "single input row ({in_row_bytes} bytes) exceeds {} byte activation scratch",
                    SCRATCH_ACT_BYTES
                )));
            }
            chunk_tokens = chunk_tokens.min(max_by_act);
        } else if use_native_fp8 {
            // Native FP8 activation scratch stores 1 byte per element; keep chunks 16-aligned.
            let max_by_fp8 = (SCRATCH_ACT_BYTES / w.in_features) & !15;
            if max_by_fp8 >= 16 {
                chunk_tokens = chunk_tokens.min(max_by_fp8);
            }
        }
        if use_native_nvfp4 {
            // 2-pass residual FP4 packed activations: `k` bytes values + `k/8` bytes scales + 4 bytes row_scale.
            let packed_per_tok = w.in_features + w.in_features / 8 + 4;
            let max_by_fp4 = SCRATCH_DEQUANT_BYTES.saturating_sub(1024) / packed_per_tok.max(1);
            if max_by_fp4 > 0 {
                chunk_tokens = chunk_tokens.min(max_by_fp4);
            }
        }
        if max_rank > 0 {
            let rank_row_bytes = max_rank
                .checked_mul(2)
                .ok_or_else(|| KernelError::InvalidArgs("LoRA rank byte overflow".into()))?;
            let max_by_lora = SCRATCH_LORA_MID_BYTES / rank_row_bytes;
            if max_by_lora == 0 {
                return Err(KernelError::InvalidArgs(format!(
                    "single LoRA rank row ({rank_row_bytes} bytes) exceeds {} byte LoRA scratch",
                    SCRATCH_LORA_MID_BYTES
                )));
            }
            chunk_tokens = chunk_tokens.min(max_by_lora);
            if use_native_fp8 && chunk_tokens >= 16 {
                chunk_tokens &= !15;
            }
        }

        let mut t0 = 0usize;
        while t0 < tokens {
            let n = (tokens - t0).min(chunk_tokens);
            let x_off = t0
                .checked_mul(in_row_bytes)
                .ok_or_else(|| KernelError::InvalidArgs("x offset overflow".into()))?;
            let y_off = t0
                .checked_mul(out_row_bytes)
                .ok_or_else(|| KernelError::InvalidArgs("y offset overflow".into()))?;
            let x_slice = x.offset(x_off);
            let y_slice = y.offset(y_off);

            let x_eff = unsafe { self.prepare_input(ops, stream, w, x_slice, n)? };
            unsafe { self.matmul_base(ops, stream, w, x_eff, y_slice, n)? };

            if let Some(branch) = &svd_branch {
                // Sfumato SVDQuant branch consumes the SmoothQuant-scaled input `x_eff`.
                unsafe {
                    self.apply_lora(
                        stream,
                        branch,
                        x_eff,
                        y_slice,
                        n,
                        w.in_features,
                        w.out_features,
                    )?;
                }
            }
            for lora in loras {
                unsafe {
                    self.apply_lora(
                        stream,
                        lora,
                        x_slice,
                        y_slice,
                        n,
                        w.in_features,
                        w.out_features,
                    )?;
                }
            }
            if w.bias_bf16.is_some() || w.bias_f32.is_some() {
                unsafe {
                    ops.bias_add_bf16(
                        stream,
                        y_slice,
                        w.bias_bf16,
                        w.bias_f32,
                        n as u32,
                        w.out_features as u32,
                    )?;
                }
            }
            t0 += n;
        }
        Ok(())
    }

    /// Projects three weight matrices sharing the same input activation `x` (`to_q`, `to_k`, `to_v`).
    ///
    /// When all three are native FP8-eligible and share `in_features`, quantizes `x` into FP8 once
    /// per chunk and reuses the quantized activation across all three `cuBLASLt` FP8 GEMMs.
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
        w0: &MediaLinearWeight,
        y0: DevicePtr,
        l0: &[LoraBranch],
        w1: &MediaLinearWeight,
        y1: DevicePtr,
        l1: &[LoraBranch],
        w2: &MediaLinearWeight,
        y2: DevicePtr,
        l2: &[LoraBranch],
    ) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        let weights = [w0, w1, w2];
        let ys = [y0, y1, y2];
        let loras = [l0, l1, l2];

        let in_f = w0.in_features;
        let all_fp8 = !force_fp8_dequant()
            && tokens >= 16
            && tokens % 16 == 0
            && in_f > 0
            && in_f % 16 == 0
            && weights.iter().all(|w| {
                matches!(w.encoding, MediaWeightEncoding::Fp8Tensorwise { .. })
                    && w.in_features == in_f
                    && w.out_features > 0
                    && w.out_features % 16 == 0
            });
        if !all_fp8 {
            for i in 0..3 {
                unsafe { self.forward(ops, stream, weights[i], x, ys[i], tokens, loras[i])? };
            }
            return Ok(());
        }

        let mut max_rank = 0usize;
        for i in 0..3 {
            for b in loras[i] {
                validate_lora_branch(b, weights[i])?;
                max_rank = max_rank.max(b.rank);
            }
        }
        let max_by_fp8 = (SCRATCH_ACT_BYTES / in_f) & !15;
        if max_by_fp8 < 16 {
            for i in 0..3 {
                unsafe { self.forward(ops, stream, weights[i], x, ys[i], tokens, loras[i])? };
            }
            return Ok(());
        }
        let mut chunk_tokens = tokens.min(max_by_fp8);
        if max_rank > 0 {
            let max_by_lora = SCRATCH_LORA_MID_BYTES / (max_rank * 2);
            if max_by_lora < 16 {
                for i in 0..3 {
                    unsafe { self.forward(ops, stream, weights[i], x, ys[i], tokens, loras[i])? };
                }
                return Ok(());
            }
            chunk_tokens = chunk_tokens.min(max_by_lora) & !15;
        }

        let x_fp8 = self.act_buf.device_ptr();
        let amax_dev = self.fp8_scalars.device_ptr();
        let b_scale_dev = amax_dev.offset(64);
        let one_dev = amax_dev.offset(128);
        let in_row_bytes = in_f * 2;

        let mut t0 = 0usize;
        while t0 < tokens {
            let n = (tokens - t0).min(chunk_tokens);
            let x_slice = x.offset(t0 * in_row_bytes);
            let n_elems = (n as u64) * (in_f as u64);
            unsafe {
                ops.quantize_bf16_to_fp8_e4m3(
                    stream,
                    x_slice,
                    x_fp8,
                    amax_dev,
                    b_scale_dev,
                    n_elems,
                )?;
            }
            for i in 0..3 {
                let w = weights[i];
                let scale = match w.encoding {
                    MediaWeightEncoding::Fp8Tensorwise { scale } => scale,
                    _ => unreachable!(),
                };
                let y_slice = ys[i].offset(t0 * w.out_features * 2);
                let ok = unsafe {
                    self.cublas.try_gemm_fp8_e4m3_tn_ex(
                        stream,
                        w.out_features,
                        n,
                        in_f,
                        w.data,
                        x_fp8,
                        y_slice,
                        w.out_features,
                        one_dev,
                        b_scale_dev,
                        scale,
                        0.0,
                    )?
                };
                if !ok {
                    unsafe { self.matmul_base(ops, stream, w, x_slice, y_slice, n)? };
                }
                for lora in loras[i] {
                    unsafe {
                        self.apply_lora(stream, lora, x_slice, y_slice, n, in_f, w.out_features)?;
                    }
                }
                if w.bias_bf16.is_some() || w.bias_f32.is_some() {
                    unsafe {
                        ops.bias_add_bf16(
                            stream,
                            y_slice,
                            w.bias_bf16,
                            w.bias_f32,
                            n as u32,
                            w.out_features as u32,
                        )?;
                    }
                }
            }
            t0 += n;
        }
        Ok(())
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

    unsafe fn try_matmul_nvfp4_native(
        &self,
        stream: &Stream,
        w: &MediaLinearWeight,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<bool> {
        let Some(module) = &self.dense_a4 else {
            return Ok(false);
        };
        let MediaWeightEncoding::Nvfp4 {
            scales,
            tensor_scale,
            nibble_swap,
            svd_branch,
            ..
        } = w.encoding
        else {
            return Ok(false);
        };
        if !self.can_use_native_nvfp4(w) {
            return Ok(false);
        }
        // Sfumato SVDQuant + SmoothQuant layers (`svd_branch.is_some()` & `!nibble_swap`, MiniMax-H3)
        // are calibrated for 1-pass W4A4 -> dispatch 2-stage cp.async 128x64x128 Blackwell FP4 GEMM.
        let use_1pass = svd_branch.is_some() && !nibble_swap;
        let pass_mul = if use_1pass { 1usize } else { 2usize };
        let code_bytes = tokens
            .saturating_mul(w.in_features / 2)
            .saturating_mul(pass_mul)
            .next_multiple_of(256);
        let scale_bytes = tokens
            .saturating_mul(w.in_features / 16)
            .saturating_mul(pass_mul)
            .next_multiple_of(256);
        let row_scale_bytes = tokens.saturating_mul(4).next_multiple_of(256);
        if code_bytes
            .saturating_add(scale_bytes)
            .saturating_add(row_scale_bytes)
            > SCRATCH_DEQUANT_BYTES
        {
            return Ok(false);
        }

        let base = self.dequant_buf.device_ptr();
        let x_codes = base;
        let x_scales = base.offset(code_bytes);
        let x_row_scales = base.offset(code_bytes + scale_bytes);

        let pack_fn = module.function(if use_1pass {
            c"ion_pack_a4"
        } else {
            c"ion_pack_a4r"
        })?;
        let (mut x_p, mut xc_p, mut xs_p, mut xt_p) = (x.0, x_codes.0, x_scales.0, x_row_scales.0);
        let (mut m_u32, mut k_u32) = (tokens as u32, w.in_features as u32);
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

        let (mut w_p, mut ws_p, mut y_p) = (w.data.0, scales.0, y.0);
        let (mut ts, mut n_u32) = (tensor_scale, w.out_features as u32);
        if use_1pass {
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
            return Ok(true);
        }

        let gemm_fn = module.function(c"ion_media_nvfp4_gemm_bf16")?;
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
                    grid: [n_u32.div_ceil(64), m_u32.div_ceil(64), 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &mut gemm_params,
            )?;
        }
        Ok(true)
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
        if matches!(w.encoding, MediaWeightEncoding::Nvfp4 { .. })
            && unsafe { self.try_matmul_nvfp4_native(stream, w, x, y, tokens)? }
        {
            return Ok(());
        }
        if let MediaWeightEncoding::Fp8Tensorwise { scale } = w.encoding
            && !force_fp8_dequant()
            && tokens >= 16
            && tokens % 16 == 0
            && w.in_features % 16 == 0
            && w.out_features % 16 == 0
            && tokens.saturating_mul(w.in_features) <= SCRATCH_ACT_BYTES
        {
            let x_fp8 = self.act_buf.device_ptr();
            let amax_dev = self.fp8_scalars.device_ptr();
            let b_scale_dev = amax_dev.offset(64);
            let one_dev = amax_dev.offset(128);
            let n_elems = (tokens as u64) * (w.in_features as u64);
            unsafe {
                ops.quantize_bf16_to_fp8_e4m3(stream, x, x_fp8, amax_dev, b_scale_dev, n_elems)?;
                if self.cublas.try_gemm_fp8_e4m3_tn_ex(
                    stream,
                    w.out_features,
                    tokens,
                    w.in_features,
                    w.data,
                    x_fp8,
                    y,
                    w.out_features,
                    one_dev,
                    b_scale_dev,
                    scale,
                    0.0,
                )? {
                    return Ok(());
                }
            }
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
