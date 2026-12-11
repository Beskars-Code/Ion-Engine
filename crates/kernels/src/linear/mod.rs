//! The linear-layer seam. Every projection in the model (attention, DeltaNet,
//! experts, LM head) runs through a [`LinearBackend`] chosen per weight
//! format, so adding a quantization scheme is one new backend.

mod awq;
mod bf16;
mod fp8;
pub mod media;
mod nvfp4;
mod residual_fp4;

pub use awq::Int4Awq;
pub use bf16::Bf16CublasLt;
pub use fp8::Fp8Blockwise;
pub use media::{LoraBranch, MediaLinearRunner, MediaLinearWeight, MediaWeightEncoding};
pub use nvfp4::Nvfp4Gemv;
pub use residual_fp4::DENSE_RESIDUAL_WORKSPACE_BYTES;

use std::cell::{Cell, OnceCell};
use std::rc::Rc;

use ion_hal::{
    CublasLt, DeviceProfile, DevicePtr, DiscreteVramArena, MemoryBackend, Region, SmVersion, Stream,
};

use crate::error::Result;

pub(crate) const PREFILL_GEMM_MIN_TOKENS: usize = 32;
pub(crate) const DEQUANT_SCRATCH_BYTES: usize = 32 << 20;

/// Reusable BF16 dequantization scratch + `cuBLASLt` handle for Tensor-Core prefill
/// inside quantized linear backends (`Nvfp4Gemv`, `Fp8Blockwise`).
pub(crate) struct DequantGemm {
    pub(crate) cublas: CublasLt,
    _arena: DiscreteVramArena,
    pub(crate) bf16_buf: Region,
}

impl DequantGemm {
    pub(crate) fn new() -> Result<Self> {
        let cublas = CublasLt::new()?;
        let mut arena = DiscreteVramArena::new(DEQUANT_SCRATCH_BYTES)?;
        let bf16_buf = arena.reserve(DEQUANT_SCRATCH_BYTES, 256)?;
        Ok(Self {
            cublas,
            _arena: arena,
            bf16_buf,
        })
    }
}

/// Shared single-thread `DequantGemm` handle allowing mixed quantized backends
/// (`Nvfp4Gemv` + `Fp8Blockwise`) to reuse one 32 MiB BF16 scratch buffer and one `cuBLASLt` handle.
#[derive(Clone, Default)]
pub struct SharedDequantGemm(Rc<DequantGemmState>);

#[derive(Default)]
struct DequantGemmState {
    gemm: OnceCell<DequantGemm>,
    fp4_prefill: Cell<bool>,
}

struct Fp4PrefillScope {
    state: Rc<DequantGemmState>,
    previous: bool,
}

impl Drop for Fp4PrefillScope {
    fn drop(&mut self) {
        self.state.fp4_prefill.set(self.previous);
    }
}

impl SharedDequantGemm {
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn scope_fp4_prefill(&self, enabled: bool) -> impl Drop + use<> {
        Fp4PrefillScope {
            state: self.0.clone(),
            previous: self.0.fp4_prefill.replace(enabled),
        }
    }

    pub(crate) fn fp4_prefill_enabled(&self) -> bool {
        self.0.fp4_prefill.get()
    }

    pub(crate) fn get_or_init(&self) -> Option<&DequantGemm> {
        if let Some(pg) = self.0.gemm.get() {
            return Some(pg);
        }
        let created = DequantGemm::new().ok()?;
        let _ = self.0.gemm.set(created);
        self.0.gemm.get()
    }
}

/// On-device weight encoding, including its scale layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    /// Plain BF16.
    Bf16,
    /// FP8 E4M3 with one FP32 scale per 128x128 block (HuggingFace FP8 checkpoints).
    Fp8Block128,
    /// NVFP4: FP4 E2M1 values, one FP8 E4M3 scale per 16 values, one FP32
    /// scale per tensor.
    Nvfp4,
    /// AWQ INT4: groups of 128 along K with an FP16 scale and INT4 zero point.
    Int4Awq,
}

impl WeightFormat {
    /// Storage bytes for a `rows x cols` matrix, scales included.
    pub fn bytes(self, rows: u64, cols: u64) -> u64 {
        let n = rows * cols;
        match self {
            Self::Bf16 => 2 * n,
            Self::Fp8Block128 => n + rows.div_ceil(128) * cols.div_ceil(128) * 4,
            Self::Nvfp4 => n / 2 + n.div_ceil(16) + 4,
            Self::Int4Awq => n / 2 + rows * cols.div_ceil(128) * 2 + rows * cols.div_ceil(128) / 2,
        }
    }

    /// Whether a GPU of this generation has the instructions the format's
    /// kernels need.
    pub fn runs_on(self, sm: SmVersion) -> bool {
        match self {
            Self::Bf16 | Self::Int4Awq => sm.major >= 8,
            Self::Fp8Block128 => sm.has_fp8_tensor_cores(),
            Self::Nvfp4 => sm.has_fp4_tensor_cores(),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8Block128 => "fp8-block128",
            Self::Nvfp4 => "nvfp4",
            Self::Int4Awq => "int4-awq",
        }
    }

    /// Numeric tag shared with CUDA quantized MoE kernels.
    pub fn kernel_tag(self) -> u32 {
        match self {
            Self::Bf16 => 0,
            Self::Fp8Block128 => 1,
            Self::Nvfp4 => 2,
            Self::Int4Awq => 3,
        }
    }
}

/// In-memory arrangement, independent of numeric format and checkpoint shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinearLayout {
    #[default]
    RowMajor,
    /// A 16-row by 32-column tile, with separately allocated weight and scale planes.
    Nvfp4TilePlanes,
    /// Each tile stores 256 bytes of weights followed by its 32 scale bytes.
    Nvfp4TileInterleaved,
}

/// `out_features x in_features` weights resident on the device.
#[derive(Clone, Copy, Debug)]
pub struct LinearWeights {
    pub layout: LinearLayout,
    pub format: WeightFormat,
    pub out_features: usize,
    pub in_features: usize,
    pub data: DevicePtr,
    pub scales: Option<DevicePtr>,
    /// Optional auxiliary metadata (e.g. INT4 AWQ zero-points).
    pub zeros_or_meta: Option<DevicePtr>,
    /// Per-tensor multiplier (NVFP4 `weight_scale_2` or `1.0 / weight_global_scale`; `1.0` for other formats).
    pub tensor_scale: f32,
    /// Upper-half per-tensor multiplier (`rows >= out_features / 2`) for split NVFP4
    /// `gate_proj` + `up_proj` concatenated along rows; equals `tensor_scale` otherwise.
    pub tensor_scale_hi: f32,
}

pub trait LinearBackend {
    fn name(&self) -> &'static str;
    fn format(&self) -> WeightFormat;
    fn supports(&self, device: &DeviceProfile) -> bool {
        self.format().runs_on(device.sm)
    }
    /// Eagerly initializes handles/modules before CUDA Graph capture.
    fn warmup(&self) -> Result<()> {
        Ok(())
    }
    /// Applies cached per-GPU autotuner winners so decode and CUDA Graphs
    /// launch the winning specialized kernel configurations (F23).
    fn configure_autotune(&self, _device: &DeviceProfile, _cache: &crate::autotune::AutotuneCache) {
    }
    /// `y[tokens, out] = x[tokens, in] @ W^T`, BF16 activations, enqueued on `stream`.
    ///
    /// # Safety
    /// `weights.data`, `weights.scales`, `x`, and `y` must point to live
    /// device-accessible allocations large enough for `weights` and `tokens`
    /// until `stream` completes.
    unsafe fn forward(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()>;

    /// Projects two matrices sharing the same activation buffer `x` so quantized
    /// activation backends can pack `x` once instead of twice.
    ///
    /// # Safety
    /// Same lifetime and sizing requirements as `forward` for both weight/output pairs.
    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_pair(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        unsafe {
            self.forward(stream, w1, x, y1, tokens)?;
            self.forward(stream, w2, x, y2, tokens)
        }
    }

    /// Optional fused mixed-format pair projection sharing input `x` (e.g., NVFP4/FP8 HyperConn
    /// `in_down` + BF16 `block_inject`), with optional fused `silu(y1) * silu_scale_y1` when
    /// `silu_scale_y1 > 0.0`. Returns `Ok(true)` if handled, `Ok(false)` to fall back.
    ///
    /// # Safety
    /// Same lifetime and sizing requirements as `forward_pair`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn try_forward_mixed_pair(
        &self,
        _stream: &Stream,
        _w1: &LinearWeights,
        _y1: DevicePtr,
        _w2: &LinearWeights,
        _y2: DevicePtr,
        _x: DevicePtr,
        _tokens: usize,
        _silu_scale_y1: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Projects three matrices sharing the same activation buffer `x` so quantized
    /// activation backends can pack `x` once (e.g. attention Q/K/V projections).
    ///
    /// # Safety
    /// Same lifetime and sizing requirements as `forward` for all three pairs.
    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_triple(
        &self,
        stream: &Stream,
        w1: &LinearWeights,
        y1: DevicePtr,
        w2: &LinearWeights,
        y2: DevicePtr,
        w3: &LinearWeights,
        y3: DevicePtr,
        x: DevicePtr,
        tokens: usize,
    ) -> Result<()> {
        unsafe {
            self.forward_pair(stream, w1, y1, w2, y2, x, tokens)?;
            self.forward(stream, w3, x, y3, tokens)
        }
    }
}

/// Picks the backend for a weight format. New formats register here.
pub fn backend_for(format: WeightFormat) -> Box<dyn LinearBackend> {
    backend_for_shared(format, &SharedDequantGemm::new())
}

/// Picks the backend for a weight format, sharing `shared` across quantized backends.
pub fn backend_for_shared(
    format: WeightFormat,
    shared: &SharedDequantGemm,
) -> Box<dyn LinearBackend> {
    match format {
        WeightFormat::Bf16 => Box::new(Bf16CublasLt::new()),
        WeightFormat::Fp8Block128 => Box::new(Fp8Blockwise::with_shared_dequant(shared.clone())),
        WeightFormat::Nvfp4 => Box::new(Nvfp4Gemv::with_shared_dequant(shared.clone())),
        WeightFormat::Int4Awq => Box::new(Int4Awq::new()),
    }
}
