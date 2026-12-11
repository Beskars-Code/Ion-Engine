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

#[derive(Clone, Default)]
pub struct SharedDequantGemm(Rc<DequantGemmState>);

#[derive(Default)]
struct DequantGemmState {
    gemm: OnceCell<DequantGemm>,
    fp4_prefill_rows: Cell<usize>,
}

struct Fp4PrefillScope {
    state: Rc<DequantGemmState>,
    previous: usize,
}

impl Drop for Fp4PrefillScope {
    fn drop(&mut self) {
        self.state.fp4_prefill_rows.set(self.previous);
    }
}

impl SharedDequantGemm {
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn scope_fp4_prefill(&self, rows: usize) -> impl Drop + use<> {
        Fp4PrefillScope {
            state: self.0.clone(),
            previous: self.0.fp4_prefill_rows.replace(rows),
        }
    }

    pub(crate) fn fp4_prefill_rows(&self) -> usize {
        self.0.fp4_prefill_rows.get()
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    Bf16,
    Fp8Block128,
    Nvfp4,
    Int4Awq,
}

impl WeightFormat {
    pub fn bytes(self, rows: u64, cols: u64) -> u64 {
        let n = rows * cols;
        match self {
            Self::Bf16 => 2 * n,
            Self::Fp8Block128 => n + rows.div_ceil(128) * cols.div_ceil(128) * 4,
            Self::Nvfp4 => n / 2 + n.div_ceil(16) + 4,
            Self::Int4Awq => n / 2 + rows * cols.div_ceil(128) * 2 + rows * cols.div_ceil(128) / 2,
        }
    }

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

    pub fn kernel_tag(self) -> u32 {
        match self {
            Self::Bf16 => 0,
            Self::Fp8Block128 => 1,
            Self::Nvfp4 => 2,
            Self::Int4Awq => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinearLayout {
    #[default]
    RowMajor,
    Nvfp4TilePlanes,
    Nvfp4TileInterleaved,
}

#[derive(Clone, Copy, Debug)]
pub struct LinearWeights {
    pub layout: LinearLayout,
    pub format: WeightFormat,
    pub out_features: usize,
    pub in_features: usize,
    pub data: DevicePtr,
    pub scales: Option<DevicePtr>,
    pub zeros_or_meta: Option<DevicePtr>,
    pub tensor_scale: f32,
    pub tensor_scale_hi: f32,
}

pub trait LinearBackend {
    fn name(&self) -> &'static str;
    fn format(&self) -> WeightFormat;
    fn supports(&self, device: &DeviceProfile) -> bool {
        self.format().runs_on(device.sm)
    }
    fn warmup(&self) -> Result<()> {
        Ok(())
    }
    fn configure_autotune(&self, _device: &DeviceProfile, _cache: &crate::autotune::AutotuneCache) {
    }
    unsafe fn forward(
        &self,
        stream: &Stream,
        weights: &LinearWeights,
        x: DevicePtr,
        y: DevicePtr,
        tokens: usize,
    ) -> Result<()>;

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

    unsafe fn try_forward_with_gdn_conv(
        &self,
        _stream: &Stream,
        _weights: &LinearWeights,
        _x: DevicePtr,
        _y: DevicePtr,
        _conv: &crate::ops::GdnConvArgs,
        _ancestors: DevicePtr,
    ) -> Result<bool> {
        Ok(false)
    }

    unsafe fn try_forward_with_moe_route(
        &self,
        _stream: &Stream,
        _weights: &LinearWeights,
        _x: DevicePtr,
        _y: DevicePtr,
        _route: &crate::ops::MoeRouteArgs,
    ) -> Result<bool> {
        Ok(false)
    }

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

pub fn backend_for(format: WeightFormat) -> Box<dyn LinearBackend> {
    backend_for_shared(format, &SharedDequantGemm::new())
}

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
