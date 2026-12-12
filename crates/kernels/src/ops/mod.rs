//! Typed launch wrappers over the embedded CUDA kernel modules.

mod deform_conv;
mod deltanet;
mod dflash;
mod diffusion;
mod elementwise;
mod feature_map;
mod half;
mod moe;
mod qsa;
mod quant_media;
mod sample;
mod sparse_conv;
mod speculative;
mod swin;
mod vision;
mod w3;
pub use w3::w3_workspace_bytes;

pub use deltanet::{GdnCommitLayer, GdnConvArgs, GdnDecodeArgs, GdnRecurrenceArgs};
pub use deform_conv::DeformIm2colArgs;
pub use dflash::DflashScalar;
pub use diffusion::{
    AdalnGateAddArgs, AdalnModulateArgs, AttentionMaskMode, DenseSdpaArgs, LayerNormArgs,
    RopeTableArgs,
};
pub use elementwise::{
    DilatedConvArgs, GatedResidualMixArgs, GroupedRmsNormArgs, HyperConnAddArgs, HyperConnMixArgs,
    PleGatedValueArgs, RmsNormArgs, RmsNormHyperConnInArgs,
};
pub use feature_map::{Activation, Im2colArgs, MapRows, ResizeArgs};
pub use half::{HalfLayerNormArgs, HalfLinearArgs};
pub use moe::{
    MoeBuildTilesArgs, MoeFinishArgs, MoeGroupedDownArgs, MoeGroupedDownQuantArgs,
    MoeGroupedGateUpArgs, MoeGroupedGateUpQuantArgs, MoeRouteArgs, MoeTiledDownQuantArgs,
    MoeTiledGateUpQuantArgs,
};
pub use qsa::{
    HeadNormRopeArgs, KvAppendArgs, KvAppendQuantArgs, QsaCommitQuantLayer, QsaCompressIdxArgs,
    QsaCompressIdxLayer, QsaFlashDecodeArgs, QsaIndexArgs, QsaIndexCompressedArgs,
    QsaIndexOfficialArgs, QsaSparseAttnArgs, QsaStageKvArgs,
};
pub use sample::{LmHeadArgmaxArgs, SampleArgs, SparseProposal};
pub use sparse_conv::{
    SPARSE_CONV_TAPS, SparseChildGatherArgs, SparseConvArgs, SparseNeighborArgs,
};
pub use speculative::{
    GdnRollbackArgs, MAX_TREE_CHECKPOINTS, MAX_TREE_NODES, MtpCombineArgs, PleGatherGpuArgs,
    TreeAcceptedPath, TreeMaskArgs, TreeVerifyMeta,
};
pub use swin::{SWIN_HEAD_DIM, SWIN_WINDOW, WindowAttentionArgs};
pub use vision::{Conv1dArgs, Conv3dArgs, GroupNorm3dArgs};

use std::sync::Mutex;

use ion_hal::{DevicePtr, DiscreteVramArena, MemoryBackend, Module, Region, Stream};
use crate::error::Result;
use crate::images;

/// Reusable scratch buffers for Blackwell/Ada FP8 SageAttention (`head_dim = 128`).
pub(crate) struct SageScratch {
    _arena: DiscreteVramArena,
    pub(crate) k_fp8: Region,
    pub(crate) v_fp8_t: Region,
    pub(crate) k_scales: Region,
    pub(crate) k_mean: Region,
    pub(crate) v_amax: Region,
    pub(crate) cap_kv_tiles_total: usize,
    pub(crate) cap_heads: usize,
}

impl SageScratch {
    pub(crate) fn allocate(kv_heads: usize, num_tiles: usize) -> Result<Self> {
        let kv_tiles_total = kv_heads.saturating_mul(num_tiles).max(1);
        let k_fp8_bytes = kv_tiles_total.saturating_mul(4096);
        let v_fp8_bytes = kv_tiles_total.saturating_mul(4096);
        let k_scales_bytes = kv_tiles_total.saturating_mul(4).next_multiple_of(256);
        let k_mean_bytes = kv_heads.saturating_mul(128 * 4).next_multiple_of(256);
        let v_amax_bytes = kv_heads.saturating_mul(128 * 4).next_multiple_of(256);
        let total = k_fp8_bytes
            + v_fp8_bytes
            + k_scales_bytes
            + k_mean_bytes
            + v_amax_bytes
            + 4096;
        let mut arena = DiscreteVramArena::new(total)?;
        let k_fp8 = arena.reserve(k_fp8_bytes, 256)?;
        let v_fp8_t = arena.reserve(v_fp8_bytes, 256)?;
        let k_scales = arena.reserve(k_scales_bytes, 256)?;
        let k_mean = arena.reserve(k_mean_bytes, 256)?;
        let v_amax = arena.reserve(v_amax_bytes, 256)?;
        Ok(Self {
            _arena: arena,
            k_fp8,
            v_fp8_t,
            k_scales,
            k_mean,
            v_amax,
            cap_kv_tiles_total: kv_tiles_total,
            cap_heads: kv_heads,
        })
    }

    pub(crate) fn fits(&self, kv_heads: usize, num_tiles: usize) -> bool {
        self.cap_heads >= kv_heads
            && self.cap_kv_tiles_total >= kv_heads.saturating_mul(num_tiles)
    }

    pub(crate) fn ptrs(&self) -> (DevicePtr, DevicePtr, DevicePtr, DevicePtr, DevicePtr) {
        (
            self.k_fp8.device_ptr(),
            self.v_fp8_t.device_ptr(),
            self.k_scales.device_ptr(),
            self.k_mean.device_ptr(),
            self.v_amax.device_ptr(),
        )
    }
}

/// Loaded CUDA modules for the forward-pass kernels. Requires an active CUDA
/// context for construction and every launch.
pub struct KernelOps {
    pub(crate) elementwise: Module,
    deform_conv: Module,
    feature_map: Module,
    swin: Module,
    pub(crate) deltanet: Module,
    dflash: Module,
    pub(crate) diffusion: Module,
    pub(crate) qsa: Module,
    pub(crate) quant_media: Module,
    pub(crate) moe: Module,
    moe_iq: Module,
    w3: Option<w3::W3Kernels>,
    pub(crate) gemv: Module,
    half: Module,
    pub(crate) sample: Module,
    sparse_conv: Module,
    pub(crate) speculative: Module,
    pub(crate) vision: Module,
    pub(crate) sage_scratch: Mutex<Option<SageScratch>>,
}

impl KernelOps {
    pub fn load() -> Result<Self> {
        Ok(Self {
            elementwise: images::load_embedded("elementwise")?,
            deform_conv: images::load_embedded("deform_conv")?,
            feature_map: images::load_embedded("feature_map")?,
            swin: images::load_embedded("swin")?,
            deltanet: images::load_embedded("deltanet")?,
            dflash: images::load_embedded("dflash")?,
            diffusion: images::load_embedded("diffusion")?,
            qsa: images::load_embedded("qsa")?,
            quant_media: images::load_embedded("quant_media")?,
            moe: images::load_embedded("moe")?,
            w3: None,
            moe_iq: images::load_embedded("moe_iq")?,
            gemv: images::load_embedded("gemv")?,
            half: images::load_embedded("half")?,
            sample: images::load_embedded("sample")?,
            sparse_conv: images::load_embedded("sparse_conv")?,
            speculative: images::load_embedded("speculative")?,
            vision: images::load_embedded("vision")?,
            sage_scratch: Mutex::new(None),
        })
    }

    /// Synchronizes `stream` and releases transient attention scratch VRAM between stages.
    pub fn release_scratch(&self, stream: &Stream) -> Result<()> {
        let mut guard = self.sage_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            stream.synchronize()?;
            *guard = None;
        }
        Ok(())
    }
}

pub(crate) fn reduction_block(dim: u32) -> u32 {
    dim.next_power_of_two().clamp(32, 256)
}
