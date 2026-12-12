mod deform_conv;
mod deltanet;
mod dflash;
mod diffusion;
mod elementwise;
mod feature_map;
mod gdn_chunk;
mod half;
mod media_step;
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
pub(crate) use w3::{W3_COMPACT_DOWN, w3_compact_down_launch};

pub use deltanet::{GdnCommitLayer, GdnConvArgs, GdnDecodeArgs, GdnRecurrenceArgs};
pub use deform_conv::DeformIm2colArgs;
pub use dflash::{DflashScalar, DflashTreeParams};
pub use diffusion::{
    AdalnGateAddArgs, AdalnModulateArgs, AttentionMaskMode, DenseSdpaArgs, DiTSdpaWorkspace,
    LayerNormArgs, RopeTableArgs,
};
pub use elementwise::{
    DilatedConvArgs, GatedResidualMixArgs, GroupedRmsNormArgs, HyperConnAddArgs, HyperConnMixArgs,
    PleGatedValueArgs, RmsNormArgs, RmsNormHyperConnInArgs,
};
pub use feature_map::{Activation, Im2colArgs, MapRows, ResizeArgs};
pub use half::{HalfLayerNormArgs, HalfLinearArgs};
pub use media_step::{MediaAudioStepArgs, MediaStep, MediaStepArgs};
pub use moe::{
    MoeBuildTilesArgs, MoeFinishArgs, MoeGroupedDownArgs, MoeGroupedDownQuantArgs,
    MoeGroupedGateUpArgs, MoeGroupedGateUpQuantArgs, MoeRouteArgs, MoeTiledDownQuantArgs,
    MoeTiledGateUpQuantArgs,
};
pub use qsa::{
    HeadNormRopeArgs, KvAppendArgs, KvAppendQuantArgs, QsaColdCacheArgs, QsaCommitQuantLayer,
    QsaCompressIdxArgs, QsaCompressIdxLayer, QsaFlashDecodeArgs, QsaIndexArgs,
    QsaIndexCompressedArgs, QsaIndexOfficialArgs, QsaSparseAttnArgs, QsaStageKvArgs,
};
pub use sample::{
    HistoryPenalties, LmHeadArgmaxArgs, LogitAdjustments, SampleArgs, SparseProposal,
};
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

use crate::error::Result;
use crate::images;
use ion_hal::{DevicePtr, DiscreteVramArena, Event, MemoryBackend, Module, Region, Stream};

const SAGE_MAX_REDUCTION_CHUNKS: usize = 16;

pub(crate) struct SageScratch {
    _arena: DiscreteVramArena,
    pub(crate) k_fp8: Region,
    pub(crate) v_fp8_t: Region,
    pub(crate) k_scales: Region,
    pub(crate) k_mean_partials: Region,
    pub(crate) v_amax: Region,
    pub(crate) cap_kv_tiles_total: usize,
    pub(crate) cap_heads: usize,
    ready: Event,
    has_pending_use: bool,
}

impl SageScratch {
    pub(crate) fn allocate(kv_heads: usize, num_tiles: usize) -> Result<Self> {
        let kv_tiles_total = kv_heads.saturating_mul(num_tiles).max(1);
        let k_fp8_bytes = kv_tiles_total.saturating_mul(4096);
        let v_fp8_bytes = kv_tiles_total.saturating_mul(4096);
        let k_scales_bytes = kv_tiles_total.saturating_mul(4).next_multiple_of(256);
        let k_mean_bytes = kv_heads.saturating_mul(SAGE_MAX_REDUCTION_CHUNKS * 128 * 4);
        let v_amax_bytes = kv_heads.saturating_mul(128 * 4).next_multiple_of(256);
        let total = k_fp8_bytes + v_fp8_bytes + k_scales_bytes + k_mean_bytes + v_amax_bytes + 4096;
        let mut arena = DiscreteVramArena::new(total)?;
        let k_fp8 = arena.reserve(k_fp8_bytes, 256)?;
        let v_fp8_t = arena.reserve(v_fp8_bytes, 256)?;
        let k_scales = arena.reserve(k_scales_bytes, 256)?;
        let k_mean_partials = arena.reserve(k_mean_bytes, 256)?;
        let v_amax = arena.reserve(v_amax_bytes, 256)?;
        Ok(Self {
            _arena: arena,
            k_fp8,
            v_fp8_t,
            k_scales,
            k_mean_partials,
            v_amax,
            cap_kv_tiles_total: kv_tiles_total,
            cap_heads: kv_heads,
            ready: Event::new_sync_only()?,
            has_pending_use: false,
        })
    }

    pub(crate) fn fits(&self, kv_heads: usize, num_tiles: usize) -> bool {
        self.cap_heads >= kv_heads && self.cap_kv_tiles_total >= kv_heads.saturating_mul(num_tiles)
    }

    pub(crate) fn ptrs(&self) -> (DevicePtr, DevicePtr, DevicePtr, DevicePtr, DevicePtr) {
        (
            self.k_fp8.device_ptr(),
            self.v_fp8_t.device_ptr(),
            self.k_scales.device_ptr(),
            self.k_mean_partials.device_ptr(),
            self.v_amax.device_ptr(),
        )
    }

    fn wait_in(&self, stream: &Stream) -> Result<()> {
        if self.has_pending_use {
            stream.wait_event(&self.ready)?;
        }
        Ok(())
    }

    fn record_use(&mut self, stream: &Stream) -> Result<()> {
        if let Err(err) = self.ready.record(stream) {
            stream.synchronize()?;
            self.has_pending_use = false;
            return Err(err.into());
        }
        self.has_pending_use = true;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        if self.has_pending_use {
            self.ready.synchronize()?;
            self.has_pending_use = false;
        }
        Ok(())
    }
}

impl Drop for SageScratch {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

pub struct KernelOps {
    pub(crate) elementwise: Module,
    deform_conv: Module,
    feature_map: Module,
    swin: Module,
    pub(crate) deltanet: Module,
    gdn_chunk: Module,
    gdn_chunk_scratch: Mutex<Option<gdn_chunk::GdnChunkScratch>>,
    dflash: Module,
    pub(crate) diffusion: Module,
    pub(crate) qsa: Module,
    qsa_prefill: Module,
    pub(crate) quant_media: Module,
    pub(crate) moe: Module,
    moe_iq: Module,
    w3: Option<w3::W3Kernels>,
    w3_compact_down_grid_y: u32,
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
            gdn_chunk: images::load_embedded("gdn_chunk")?,
            gdn_chunk_scratch: Mutex::new(None),
            dflash: images::load_embedded("dflash")?,
            diffusion: images::load_embedded("diffusion")?,
            qsa: images::load_embedded("qsa")?,
            qsa_prefill: images::load_embedded("qsa_prefill")?,
            quant_media: images::load_embedded("quant_media")?,
            moe: images::load_embedded("moe")?,
            w3: None,
            w3_compact_down_grid_y: crate::autotune::DEFAULT_W3_DOWN_GRID_Y,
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

    pub fn release_scratch(&self, stream: &Stream) -> Result<()> {
        let mut guard = self.sage_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(scratch) = guard.as_mut() {
            scratch.finish()?;
            stream.synchronize()?;
            *guard = None;
        }
        Ok(())
    }
}

pub(crate) fn reduction_block(dim: u32) -> u32 {
    dim.next_power_of_two().clamp(32, 256)
}
