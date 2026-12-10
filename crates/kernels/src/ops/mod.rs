//! Typed launch wrappers over the embedded CUDA kernel modules.

mod deltanet;
mod dflash;
mod elementwise;
mod moe;
mod qsa;
mod sample;
mod speculative;
mod w3;
pub use w3::w3_workspace_bytes;

pub use deltanet::{GdnCommitLayer, GdnConvArgs, GdnDecodeArgs, GdnRecurrenceArgs};
pub use dflash::DflashScalar;
pub use elementwise::{
    DilatedConvArgs, GatedResidualMixArgs, GroupedRmsNormArgs, HyperConnAddArgs, HyperConnMixArgs,
    PleGatedValueArgs, RmsNormArgs, RmsNormHyperConnInArgs,
};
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
pub use speculative::{
    GdnRollbackArgs, MAX_TREE_CHECKPOINTS, MAX_TREE_NODES, MtpCombineArgs, PleGatherGpuArgs,
    TreeAcceptedPath, TreeMaskArgs, TreeVerifyMeta,
};

use ion_hal::Module;

use crate::error::Result;
use crate::images;

/// Loaded CUDA modules for the forward-pass kernels. Requires an active CUDA
/// context for construction and every launch.
pub struct KernelOps {
    pub(crate) elementwise: Module,
    pub(crate) deltanet: Module,
    dflash: Module,
    pub(crate) qsa: Module,
    pub(crate) moe: Module,
    moe_iq: Module,
    w3: Option<w3::W3Kernels>,
    pub(crate) gemv: Module,
    pub(crate) sample: Module,
    pub(crate) speculative: Module,
}

impl KernelOps {
    pub fn load() -> Result<Self> {
        Ok(Self {
            elementwise: images::load_embedded("elementwise")?,
            deltanet: images::load_embedded("deltanet")?,
            dflash: images::load_embedded("dflash")?,
            qsa: images::load_embedded("qsa")?,
            moe: images::load_embedded("moe")?,
            w3: None,
            moe_iq: images::load_embedded("moe_iq")?,
            gemv: images::load_embedded("gemv")?,
            sample: images::load_embedded("sample")?,
            speculative: images::load_embedded("speculative")?,
        })
    }
}

pub(crate) fn reduction_block(dim: u32) -> u32 {
    dim.next_power_of_two().clamp(32, 256)
}
