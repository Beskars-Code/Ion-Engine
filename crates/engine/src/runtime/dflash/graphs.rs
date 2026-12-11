use ion_hal::{CudaGraph, DevicePtr, GraphCapture, Stream};
use ion_kernels::linear::{LinearWeights, WeightFormat};

use super::BLOCK;
use crate::error::Result;

#[derive(Default)]
pub(super) enum GraphState {
    #[default]
    Cold,
    Warm,
    Captured(CudaGraph),
}

impl GraphState {
    /// Warm the exact library shape on its first real input. Capture on the next
    /// call and replay immediately, so every input executes exactly once.
    pub fn execute(
        &self,
        stream: &Stream,
        record: impl FnOnce() -> Result<()>,
    ) -> Result<Option<Self>> {
        match self {
            Self::Cold => {
                record()?;
                Ok(Some(Self::Warm))
            }
            Self::Warm => {
                stream.synchronize()?;
                let capture = GraphCapture::begin(stream)?;
                record()?;
                let graph = capture.finish()?;
                graph.replay(stream)?;
                Ok(Some(Self::Captured(graph)))
            }
            Self::Captured(graph) => {
                graph.replay(stream)?;
                Ok(None)
            }
        }
    }
}

/// The target tables are supplied by the caller. All other graph addresses
/// belong to this drafter and are stable until it drops.
#[derive(PartialEq, Eq)]
struct TargetBinding {
    embedding: DevicePtr,
    format: WeightFormat,
    data: DevicePtr,
    scales: Option<DevicePtr>,
    metadata: Option<DevicePtr>,
    scale_bits: [u32; 2],
}

#[derive(PartialEq, Eq)]
struct FusedTreeBinding {
    token_ids: DevicePtr,
    decode_pos: DevicePtr,
    tree_meta: DevicePtr,
    sample_seed: DevicePtr,
}

#[derive(Default)]
pub(super) struct Graphs {
    target: Option<TargetBinding>,
    fused_tree: Option<FusedTreeBinding>,
    tree_temp_bits: u32,
    pub proposal: [GraphState; 4],
    pub commit: [GraphState; BLOCK],
}

impl Graphs {
    pub fn bind_target(&mut self, embedding: DevicePtr, head: &LinearWeights) {
        let binding = TargetBinding {
            embedding,
            format: head.format,
            data: head.data,
            scales: head.scales,
            metadata: head.zeros_or_meta,
            scale_bits: [head.tensor_scale.to_bits(), head.tensor_scale_hi.to_bits()],
        };
        if self.target.as_ref() != Some(&binding) {
            self.proposal = Default::default();
            self.target = Some(binding);
        }
    }

    pub fn bind_tree_temperature(&mut self, temperature: f32) {
        let bits = temperature.to_bits();
        if self.tree_temp_bits != bits {
            self.proposal[2] = GraphState::Cold;
            self.tree_temp_bits = bits;
        }
    }

    pub fn bind_fused_tree(
        &mut self,
        token_ids: DevicePtr,
        decode_pos: DevicePtr,
        tree_meta: DevicePtr,
        sample_seed: DevicePtr,
    ) {
        let binding = FusedTreeBinding {
            token_ids,
            decode_pos,
            tree_meta,
            sample_seed,
        };
        if self.fused_tree.as_ref() != Some(&binding) {
            self.proposal[3] = GraphState::Cold;
            self.fused_tree = Some(binding);
        }
    }
}
