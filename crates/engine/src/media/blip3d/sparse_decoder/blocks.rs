//! The two blocks of a sparse decoder: a residual convolution block that keeps
//! its voxels, and the block that subdivides them.

use ion_model::WeightIndex;

use super::subdivision::{CHILDREN, Children, masks_from_logits};
use super::voxels::{AffineNorm, ChildGroups, Linear, SparseConv, SparsePass, VoxelLevel};
use crate::error::{EngineError, Result};
use crate::media::streaming::GpuBuffer;

const NORM_EPS: f32 = 1e-6;
const MLP_RATIO: usize = 4;

/// `x += mlp(norm(conv(x)))`.
pub struct ConvNextBlock {
    conv: SparseConv,
    norm: AffineNorm,
    mlp_in: Linear,
    mlp_out: Linear,
    channels: usize,
}

impl ConvNextBlock {
    pub fn load(weights: &WeightIndex, prefix: &str, channels: usize) -> Result<Self> {
        let hidden = channels * MLP_RATIO;
        Ok(Self {
            conv: SparseConv::load(weights, &format!("{prefix}.conv"), channels, channels)?,
            norm: AffineNorm::load(weights, &format!("{prefix}.norm"), channels)?,
            mlp_in: Linear::load(weights, &format!("{prefix}.mlp.0"), hidden, channels)?,
            mlp_out: Linear::load(weights, &format!("{prefix}.mlp.2"), channels, hidden)?,
            channels,
        })
    }

    /// Updates `x` (`[level.rows, channels]`) in place.
    pub fn apply(&self, pass: &SparsePass, level: &VoxelLevel, x: &GpuBuffer) -> Result<()> {
        let (rows, channels) = (level.rows, self.channels);
        let h = pass.conv(&self.conv, level, x)?;
        pass.layer_norm(&h, &h, Some(&self.norm), (rows, channels), NORM_EPS)?;
        let hidden = pass.project(&self.mlp_in, &h, rows)?;
        pass.silu(&hidden, rows * channels * MLP_RATIO)?;
        pass.project_into(&self.mlp_out, &hidden, &h, rows)?;
        pass.add(x, &h, rows * channels)?;
        pass.finish()
    }
}

/// A level after subdivision.
pub struct Subdivided {
    /// Child mask of each parent voxel, bit `s` for child `s`.
    pub masks: Vec<u8>,
    pub coords: Vec<[u32; 3]>,
    pub level: VoxelLevel,
    /// `[children, out_channels]` FP16.
    pub features: GpuBuffer,
}

/// Predicts which of its 8 children each voxel keeps, moves an eighth of the
/// channels into each kept child, and convolves on the finer grid.
pub struct UpBlock {
    /// Absent in a decoder that replays another decode's subdivision.
    to_subdiv: Option<Linear>,
    norm1: AffineNorm,
    conv1: SparseConv,
    conv2: SparseConv,
    channels: usize,
    out_channels: usize,
}

impl UpBlock {
    pub fn load(
        weights: &WeightIndex,
        prefix: &str,
        (channels, out_channels): (usize, usize),
        predicts: bool,
    ) -> Result<Self> {
        let wide = out_channels * CHILDREN;
        let to_subdiv = predicts
            .then(|| Linear::load(weights, &format!("{prefix}.to_subdiv"), CHILDREN, channels))
            .transpose()?;
        Ok(Self {
            to_subdiv,
            norm1: AffineNorm::load(weights, &format!("{prefix}.norm1"), channels)?,
            conv1: SparseConv::load(weights, &format!("{prefix}.conv1"), wide, channels)?,
            conv2: SparseConv::load(
                weights,
                &format!("{prefix}.conv2"),
                out_channels,
                out_channels,
            )?,
            channels,
            out_channels,
        })
    }

    /// Subdivides the voxels at `coords` with features `x` (`[level.rows, channels]`).
    /// `guide_masks` are the child masks to replay; without them the block predicts.
    pub fn apply(
        &self,
        pass: &SparsePass,
        level: &VoxelLevel,
        coords: &[[u32; 3]],
        x: &GpuBuffer,
        guide_masks: Option<&[u8]>,
    ) -> Result<Subdivided> {
        let masks = match guide_masks {
            Some(masks) => masks.to_vec(),
            None => self.predict_masks(pass, level, x)?,
        };
        if masks.len() != level.rows {
            return Err(EngineError::InvalidMediaRequest(format!(
                "the subdivision guide covers {} voxels of a {}^3 grid that holds {}",
                masks.len(),
                level.resolution,
                level.rows
            )));
        }
        let children = Children::of(coords, &masks);
        if children.coords.is_empty() {
            return Err(EngineError::InvalidMediaRequest(format!(
                "the decoder kept no voxel when refining its {}^3 grid",
                level.resolution
            )));
        }
        let groups = ChildGroups::upload(&children.groups)?;
        let (rows, channels, out_channels) = (level.rows, self.channels, self.out_channels);

        let h = GpuBuffer::alloc(rows * channels * 2)?;
        pass.layer_norm(x, &h, Some(&self.norm1), (rows, channels), NORM_EPS)?;
        pass.silu(&h, rows * channels)?;
        let wide = pass.conv(&self.conv1, level, &h)?;
        let fine = GpuBuffer::alloc(groups.count * out_channels * 2)?;
        pass.child_gather(&wide, &groups, &fine, (out_channels, 1), false)?;
        pass.layer_norm(&fine, &fine, None, (groups.count, out_channels), NORM_EPS)?;
        pass.silu(&fine, groups.count * out_channels)?;
        pass.finish()?;
        drop((h, wide));

        let fine_level = VoxelLevel::new(pass.rt, &children.coords, level.resolution * 2)?;
        let features = pass.conv(&self.conv2, &fine_level, &fine)?;
        // The skip path: each child's eighth of the input, stretched to the output width.
        let skip_channels = channels / CHILDREN;
        pass.child_gather(
            x,
            &groups,
            &features,
            (skip_channels, out_channels / skip_channels),
            true,
        )?;
        pass.finish()?;
        Ok(Subdivided {
            masks,
            coords: children.coords,
            level: fine_level,
            features,
        })
    }

    fn predict_masks(
        &self,
        pass: &SparsePass,
        level: &VoxelLevel,
        x: &GpuBuffer,
    ) -> Result<Vec<u8>> {
        let to_subdiv = self.to_subdiv.as_ref().ok_or_else(|| {
            EngineError::InvalidMediaRequest(
                "this decoder predicts no subdivision, it needs the guide of a shape decode".into(),
            )
        })?;
        let logits = pass.project(to_subdiv, x, level.rows)?;
        Ok(masks_from_logits(
            &pass.download(&logits, level.rows * CHILDREN)?,
        ))
    }
}
