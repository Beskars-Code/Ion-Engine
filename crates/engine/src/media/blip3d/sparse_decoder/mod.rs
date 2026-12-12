//! Sparse convolutional decoder shared by the geometry and material stages:
//! latent rows on the coarse cells in, output rows on the voxels of the finest
//! grid out. Every level but the last ends by subdividing its voxels.
//!
//! Precision: the blocks' features, weights and GEMMs are FP16, the
//! checkpoint's own precision, and LayerNorm computes in FP32. BF16 features
//! flipped subdivision choices near zero, which compound over the four
//! refinements. The input and output layers and the output norm run in F32, as
//! upstream converts only the blocks to fp16.

pub mod blocks;
pub mod subdivision;
pub mod voxels;

use ion_kernels::ops::Activation;
use ion_model::{Blip3dSparseDecoderConfig, WeightIndex};

use self::blocks::{ConvNextBlock, UpBlock};
use self::subdivision::SubdivisionGuide;
use self::voxels::{SparsePass, VoxelLevel};
use super::f32_linear::F32Linear;
use super::runtime::Blip3dRuntime;
use crate::error::{EngineError, Result};
use crate::media::streaming::GpuBuffer;

/// The output norm uses a different eps than the blocks.
const OUTPUT_NORM_EPS: f32 = 1e-5;

struct Level {
    blocks: Vec<ConvNextBlock>,
    /// Absent on the finest level.
    up: Option<UpBlock>,
}

pub struct SparseDecoder {
    cfg: Blip3dSparseDecoderConfig,
    from_latent: F32Linear,
    levels: Vec<Level>,
    output_layer: F32Linear,
}

/// What a decode produced on the finest grid.
pub struct SparseDecoding {
    pub guide: SubdivisionGuide,
    /// Row-major `[voxels, out_channels]`, rows in the order of `guide.coords`.
    pub rows: Vec<f32>,
    pub out_channels: usize,
}

impl SparseDecoder {
    pub fn load(weights: &WeightIndex, cfg: Blip3dSparseDecoderConfig) -> Result<Self> {
        let widths = &cfg.model_channels;
        let levels = widths
            .iter()
            .zip(&cfg.num_blocks)
            .enumerate()
            .map(|(index, (&channels, &count))| {
                let blocks = (0..count)
                    .map(|j| ConvNextBlock::load(weights, &format!("blocks.{index}.{j}"), channels))
                    .collect::<Result<_>>()?;
                let up = widths
                    .get(index + 1)
                    .map(|&next| {
                        let prefix = format!("blocks.{index}.{count}");
                        UpBlock::load(weights, &prefix, (channels, next), cfg.pred_subdiv)
                    })
                    .transpose()?;
                Ok(Level { blocks, up })
            })
            .collect::<Result<_>>()?;
        // The output width is the checkpoint's: the geometry config does not state it.
        let out_channels = weights
            .tensor("output_layer.weight")
            .and_then(|(info, _)| info.shape.first().map(|&width| width as usize))
            .ok_or_else(|| EngineError::MissingWeight("output_layer.weight".into()))?;
        let last = widths[widths.len() - 1];
        Ok(Self {
            from_latent: F32Linear::load(weights, "from_latent", widths[0], cfg.latent_channels)?,
            levels,
            output_layer: F32Linear::load(weights, "output_layer", out_channels, last)?,
            cfg,
        })
    }

    /// Decodes latent rows `[cells, latent_channels]` on the `cells` of a
    /// `resolution^3` grid. With `guide`, the decode replays that subdivision and
    /// its rows align with the guide's voxels. `on_level` runs before each level
    /// with its index and voxel count.
    pub fn decode(
        &self,
        rt: &Blip3dRuntime,
        cells: &[[u32; 3]],
        resolution: usize,
        latent: &[f32],
        guide: Option<&SubdivisionGuide>,
        mut on_level: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<SparseDecoding> {
        if latent.len() != cells.len() * self.cfg.latent_channels {
            return Err(EngineError::InvalidMediaRequest(format!(
                "sparse latent holds {} values, expected {} channels on {} cells",
                latent.len(),
                self.cfg.latent_channels,
                cells.len()
            )));
        }
        let subdivisions = self.levels.len() - 1;
        if guide.is_some_and(|guide| guide.level_masks.len() != subdivisions) {
            return Err(EngineError::InvalidMediaRequest(format!(
                "the subdivision guide does not cover the {subdivisions} refinements of this decoder"
            )));
        }
        let pass = SparsePass::new(rt)?;
        let mut coords = cells.to_vec();
        let mut level = VoxelLevel::new(rt, &coords, resolution)?;
        let channels = self.from_latent.out_features;
        let input = GpuBuffer::from_f32(latent)?;
        let projected = GpuBuffer::alloc(level.rows * channels * 4)?;
        self.from_latent.apply(
            rt,
            (&input, &projected),
            level.rows,
            false,
            Activation::None,
        )?;
        let mut x = pass.to_half(&projected, level.rows * channels)?;

        let mut level_masks = Vec::new();
        for (index, stage) in self.levels.iter().enumerate() {
            on_level(index, level.rows)?;
            for block in &stage.blocks {
                block.apply(&pass, &level, &x)?;
            }
            let Some(up) = &stage.up else { continue };
            let guide_masks = guide.map(|guide| guide.level_masks[index].as_slice());
            let fine = up.apply(&pass, &level, &coords, &x, guide_masks)?;
            level_masks.push(fine.masks);
            (coords, level, x) = (fine.coords, fine.level, fine.features);
        }

        let (width, out_channels) = (
            self.output_layer.in_features,
            self.output_layer.out_features,
        );
        let features = pass.widen(&x, level.rows * width)?;
        pass.layer_norm_f32(&features, (level.rows, width), OUTPUT_NORM_EPS)?;
        let out = GpuBuffer::alloc(level.rows * out_channels * 4)?;
        self.output_layer
            .apply(rt, (&features, &out), level.rows, false, Activation::None)?;
        pass.finish()?;
        Ok(SparseDecoding {
            rows: out.read_f32(level.rows * out_channels)?,
            out_channels,
            guide: SubdivisionGuide {
                level_masks,
                coords,
                resolution: level.resolution as u32,
            },
        })
    }
}
