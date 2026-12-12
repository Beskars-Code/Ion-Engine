//! Head of the shape decoder: reads the sparse decoder's 7 channels per voxel as
//! a flexible dual grid (vertex offset, three edge flags, split weight).

use ion_mesh::dual_grid::DualGrid;

use super::sparse_decoder::SparseDecoding;
use super::sparse_decoder::subdivision::SubdivisionGuide;
use crate::error::{EngineError, Result};

const CHANNELS: usize = 7;
/// A vertex may leave its voxel by this many voxels on each side.
const VOXEL_MARGIN: f32 = 0.5;
/// Above this input, softplus equals its input in `f32`.
const SOFTPLUS_LINEAR: f32 = 20.0;

/// The surface of an asset on the finest voxel grid, plus the refinement that
/// led there for the material decoder.
pub struct DecodedShape {
    pub grid: DualGrid,
    pub guide: SubdivisionGuide,
}

impl DecodedShape {
    pub fn from_decoding(decoding: SparseDecoding) -> Result<Self> {
        if decoding.out_channels != CHANNELS {
            return Err(EngineError::InvalidWeight {
                name: "output_layer.weight".into(),
                detail: format!(
                    "a shape decoder has {CHANNELS} output channels, got {}",
                    decoding.out_channels
                ),
            });
        }
        let rows = || decoding.rows.chunks_exact(CHANNELS);
        let grid = DualGrid {
            resolution: decoding.guide.resolution,
            coords: decoding.guide.coords.clone(),
            offsets: rows()
                .map(|row| {
                    [0, 1, 2]
                        .map(|axis| (1.0 + 2.0 * VOXEL_MARGIN) * sigmoid(row[axis]) - VOXEL_MARGIN)
                })
                .collect(),
            edge_flags: rows()
                .map(|row| [3, 4, 5].map(|channel| row[channel] > 0.0))
                .collect(),
            split_weights: rows().map(|row| softplus(row[6])).collect(),
        };
        Ok(Self {
            grid,
            guide: decoding.guide,
        })
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_LINEAR {
        x
    } else {
        x.exp().ln_1p()
    }
}
