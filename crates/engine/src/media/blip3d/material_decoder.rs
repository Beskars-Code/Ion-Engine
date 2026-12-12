//! Head of the texture decoder: reads the sparse decoder's 6 channels per voxel
//! as the material field the bake samples (base color RGB, metallic, roughness,
//! alpha).
//!
//! The base color comes out sRGB encoded, the way a glTF base color texture
//! stores it, so no channel is converted here.

use ion_mesh::bake::CHANNELS;
use ion_mesh::voxel::VoxelField;

use super::sparse_decoder::SparseDecoding;
use crate::error::{EngineError, Result};

/// Maps the decoder's raw rows, centered on zero, to the nominal `0..1` range.
pub fn material_field(decoding: SparseDecoding) -> Result<VoxelField> {
    if decoding.out_channels != CHANNELS {
        return Err(EngineError::InvalidWeight {
            name: "output_layer.weight".into(),
            detail: format!(
                "a texture decoder has {CHANNELS} output channels, got {}",
                decoding.out_channels
            ),
        });
    }
    let values = decoding.rows.iter().map(|raw| raw * 0.5 + 0.5).collect();
    let guide = &decoding.guide;
    Ok(VoxelField::new(
        guide.resolution,
        &guide.coords,
        CHANNELS,
        values,
    )?)
}
