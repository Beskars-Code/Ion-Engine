use super::VoxelIndex;
use crate::MeshError;

/// Float channels stored on a sparse set of voxels, sampled at world positions.
#[derive(Debug, Clone)]
pub struct VoxelField {
    index: VoxelIndex,
    channels: usize,
    values: Vec<f32>,
}

impl VoxelField {
    /// `values` holds `channels` floats per voxel, in the order of `coords`.
    pub fn new(
        resolution: u32,
        coords: &[[u32; 3]],
        channels: usize,
        values: Vec<f32>,
    ) -> Result<Self, MeshError> {
        if values.len() != coords.len() * channels {
            return Err(MeshError::LengthMismatch {
                what: "voxel field values",
                expected: coords.len() * channels,
                actual: values.len(),
            });
        }
        let index = VoxelIndex::new(resolution, coords)?;
        Ok(Self {
            index,
            channels,
            values,
        })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Voxels per side over the unit cube.
    pub fn resolution(&self) -> u32 {
        self.index.resolution()
    }

    /// Trilinear sample at a world position. Each value sits at its voxel center;
    /// the weights are renormalized over the corners that exist. Returns false,
    /// with `out` zeroed, when none of the 8 corners carries weight.
    pub fn sample(&self, position: [f32; 3], out: &mut [f32]) -> bool {
        let q = self.voxel_units(position);
        let base = q.map(|v| (v - 0.5).floor() as i32);
        out.fill(0.0);
        let mut total = 0.0f32;
        for corner in 0..8 {
            let cell = [
                base[0] + (corner & 1),
                base[1] + ((corner >> 1) & 1),
                base[2] + (corner >> 2),
            ];
            let Some(row) = self.index.row(cell) else {
                continue;
            };
            let weight: f32 = (0..3)
                .map(|axis| 1.0 - (q[axis] - cell[axis] as f32 - 0.5).abs())
                .product();
            for (sum, value) in out.iter_mut().zip(self.row_values(row)) {
                *sum += weight * value;
            }
            total += weight;
        }
        let scale = 1.0 / total.max(1e-12);
        out.iter_mut().for_each(|value| *value *= scale);
        total > 0.0
    }

    fn voxel_units(&self, position: [f32; 3]) -> [f32; 3] {
        position.map(|p| (p + 0.5) * self.index.resolution() as f32)
    }

    fn row_values(&self, row: u32) -> &[f32] {
        let start = row as usize * self.channels;
        &self.values[start..start + self.channels]
    }
}
