use crate::MeshError;

const EMPTY: u64 = u64::MAX;

/// Hash lookup from a voxel coordinate to its row in the caller's arrays.
#[derive(Debug, Clone)]
pub struct VoxelIndex {
    resolution: u32,
    shift: u32,
    keys: Vec<u64>,
    rows: Vec<u32>,
}

impl VoxelIndex {
    /// Indexes `coords`; row i is `coords[i]`. A repeated coordinate keeps its last row.
    pub fn new(resolution: u32, coords: &[[u32; 3]]) -> Result<Self, MeshError> {
        let outside = |coord: &&[u32; 3]| coord.iter().any(|&v| v >= resolution);
        if let Some(&coord) = coords.iter().find(outside) {
            return Err(MeshError::VoxelOutOfRange { coord, resolution });
        }
        let bits = (coords.len().max(1) * 2)
            .next_power_of_two()
            .trailing_zeros();
        let slots = 1usize << bits;
        let mut index = Self {
            resolution,
            shift: 64 - bits,
            keys: vec![EMPTY; slots],
            rows: vec![0; slots],
        };
        for (row, coord) in coords.iter().enumerate() {
            index.insert(index.key(*coord), row as u32);
        }
        Ok(index)
    }

    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    /// The row of the voxel at `coord`, or `None` when it is absent or outside the grid.
    pub fn row(&self, coord: [i32; 3]) -> Option<u32> {
        let resolution = self.resolution as i32;
        if coord.iter().any(|&v| v < 0 || v >= resolution) {
            return None;
        }
        let key = self.key(coord.map(|v| v as u32));
        let mut slot = self.first_slot(key);
        while self.keys[slot] != EMPTY {
            if self.keys[slot] == key {
                return Some(self.rows[slot]);
            }
            slot = (slot + 1) & (self.keys.len() - 1);
        }
        None
    }

    fn key(&self, coord: [u32; 3]) -> u64 {
        let resolution = u64::from(self.resolution);
        u64::from(coord[0]) + resolution * (u64::from(coord[1]) + resolution * u64::from(coord[2]))
    }

    fn first_slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    fn insert(&mut self, key: u64, row: u32) {
        let mut slot = self.first_slot(key);
        while self.keys[slot] != EMPTY && self.keys[slot] != key {
            slot = (slot + 1) & (self.keys.len() - 1);
        }
        self.keys[slot] = key;
        self.rows[slot] = row;
    }
}
