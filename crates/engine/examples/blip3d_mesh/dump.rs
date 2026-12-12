//! What the GPU stages decoded, saved so the export can be replayed without a
//! GPU. One little-endian file: a header, then one array per voxel attribute.

use std::error::Error;
use std::path::Path;

use ion_engine::media::blip3d::DecodedAsset;
use ion_engine::media::blip3d::shape_decoder::DecodedShape;
use ion_engine::media::blip3d::sparse_decoder::subdivision::SubdivisionGuide;
use ion_mesh::bake::CHANNELS;
use ion_mesh::dual_grid::DualGrid;
use ion_mesh::voxel::VoxelField;

const MAGIC: &[u8; 8] = b"IONB3D01";
const FILE: &str = "decoded.bin";

pub fn write(asset: &DecodedAsset, dir: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(dir)?;
    let grid = &asset.shape.grid;
    let scale = 1.0 / grid.resolution as f32;
    let mut materials = vec![0.0f32; grid.coords.len() * CHANNELS];
    for (coord, out) in grid.coords.iter().zip(materials.chunks_exact_mut(CHANNELS)) {
        let center = coord.map(|v| (v as f32 + 0.5) * scale - 0.5);
        if !asset.materials.sample(center, out) {
            return Err(format!("no material at voxel {coord:?}").into());
        }
    }
    let mut bytes = MAGIC.to_vec();
    bytes.extend(grid.resolution.to_le_bytes());
    bytes.extend((grid.coords.len() as u32).to_le_bytes());
    bytes.extend(grid.coords.iter().flatten().flat_map(|v| v.to_le_bytes()));
    bytes.extend(grid.offsets.iter().flatten().flat_map(|v| v.to_le_bytes()));
    bytes.extend(grid.edge_flags.iter().map(|flags| {
        flags
            .iter()
            .enumerate()
            .fold(0u8, |bits, (axis, &set)| bits | u8::from(set) << axis)
    }));
    bytes.extend(grid.split_weights.iter().flat_map(|v| v.to_le_bytes()));
    bytes.extend(materials.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(dir.join(FILE), bytes)?;
    Ok(())
}

pub fn read(dir: &Path) -> Result<DecodedAsset, Box<dyn Error>> {
    let bytes = std::fs::read(dir.join(FILE))?;
    let mut reader = Reader {
        bytes: bytes.strip_prefix(MAGIC).ok_or("not a BLIP-3D dump")?,
    };
    let resolution = reader.u32s(1)?[0];
    let count = reader.u32s(1)?[0] as usize;
    let coords = triples(reader.u32s(3 * count)?);
    let offsets = triples(reader.f32s(3 * count)?);
    let edge_flags = reader
        .take(count)?
        .iter()
        .map(|bits| [0, 1, 2].map(|axis| bits >> axis & 1 == 1))
        .collect();
    let split_weights = reader.f32s(count)?;
    let materials = reader.f32s(count * CHANNELS)?;
    let field = VoxelField::new(resolution, &coords, CHANNELS, materials)?;
    let grid = DualGrid {
        resolution,
        coords: coords.clone(),
        offsets,
        edge_flags,
        split_weights,
    };
    Ok(DecodedAsset {
        shape: DecodedShape {
            grid,
            guide: SubdivisionGuide {
                level_masks: Vec::new(),
                coords,
                resolution,
            },
        },
        materials: field,
    })
}

fn triples<T: Copy>(values: Vec<T>) -> Vec<[T; 3]> {
    values.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl Reader<'_> {
    fn take(&mut self, len: usize) -> Result<&[u8], Box<dyn Error>> {
        if self.bytes.len() < len {
            return Err("the dump ends early".into());
        }
        let (head, tail) = self.bytes.split_at(len);
        self.bytes = tail;
        Ok(head)
    }

    fn u32s(&mut self, count: usize) -> Result<Vec<u32>, Box<dyn Error>> {
        let words = self.take(4 * count)?.chunks_exact(4);
        Ok(words
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect())
    }

    fn f32s(&mut self, count: usize) -> Result<Vec<f32>, Box<dyn Error>> {
        let words = self.u32s(count)?;
        Ok(words.into_iter().map(f32::from_bits).collect())
    }
}
