//! How a sparse decoder refines its voxels from one level to the next.

/// Children of one voxel. Child `s` sits at `2 * coord + (s & 1, s >> 1 & 1, s >> 2 & 1)`.
pub const CHILDREN: usize = 8;

/// The refinement a shape decode took. The material decoder replays it to reach
/// the same voxels in the same row order.
#[derive(Clone, Debug, Default)]
pub struct SubdivisionGuide {
    /// One entry per subdividing level, coarsest first: for each voxel of that
    /// level in row order, bit `s` is set when child `s` exists.
    pub level_masks: Vec<Vec<u8>>,
    /// Voxels of the finest level in decoder row order.
    pub coords: Vec<[u32; 3]>,
    /// Edge length of the finest grid.
    pub resolution: u32,
}

/// Child mask of each voxel from its `[rows, 8]` subdivision logits: a child
/// exists where its logit is positive.
pub(super) fn masks_from_logits(logits: &[f32]) -> Vec<u8> {
    logits
        .chunks_exact(CHILDREN)
        .map(|row| {
            row.iter().enumerate().fold(0u8, |mask, (slot, logit)| {
                mask | (u8::from(*logit > 0.0) << slot)
            })
        })
        .collect()
}

/// The children a level keeps, parent-major with child slots ascending.
pub(super) struct Children {
    pub coords: Vec<[u32; 3]>,
    /// For each child, `parent row * 8 + slot`: the eighth of its parent's
    /// channels it takes its features from.
    pub groups: Vec<u32>,
}

impl Children {
    pub fn of(parents: &[[u32; 3]], masks: &[u8]) -> Self {
        let kept = parents
            .iter()
            .zip(masks)
            .enumerate()
            .flat_map(|(row, (coord, mask))| {
                (0..CHILDREN as u32)
                    .filter(move |slot| mask >> slot & 1 == 1)
                    .map(move |slot| {
                        (
                            child_coord(*coord, slot),
                            row as u32 * CHILDREN as u32 + slot,
                        )
                    })
            });
        let (coords, groups) = kept.unzip();
        Self { coords, groups }
    }
}

fn child_coord(parent: [u32; 3], slot: u32) -> [u32; 3] {
    [0, 1, 2].map(|axis| parent[axis] * 2 + (slot >> axis & 1))
}
