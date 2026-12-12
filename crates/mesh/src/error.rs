/// Everything that can go wrong at this crate's boundaries.
#[derive(Debug, thiserror::Error)]
pub enum MeshError {
    #[error("{what}: expected {expected} entries, got {actual}")]
    LengthMismatch {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("voxel {coord:?} is outside a grid of resolution {resolution}")]
    VoxelOutOfRange { coord: [u32; 3], resolution: u32 },
    #[error("the bake needs {expected} attribute channels, the field has {actual}")]
    ChannelCount { expected: usize, actual: usize },
    #[error("a {texture_size} px texture cannot hold {charts} texel blocks")]
    AtlasTooSmall { texture_size: u32, charts: usize },
    #[error("invalid GLB: {0}")]
    InvalidGlb(String),
    #[error(transparent)]
    Image(#[from] image::ImageError),
}
