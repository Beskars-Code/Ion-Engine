use ion_hal::HalError;

#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    #[error(transparent)]
    Hal(#[from] HalError),
    #[error("CUDA kernels were not built: {0}")]
    NotBuilt(&'static str),
    #[error("kernel image `{0}` is not embedded in this build")]
    MissingImage(&'static str),
    #[error("{backend} is not implemented yet (lands in {milestone})")]
    Pending {
        backend: &'static str,
        milestone: &'static str,
    },
    #[error("invalid W3 launch: {0}")]
    InvalidW3(&'static str),
    #[error("invalid media linear arguments: {0}")]
    InvalidArgs(String),
    #[error("sanity kernel wrote {actual} at index {index}, expected {expected}")]
    SanityMismatch {
        index: usize,
        expected: u32,
        actual: u32,
    },
}

pub type Result<T> = std::result::Result<T, KernelError>;
