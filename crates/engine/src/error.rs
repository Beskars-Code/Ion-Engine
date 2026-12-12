#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("invalid prefix snapshot")]
    InvalidPrefixSnapshot,
    #[error("prefix snapshot I/O: {0}")]
    PrefixSnapshotIo(#[from] std::io::Error),
    #[error(transparent)]
    Hal(#[from] ion_hal::HalError),
    #[error(transparent)]
    Kernel(#[from] ion_kernels::KernelError),
    #[error(transparent)]
    Model(#[from] ion_model::ModelError),
    #[error(transparent)]
    Mesh(#[from] ion_mesh::MeshError),
    #[error("{format} weights need a GPU this device ({sm}) is not")]
    UnsupportedFormat { format: &'static str, sm: String },
    #[error("{what} needs {needed} bytes but only {available} are available")]
    DoesNotFit {
        what: &'static str,
        needed: u64,
        available: u64,
    },
    #[error("missing required weight tensor `{0}`")]
    MissingWeight(String),
    #[error("invalid weight tensor `{name}`: {detail}")]
    InvalidWeight { name: String, detail: String },
    #[error("sequence length {len} exceeds reserved context {max}")]
    SequenceOverflow { len: usize, max: usize },
    #[error("token id {token} is out of range for vocab_size {vocab_size}")]
    InvalidTokenId { token: u32, vocab_size: u32 },
    #[error("cannot sample before a forward pass has produced logits")]
    NoLogitsAvailable,
    #[error(
        "invalid prefill range {start}..{end} (expected start {expected_start}, prompt len {prompt_len})"
    )]
    InvalidPrefillRange {
        start: usize,
        end: usize,
        expected_start: usize,
        prompt_len: usize,
    },
    #[error("unknown sequence id {0}")]
    InvalidSequence(u64),
    #[error("unknown model id `{0}`")]
    UnknownModel(String),
    #[error("model `{model}` does not support `{capability}`")]
    UnsupportedCapability { model: String, capability: String },
    #[error("invalid media request: {0}")]
    InvalidMediaRequest(String),
    #[error("generation cancelled")]
    Cancelled,
    #[error("{what} is not implemented yet (lands in {milestone})")]
    Pending {
        what: &'static str,
        milestone: &'static str,
    },
}

pub type Result<T> = std::result::Result<T, EngineError>;
