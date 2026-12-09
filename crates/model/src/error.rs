use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid JSON in {path}: {source}")]
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error(
        "`{0}` is neither a directory nor a HuggingFace id in the local hub cache \
         (download it first, for example with `hf download {0}`)"
    )]
    NotFound(String),
    #[error("no *.safetensors weights in {0}")]
    NoWeights(PathBuf),
    #[error("invalid safetensors file {path}: {reason}")]
    InvalidSafetensors { path: PathBuf, reason: String },
    #[error("unsupported architecture `{0}`; supported: {1}")]
    UnsupportedArchitecture(String, String),
    #[error("invalid model config: {0}")]
    InvalidConfig(String),
    #[error("invalid tokenizer: {0}")]
    InvalidTokenizer(String),
}

pub type Result<T> = std::result::Result<T, ModelError>;
