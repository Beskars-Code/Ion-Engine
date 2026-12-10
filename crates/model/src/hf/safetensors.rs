//! Zero-copy safetensors reader: the file is memory-mapped once and tensors
//! are borrowed slices of the mapping.
//!
//! Layout: an 8-byte little-endian header length, a JSON header mapping each
//! tensor name to `{dtype, shape, data_offsets}`, then the raw data region.

use std::collections::BTreeMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{ModelError, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
    F8E4M3,
    F8E5M2,
    U8,
    I8,
    I32,
    I64,
    /// Any dtype this reader does not interpret (packed FP4, scale types, ...).
    Other(String),
}

impl Dtype {
    pub fn byte_size(&self) -> Option<usize> {
        match self {
            Self::Bf16 | Self::F16 => Some(2),
            Self::F32 | Self::I32 => Some(4),
            Self::F8E4M3 | Self::F8E5M2 | Self::U8 | Self::I8 => Some(1),
            Self::I64 => Some(8),
            Self::Other(_) => None,
        }
    }

    fn parse(name: &str) -> Self {
        match name {
            "BF16" => Self::Bf16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E5M2" => Self::F8E5M2,
            "U8" => Self::U8,
            "I8" => Self::I8,
            "I32" => Self::I32,
            "I64" => Self::I64,
            other => Self::Other(other.to_owned()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Byte range within the file's data region.
    pub data: Range<usize>,
}

impl TensorInfo {
    pub fn bytes(&self) -> usize {
        self.data.len()
    }
}

pub struct SafetensorsFile {
    path: PathBuf,
    mmap: Mmap,
    data_start: usize,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorInfo>,
}

#[derive(Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [usize; 2],
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let invalid = |reason: String| ModelError::InvalidSafetensors {
            path: path.to_path_buf(),
            reason,
        };
        let file = File::open(path).map_err(|source| ModelError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        // SAFETY: checkpoints are treated as read-only; mutating a shard while
        // it is being served is outside the supported workflow.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|source| ModelError::Io {
            path: path.to_path_buf(),
            source,
        })?;

        let header_len = mmap
            .get(..8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()) as usize)
            .ok_or_else(|| invalid("shorter than 8 bytes".into()))?;
        let data_start = 8usize
            .checked_add(header_len)
            .filter(|&end| end <= mmap.len())
            .ok_or_else(|| invalid(format!("header length {header_len} exceeds file")))?;
        let header: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_start])
                .map_err(|error| invalid(format!("header JSON: {error}")))?;

        let data_len = mmap.len() - data_start;
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        for (name, value) in header {
            if name == "__metadata__" {
                if let Some(map) = value.as_object() {
                    for (k, v) in map {
                        if let Some(s) = v.as_str() {
                            metadata.insert(k.clone(), s.to_owned());
                        }
                    }
                }
                continue;
            }
            let raw: RawTensor = serde_json::from_value(value)
                .map_err(|error| invalid(format!("tensor `{name}`: {error}")))?;
            let [start, end] = raw.data_offsets;
            if start > end || end > data_len {
                return Err(invalid(format!("tensor `{name}` offsets out of range")));
            }
            let dtype = Dtype::parse(&raw.dtype);
            if let Some(elem_bytes) = dtype.byte_size() {
                let expected = raw
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| {
                        usize::try_from(d).ok().and_then(|n| acc.checked_mul(n))
                    })
                    .and_then(|elems| elems.checked_mul(elem_bytes))
                    .ok_or_else(|| invalid(format!("tensor `{name}` shape overflows usize")))?;
                let actual = end - start;
                if actual != expected {
                    return Err(invalid(format!(
                        "tensor `{name}` byte length {actual} does not match shape {:?} x {:?} ({expected} bytes)",
                        raw.shape, dtype
                    )));
                }
            }
            tensors.insert(
                name,
                TensorInfo {
                    dtype,
                    shape: raw.shape,
                    data: start..end,
                },
            );
        }

        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            data_start,
            metadata,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    /// The tensor's raw bytes, borrowed from the mapping.
    pub fn data(&self, info: &TensorInfo) -> &[u8] {
        &self.mmap[self.data_start + info.data.start..self.data_start + info.data.end]
    }
}
