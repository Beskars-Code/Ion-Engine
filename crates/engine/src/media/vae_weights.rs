use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use ion_model::{Dtype, WeightIndex};

use crate::error::{EngineError, Result};
use crate::media::streaming::{GpuBuffer, bf16_bytes_to_f32, f32_to_bf16_bytes, fp16_bytes_to_f32};

pub(super) struct VaeWeights {
    pub index: WeightIndex,
    f32_cache: RefCell<HashMap<String, Rc<GpuBuffer>>>,
    bf16_cache: RefCell<HashMap<String, Rc<GpuBuffer>>>,
}

impl VaeWeights {
    pub fn open(paths: &[PathBuf]) -> Result<Self> {
        Ok(Self {
            index: WeightIndex::open_files(paths)?,
            f32_cache: RefCell::new(HashMap::new()),
            bf16_cache: RefCell::new(HashMap::new()),
        })
    }

    pub fn f32(&self, key: &str, elements: usize) -> Result<Rc<GpuBuffer>> {
        if let Some(buffer) = self.f32_cache.borrow().get(key) {
            return Ok(Rc::clone(buffer));
        }
        let buffer = Rc::new(load_f32(&self.index, key, elements)?);
        self.f32_cache
            .borrow_mut()
            .insert(key.to_owned(), Rc::clone(&buffer));
        Ok(buffer)
    }

    pub fn optional_f32(&self, key: &str, elements: usize) -> Result<Option<Rc<GpuBuffer>>> {
        self.index
            .contains(key)
            .then(|| self.f32(key, elements))
            .transpose()
    }

    pub fn bf16(&self, key: &str, elements: usize) -> Result<Rc<GpuBuffer>> {
        if let Some(buffer) = self.bf16_cache.borrow().get(key) {
            return Ok(Rc::clone(buffer));
        }
        let (dtype, bytes) = checked_float_tensor(&self.index, key, Some(elements))?;
        let buffer = Rc::new(if dtype == Dtype::Bf16 {
            GpuBuffer::from_bytes(bytes)?
        } else {
            GpuBuffer::from_bytes(&f32_to_bf16_bytes(&to_f32(dtype, bytes)))?
        });
        self.bf16_cache
            .borrow_mut()
            .insert(key.to_owned(), Rc::clone(&buffer));
        Ok(buffer)
    }
}

pub(super) fn load_f32(weights: &WeightIndex, key: &str, elements: usize) -> Result<GpuBuffer> {
    let (dtype, bytes) = checked_float_tensor(weights, key, Some(elements))?;
    GpuBuffer::from_f32(&to_f32(dtype, bytes))
}

pub(super) fn read_float_tensor(
    weights: &WeightIndex,
    key: &str,
    elements: Option<usize>,
) -> Result<Vec<f32>> {
    let (dtype, bytes) = checked_float_tensor(weights, key, elements)?;
    Ok(to_f32(dtype, bytes))
}

fn to_f32(dtype: Dtype, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::F16 => fp16_bytes_to_f32(bytes),
        Dtype::Bf16 => bf16_bytes_to_f32(bytes),
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        _ => unreachable!(),
    }
}

fn checked_float_tensor<'a>(
    weights: &'a WeightIndex,
    key: &str,
    expected_elems: Option<usize>,
) -> Result<(Dtype, &'a [u8])> {
    let (info, bytes) = weights
        .tensor(key)
        .ok_or_else(|| EngineError::MissingWeight(key.to_owned()))?;
    let elem_bytes = match info.dtype {
        Dtype::F16 | Dtype::Bf16 => 2usize,
        Dtype::F32 => 4usize,
        ref other => {
            return Err(EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: format!("expected F16/BF16/F32 tensor, got {other:?}"),
            });
        }
    };
    let shape_elems: usize = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or_else(|| EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!("shape overflow for {:?}", info.shape),
        })?;
    let expected_bytes =
        shape_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| EngineError::InvalidWeight {
                name: key.to_owned(),
                detail: "tensor byte size overflow".into(),
            })?;
    if bytes.len() != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "tensor byte length {} != expected {} for {:?} {:?}",
                bytes.len(),
                expected_bytes,
                info.dtype,
                info.shape
            ),
        });
    }
    if let Some(expected) = expected_elems
        && shape_elems != expected
    {
        return Err(EngineError::InvalidWeight {
            name: key.to_owned(),
            detail: format!(
                "expected {expected} elements, got {shape_elems} (shape {:?})",
                info.shape
            ),
        });
    }
    Ok((info.dtype.clone(), bytes))
}
