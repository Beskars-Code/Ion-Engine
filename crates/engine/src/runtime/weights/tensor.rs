use ion_hal::DevicePtr;
use ion_kernels::linear::{LinearLayout, LinearWeights, WeightFormat};
use ion_model::{Dtype, Model};

use super::super::ple::{bf16_to_f32, f32_to_bf16};
use super::WeightArenas;

use crate::error::{EngineError, Result};
use crate::plan::Pool;

/// Reads a scalar (`[]` or `[1]`) F32 tensor value from the checkpoint.
pub(super) fn read_scalar_f32(model: &Model, name: &str) -> Result<Option<f32>> {
    let Some((info, bytes)) = model.weights.tensor(name) else {
        return Ok(None);
    };
    if info.dtype != Dtype::F32 || bytes.len() != 4 {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected scalar F32, got {:?}", info.dtype),
        });
    }
    let val = f32::from_le_bytes(bytes.try_into().unwrap());
    if !val.is_finite() {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("non-finite scale value {val}"),
        });
    }
    Ok(Some(val))
}

pub(super) fn check_shape_and_bytes(
    name: &str,
    actual_shape: &[u64],
    expected_shape: &[u64],
    actual_bytes: usize,
    elem_bytes: usize,
) -> Result<()> {
    if actual_shape != expected_shape {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected shape {expected_shape:?}, got {actual_shape:?}"),
        });
    }
    let expected_bytes = expected_shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|n| acc.checked_mul(n))
        })
        .and_then(|elems| elems.checked_mul(elem_bytes))
        .ok_or_else(|| EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: "shape byte count overflow".to_owned(),
        })?;
    if actual_bytes != expected_bytes {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected {expected_bytes} bytes, got {actual_bytes}"),
        });
    }
    Ok(())
}

pub(super) fn upload_raw(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    expected_dtype: Dtype,
    expected_shape: &[u64],
) -> Result<DevicePtr> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if info.dtype != expected_dtype {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected dtype {:?}, got {:?}", expected_dtype, info.dtype),
        });
    }
    let elem_bytes = expected_dtype.byte_size().unwrap_or(0);
    check_shape_and_bytes(name, &info.shape, expected_shape, bytes.len(), elem_bytes)?;
    let region = arenas.reserve(pool, bytes.len())?;
    region.write_from_host(bytes)?;
    Ok(region.device_ptr())
}

/// Uploads a BF16 `Qwen4MoeTextRMSNorm` weight shifted by `+1.0` (`output * (1.0 + weight)`).
pub(super) fn upload_bf16_plus_one(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    expected_shape: &[u64],
) -> Result<DevicePtr> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if info.dtype != Dtype::Bf16 {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected dtype Bf16, got {:?}", info.dtype),
        });
    }
    check_shape_and_bytes(name, &info.shape, expected_shape, bytes.len(), 2)?;
    let mut shifted = Vec::with_capacity(bytes.len());
    for chunk in bytes.chunks_exact(2) {
        let v = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) + 1.0;
        shifted.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    let region = arenas.reserve(pool, shifted.len())?;
    region.write_from_host(&shifted)?;
    Ok(region.device_ptr())
}

/// Uploads an F32 or BF16 1D vector as F32 (`A_log` and `dt_bias` in official HF Qwen4 are BF16).
pub(super) fn upload_f32_or_bf16_as_f32(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    expected_shape: &[u64],
) -> Result<DevicePtr> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    match info.dtype {
        Dtype::F32 => {
            check_shape_and_bytes(name, &info.shape, expected_shape, bytes.len(), 4)?;
            let region = arenas.reserve(pool, bytes.len())?;
            region.write_from_host(bytes)?;
            Ok(region.device_ptr())
        }
        Dtype::Bf16 => {
            check_shape_and_bytes(name, &info.shape, expected_shape, bytes.len(), 2)?;
            let mut f32_bytes = Vec::with_capacity(bytes.len() * 2);
            for chunk in bytes.chunks_exact(2) {
                let v = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                f32_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let region = arenas.reserve(pool, f32_bytes.len())?;
            region.write_from_host(&f32_bytes)?;
            Ok(region.device_ptr())
        }
        ref other => Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected F32 or Bf16, got {other:?}"),
        }),
    }
}

/// Uploads a raw tensor accepting any of `allowed_shapes` with identical flat byte layout.
pub(super) fn upload_raw_shape_any(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    expected_dtype: Dtype,
    allowed_shapes: &[&[u64]],
) -> Result<DevicePtr> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if info.dtype != expected_dtype {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected dtype {:?}, got {:?}", expected_dtype, info.dtype),
        });
    }
    let elem_bytes = expected_dtype.byte_size().unwrap_or(0);
    if let Some(matched) = allowed_shapes.iter().find(|&&s| info.shape == s) {
        check_shape_and_bytes(name, &info.shape, matched, bytes.len(), elem_bytes)?;
        let region = arenas.reserve(pool, bytes.len())?;
        region.write_from_host(bytes)?;
        return Ok(region.device_ptr());
    }
    Err(EngineError::InvalidWeight {
        name: name.to_owned(),
        detail: format!("expected one of {allowed_shapes:?}, got {:?}", info.shape),
    })
}

/// Concatenates two BF16 linear matrices `[a_rows, cols]` + `[b_rows, cols]` along rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn upload_concat_bf16_rows(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    a_name: &str,
    b_name: &str,
    a_rows: usize,
    b_rows: usize,
    cols: usize,
) -> Result<LinearWeights> {
    let (a_info, a_bytes) = model
        .weights
        .tensor(a_name)
        .ok_or_else(|| EngineError::MissingWeight(a_name.to_owned()))?;
    let (b_info, b_bytes) = model
        .weights
        .tensor(b_name)
        .ok_or_else(|| EngineError::MissingWeight(b_name.to_owned()))?;
    if a_info.dtype != Dtype::Bf16 || b_info.dtype != Dtype::Bf16 {
        return Err(EngineError::InvalidWeight {
            name: a_name.to_owned(),
            detail: format!(
                "expected Bf16 for split linear concat, got {:?}/{:?}",
                a_info.dtype, b_info.dtype
            ),
        });
    }
    check_shape_and_bytes(
        a_name,
        &a_info.shape,
        &[a_rows as u64, cols as u64],
        a_bytes.len(),
        2,
    )?;
    check_shape_and_bytes(
        b_name,
        &b_info.shape,
        &[b_rows as u64, cols as u64],
        b_bytes.len(),
        2,
    )?;
    let mut joined = Vec::with_capacity(a_bytes.len() + b_bytes.len());
    joined.extend_from_slice(a_bytes);
    joined.extend_from_slice(b_bytes);
    let region = arenas.reserve(pool, joined.len())?;
    region.write_from_host(&joined)?;
    Ok(LinearWeights {
        layout: LinearLayout::RowMajor,
        format: WeightFormat::Bf16,
        out_features: a_rows + b_rows,
        in_features: cols,
        data: region.device_ptr(),
        scales: None,
        zeros_or_meta: None,
        tensor_scale: 1.0,
        tensor_scale_hi: 1.0,
    })
}

/// Splits a fused BF16 linear matrix `[q_rows + k_rows, cols]` along rows into `(q, k)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn upload_split_bf16_rows(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    q_rows: usize,
    k_rows: usize,
    cols: usize,
) -> Result<(LinearWeights, LinearWeights)> {
    let (info, bytes) = model
        .weights
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if info.dtype != Dtype::Bf16 {
        return Err(EngineError::InvalidWeight {
            name: name.to_owned(),
            detail: format!("expected Bf16 for fused indexer QK, got {:?}", info.dtype),
        });
    }
    check_shape_and_bytes(
        name,
        &info.shape,
        &[(q_rows + k_rows) as u64, cols as u64],
        bytes.len(),
        2,
    )?;
    let q_bytes_len = q_rows * cols * 2;
    let q_reg = arenas.reserve(pool, q_bytes_len)?;
    q_reg.write_from_host(&bytes[..q_bytes_len])?;
    let k_reg = arenas.reserve(pool, bytes.len() - q_bytes_len)?;
    k_reg.write_from_host(&bytes[q_bytes_len..])?;
    Ok((
        LinearWeights {
            layout: LinearLayout::RowMajor,
            format: WeightFormat::Bf16,
            out_features: q_rows,
            in_features: cols,
            data: q_reg.device_ptr(),
            scales: None,
            zeros_or_meta: None,
            tensor_scale: 1.0,
            tensor_scale_hi: 1.0,
        },
        LinearWeights {
            layout: LinearLayout::RowMajor,
            format: WeightFormat::Bf16,
            out_features: k_rows,
            in_features: cols,
            data: k_reg.device_ptr(),
            scales: None,
            zeros_or_meta: None,
            tensor_scale: 1.0,
            tensor_scale_hi: 1.0,
        },
    ))
}
