use ion_hal::Region;
use ion_kernels::linear::{LinearLayout, LinearWeights, WeightFormat};
use ion_model::arch::fp8_scale_shape;
use ion_model::{Dtype, Model};

use super::tensor::{check_shape_and_bytes, read_scalar_f32};
use super::{Nvfp4Parts, WeightArenas, nvfp4_tile};

use crate::error::{EngineError, Result};
use crate::plan::Pool;

/// Resolves NVFP4 packed weights, FP8 E4M3 group-16 scales, and the multiplicative
/// per-tensor scale for either `compressed-tensors` (`.weight_packed` +
/// `.weight_global_scale`, inverted as `1.0 / global_scale`) or ModelOpt
/// (`.weight` U8 + `.weight_scale_2`).
fn resolve_nvfp4_parts<'a>(
    model: &'a Model,
    base: &str,
    out_features: usize,
    in_features: usize,
) -> Result<Option<Nvfp4Parts<'a>>> {
    let packed_name = format!("{base}.weight_packed");
    let plain_name = format!("{base}.weight");
    let (data_name, data_info, data_bytes, is_compressed) =
        if let Some((info, bytes)) = model.weights.tensor(&packed_name) {
            (packed_name, info, bytes, true)
        } else if let Some((info, bytes)) = model.weights.tensor(&plain_name)
            && info.dtype == Dtype::U8
        {
            (plain_name, info, bytes, false)
        } else {
            return Ok(None);
        };

    if data_info.dtype != Dtype::U8 {
        return Err(EngineError::InvalidWeight {
            name: data_name,
            detail: format!("expected U8 NVFP4 weights, got {:?}", data_info.dtype),
        });
    }
    let k_packed = in_features.div_ceil(2) as u64;
    check_shape_and_bytes(
        &data_name,
        &data_info.shape,
        &[out_features as u64, k_packed],
        data_bytes.len(),
        1,
    )?;

    let scale_name = format!("{base}.weight_scale");
    let (s_info, s_bytes) = model
        .weights
        .tensor(&scale_name)
        .ok_or_else(|| EngineError::MissingWeight(scale_name.clone()))?;
    let groups = in_features.div_ceil(16) as u64;
    if s_info.dtype != Dtype::F8E4M3 && s_info.dtype != Dtype::U8 {
        return Err(EngineError::InvalidWeight {
            name: scale_name,
            detail: format!("expected F8E4M3 or U8 scale, got {:?}", s_info.dtype),
        });
    }
    check_shape_and_bytes(
        &scale_name,
        &s_info.shape,
        &[out_features as u64, groups],
        s_bytes.len(),
        1,
    )?;

    let tensor_scale = if is_compressed {
        let g_name = format!("{base}.weight_global_scale");
        let global_scale = read_scalar_f32(model, &g_name)?
            .ok_or_else(|| EngineError::MissingWeight(g_name.clone()))?;
        if global_scale <= 0.0 {
            return Err(EngineError::InvalidWeight {
                name: g_name,
                detail: format!("expected positive weight_global_scale, got {global_scale}"),
            });
        }
        1.0 / global_scale
    } else {
        read_scalar_f32(model, &format!("{base}.weight_scale_2"))?.unwrap_or(1.0)
    };

    Ok(Some(Nvfp4Parts {
        data: data_bytes,
        scales: s_bytes,
        tensor_scale,
    }))
}

#[allow(clippy::type_complexity)]
pub(super) fn upload_linear(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    out_features: usize,
    in_features: usize,
) -> Result<(LinearWeights, Region, Option<Region>, Option<Region>)> {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    if let Some(parts) = resolve_nvfp4_parts(model, base, out_features, in_features)? {
        let layout = match arenas {
            WeightArenas::Discrete {
                tile_nvfp4: true, ..
            } => nvfp4_tile::layout(
                base,
                out_features,
                in_features,
                model.architecture.config().dense_fp4_residual_m8,
            ),
            _ => LinearLayout::RowMajor,
        };
        let packed = (layout != LinearLayout::RowMajor)
            .then(|| nvfp4_tile::pack(&parts, out_features, in_features, layout));
        let (data, scales) = match &packed {
            Some((data, scales)) => (data.as_slice(), scales.as_deref()),
            None => (parts.data, Some(parts.scales)),
        };
        let data_reg = arenas.reserve(pool, data.len())?;
        data_reg.write_from_host(data)?;
        let scale_reg = if let Some(scales) = scales {
            let region = arenas.reserve(pool, scales.len())?;
            region.write_from_host(scales)?;
            Some(region)
        } else {
            None
        };
        let w = LinearWeights {
            layout,
            format: WeightFormat::Nvfp4,
            out_features,
            in_features,
            data: data_reg.device_ptr(),
            scales: scale_reg.as_ref().map(Region::device_ptr),
            zeros_or_meta: None,
            tensor_scale: parts.tensor_scale,
            tensor_scale_hi: parts.tensor_scale,
        };
        return Ok((w, data_reg, scale_reg, None));
    }

    if let Some((info, bytes)) = model.weights.tensor(name) {
        return match info.dtype {
            Dtype::Bf16 => {
                check_shape_and_bytes(
                    name,
                    &info.shape,
                    &[out_features as u64, in_features as u64],
                    bytes.len(),
                    2,
                )?;
                let data_reg = arenas.reserve(pool, bytes.len())?;
                data_reg.write_from_host(bytes)?;
                let w = LinearWeights {
                    layout: LinearLayout::RowMajor,
                    format: WeightFormat::Bf16,
                    out_features,
                    in_features,
                    data: data_reg.device_ptr(),
                    scales: None,
                    zeros_or_meta: None,
                    tensor_scale: 1.0,
                    tensor_scale_hi: 1.0,
                };
                Ok((w, data_reg, None, None))
            }
            Dtype::F8E4M3 => {
                check_shape_and_bytes(
                    name,
                    &info.shape,
                    &[out_features as u64, in_features as u64],
                    bytes.len(),
                    1,
                )?;
                let scale_name = format!("{name}_scale_inv");
                let (s_info, s_bytes) = model
                    .weights
                    .tensor(&scale_name)
                    .ok_or_else(|| EngineError::MissingWeight(scale_name.clone()))?;
                let shape = fp8_scale_shape(out_features as u64, in_features as u64);
                if s_info.dtype != Dtype::F32 {
                    return Err(EngineError::InvalidWeight {
                        name: scale_name,
                        detail: format!("expected F32, got {:?}", s_info.dtype),
                    });
                }
                check_shape_and_bytes(&scale_name, &s_info.shape, &shape, s_bytes.len(), 4)?;

                let data_reg = arenas.reserve(pool, bytes.len())?;
                data_reg.write_from_host(bytes)?;
                let scale_reg = arenas.reserve(pool, s_bytes.len())?;
                scale_reg.write_from_host(s_bytes)?;
                let w = LinearWeights {
                    layout: LinearLayout::RowMajor,
                    format: WeightFormat::Fp8Block128,
                    out_features,
                    in_features,
                    data: data_reg.device_ptr(),
                    scales: Some(scale_reg.device_ptr()),
                    zeros_or_meta: None,
                    tensor_scale: 1.0,
                    tensor_scale_hi: 1.0,
                };
                Ok((w, data_reg, Some(scale_reg), None))
            }
            ref other => Err(EngineError::InvalidWeight {
                name: name.to_owned(),
                detail: format!("unsupported linear weight dtype {other:?}"),
            }),
        };
    }

    // AWQ INT4 checkpoints: supports both row-packed (`[out, ceil(in/8)]` I32 +
    // `[out, groups]` F16 scales + U8 zeros) and standard AutoAWQ GEMM layout
    // (`[in, ceil(out/8)]` I32 + `[groups, out]` F16 scales + `[groups, ceil(out/8)]`
    // I32 packed zeros, repacked cleanly on load, F25).
    let qw_name = format!("{base}.qweight");
    let (qw_info, qw_bytes) = model
        .weights
        .tensor(&qw_name)
        .ok_or_else(|| EngineError::MissingWeight(name.to_owned()))?;
    if qw_info.dtype != Dtype::I32 {
        return Err(EngineError::InvalidWeight {
            name: qw_name,
            detail: format!("expected I32 qweight, got {:?}", qw_info.dtype),
        });
    }
    let sc_name = format!("{base}.scales");
    let (sc_info, sc_bytes) = model
        .weights
        .tensor(&sc_name)
        .ok_or_else(|| EngineError::MissingWeight(sc_name.clone()))?;
    if sc_info.dtype != Dtype::F16 {
        return Err(EngineError::InvalidWeight {
            name: sc_name,
            detail: format!("expected F16 scales, got {:?}", sc_info.dtype),
        });
    }
    let zp_name = format!("{base}.qzeros");
    let (zp_info, zp_bytes) = model
        .weights
        .tensor(&zp_name)
        .ok_or_else(|| EngineError::MissingWeight(zp_name.clone()))?;

    let k_words = in_features.div_ceil(8);
    let out_words = out_features.div_ceil(8);
    let groups = in_features.div_ceil(128);

    let (row_qw, row_sc, row_zp) =
        if qw_info.shape == [in_features as u64, out_words as u64] && zp_info.dtype == Dtype::I32 {
            // Standard AutoAWQ GEMM layout: repack along row/K into our kernel's row-packed layout.
            check_shape_and_bytes(
                &qw_name,
                &qw_info.shape,
                &[in_features as u64, out_words as u64],
                qw_bytes.len(),
                4,
            )?;
            check_shape_and_bytes(
                &sc_name,
                &sc_info.shape,
                &[groups as u64, out_features as u64],
                sc_bytes.len(),
                2,
            )?;
            check_shape_and_bytes(
                &zp_name,
                &zp_info.shape,
                &[groups as u64, out_words as u64],
                zp_bytes.len(),
                4,
            )?;
            repack_autoawq_gemm(
                qw_bytes,
                sc_bytes,
                zp_bytes,
                in_features,
                out_features,
                groups,
            )
        } else {
            check_shape_and_bytes(
                &qw_name,
                &qw_info.shape,
                &[out_features as u64, k_words as u64],
                qw_bytes.len(),
                4,
            )?;
            check_shape_and_bytes(
                &sc_name,
                &sc_info.shape,
                &[out_features as u64, groups as u64],
                sc_bytes.len(),
                2,
            )?;
            if zp_info.dtype != Dtype::U8 {
                return Err(EngineError::InvalidWeight {
                    name: zp_name,
                    detail: format!("expected U8 qzeros, got {:?}", zp_info.dtype),
                });
            }
            check_shape_and_bytes(
                &zp_name,
                &zp_info.shape,
                &[out_features as u64, groups as u64],
                zp_bytes.len(),
                1,
            )?;
            (qw_bytes.to_vec(), sc_bytes.to_vec(), zp_bytes.to_vec())
        };

    let data_reg = arenas.reserve(pool, row_qw.len())?;
    data_reg.write_from_host(&row_qw)?;
    let scale_reg = arenas.reserve(pool, row_sc.len())?;
    scale_reg.write_from_host(&row_sc)?;
    let zp_reg = arenas.reserve(pool, row_zp.len())?;
    zp_reg.write_from_host(&row_zp)?;
    let w = LinearWeights {
        layout: LinearLayout::RowMajor,
        format: WeightFormat::Int4Awq,
        out_features,
        in_features,
        data: data_reg.device_ptr(),
        scales: Some(scale_reg.device_ptr()),
        zeros_or_meta: Some(zp_reg.device_ptr()),
        tensor_scale: 1.0,
        tensor_scale_hi: 1.0,
    };
    Ok((w, data_reg, Some(scale_reg), Some(zp_reg)))
}

/// Uploads a `gate_up` projection whether stored fused (`{prefix}.gate_up_proj`)
/// or split (`{prefix}.gate_proj` + `{prefix}.up_proj`, as in official
/// Qwen4-35B-A3B FP8 and NVFP4 checkpoints, F18).
pub(super) fn upload_gate_up_linear(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    prefix: &str,
    inter: usize,
    in_features: usize,
) -> Result<(LinearWeights, Region, Option<Region>, Option<Region>)> {
    let fused_name = format!("{prefix}.gate_up_proj.weight");
    let fused_packed = format!("{prefix}.gate_up_proj.weight_packed");
    let fused_awq = format!("{prefix}.gate_up_proj.qweight");
    if model.weights.contains(&fused_name)
        || model.weights.contains(&fused_packed)
        || model.weights.contains(&fused_awq)
    {
        return upload_linear(model, arenas, pool, &fused_name, 2 * inter, in_features);
    }

    // Split NVFP4 (`compressed-tensors` or ModelOpt) with independent gate/up tensor scales.
    let gate_base = format!("{prefix}.gate_proj");
    let up_base = format!("{prefix}.up_proj");
    if let Some(gate) = resolve_nvfp4_parts(model, &gate_base, inter, in_features)? {
        let up = resolve_nvfp4_parts(model, &up_base, inter, in_features)?
            .ok_or_else(|| EngineError::MissingWeight(format!("{up_base}.weight")))?;
        let mut combined = Vec::with_capacity(gate.data.len() + up.data.len());
        combined.extend_from_slice(gate.data);
        combined.extend_from_slice(up.data);
        let mut combined_sc = Vec::with_capacity(gate.scales.len() + up.scales.len());
        combined_sc.extend_from_slice(gate.scales);
        combined_sc.extend_from_slice(up.scales);
        let out_features = 2 * inter;
        let layout = match arenas {
            WeightArenas::Discrete {
                tile_nvfp4: true, ..
            } => nvfp4_tile::layout(
                prefix,
                out_features,
                in_features,
                model.architecture.config().dense_fp4_residual_m8,
            ),
            _ => LinearLayout::RowMajor,
        };
        let tiled = (layout != LinearLayout::RowMajor).then(|| {
            let parts = Nvfp4Parts {
                data: &combined,
                scales: &combined_sc,
                tensor_scale: gate.tensor_scale,
            };
            nvfp4_tile::pack(&parts, out_features, in_features, layout)
        });
        let (data_slice, scale_slice) = match &tiled {
            Some((d, sc)) => (d.as_slice(), sc.as_deref()),
            None => (combined.as_slice(), Some(combined_sc.as_slice())),
        };
        let data_reg = arenas.reserve(pool, data_slice.len())?;
        data_reg.write_from_host(data_slice)?;
        let scale_reg = if let Some(sc) = scale_slice {
            let reg = arenas.reserve(pool, sc.len())?;
            reg.write_from_host(sc)?;
            Some(reg)
        } else {
            None
        };
        return Ok((
            LinearWeights {
                layout,
                format: WeightFormat::Nvfp4,
                out_features,
                in_features,
                data: data_reg.device_ptr(),
                scales: scale_reg.as_ref().map(Region::device_ptr),
                zeros_or_meta: None,
                tensor_scale: gate.tensor_scale,
                tensor_scale_hi: up.tensor_scale,
            },
            data_reg,
            scale_reg,
            None,
        ));
    }

    let gate_name = format!("{gate_base}.weight");
    let up_name = format!("{up_base}.weight");
    let (g_info, g_bytes) = model
        .weights
        .tensor(&gate_name)
        .ok_or_else(|| EngineError::MissingWeight(gate_name.clone()))?;
    let (u_info, u_bytes) = model
        .weights
        .tensor(&up_name)
        .ok_or_else(|| EngineError::MissingWeight(up_name.clone()))?;
    if g_info.dtype != u_info.dtype {
        return Err(EngineError::InvalidWeight {
            name: prefix.to_owned(),
            detail: format!(
                "gate_proj ({:?}) and up_proj ({:?}) dtypes differ",
                g_info.dtype, u_info.dtype
            ),
        });
    }
    match g_info.dtype {
        Dtype::Bf16 => {
            check_shape_and_bytes(
                &gate_name,
                &g_info.shape,
                &[inter as u64, in_features as u64],
                g_bytes.len(),
                2,
            )?;
            check_shape_and_bytes(
                &up_name,
                &u_info.shape,
                &[inter as u64, in_features as u64],
                u_bytes.len(),
                2,
            )?;
            let mut combined = Vec::with_capacity(g_bytes.len() + u_bytes.len());
            combined.extend_from_slice(g_bytes);
            combined.extend_from_slice(u_bytes);
            let data_reg = arenas.reserve(pool, combined.len())?;
            data_reg.write_from_host(&combined)?;
            Ok((
                LinearWeights {
                    layout: LinearLayout::RowMajor,
                    format: WeightFormat::Bf16,
                    out_features: 2 * inter,
                    in_features,
                    data: data_reg.device_ptr(),
                    scales: None,
                    zeros_or_meta: None,
                    tensor_scale: 1.0,
                    tensor_scale_hi: 1.0,
                },
                data_reg,
                None,
                None,
            ))
        }
        Dtype::F8E4M3 => {
            check_shape_and_bytes(
                &gate_name,
                &g_info.shape,
                &[inter as u64, in_features as u64],
                g_bytes.len(),
                1,
            )?;
            check_shape_and_bytes(
                &up_name,
                &u_info.shape,
                &[inter as u64, in_features as u64],
                u_bytes.len(),
                1,
            )?;
            let g_sc_name = format!("{gate_name}_scale_inv");
            let u_sc_name = format!("{up_name}_scale_inv");
            let (gs_info, gs_bytes) = model
                .weights
                .tensor(&g_sc_name)
                .ok_or_else(|| EngineError::MissingWeight(g_sc_name.clone()))?;
            let (us_info, us_bytes) = model
                .weights
                .tensor(&u_sc_name)
                .ok_or_else(|| EngineError::MissingWeight(u_sc_name.clone()))?;
            let shape = fp8_scale_shape(inter as u64, in_features as u64);
            check_shape_and_bytes(&g_sc_name, &gs_info.shape, &shape, gs_bytes.len(), 4)?;
            check_shape_and_bytes(&u_sc_name, &us_info.shape, &shape, us_bytes.len(), 4)?;
            let mut combined = Vec::with_capacity(g_bytes.len() + u_bytes.len());
            combined.extend_from_slice(g_bytes);
            combined.extend_from_slice(u_bytes);
            let mut combined_sc = Vec::with_capacity(gs_bytes.len() + us_bytes.len());
            combined_sc.extend_from_slice(gs_bytes);
            combined_sc.extend_from_slice(us_bytes);
            let data_reg = arenas.reserve(pool, combined.len())?;
            data_reg.write_from_host(&combined)?;
            let scale_reg = arenas.reserve(pool, combined_sc.len())?;
            scale_reg.write_from_host(&combined_sc)?;
            Ok((
                LinearWeights {
                    layout: LinearLayout::RowMajor,
                    format: WeightFormat::Fp8Block128,
                    out_features: 2 * inter,
                    in_features,
                    data: data_reg.device_ptr(),
                    scales: Some(scale_reg.device_ptr()),
                    zeros_or_meta: None,
                    tensor_scale: 1.0,
                    tensor_scale_hi: 1.0,
                },
                data_reg,
                Some(scale_reg),
                None,
            ))
        }
        ref other => Err(EngineError::InvalidWeight {
            name: gate_name,
            detail: format!("unsupported split gate/up dtype {other:?}"),
        }),
    }
}

/// Converts standard AutoAWQ GEMM tensors (`qweight [in, out/8]` I32 with
/// AWQ nibble order `[0,2,4,6,1,3,5,7]`, `scales [groups, out]` F16,
/// `qzeros [groups, out/8]` I32) into row-major `[out, in/8]` I32 + `[out, groups]`
/// F16 scales + `[out, groups]` U8 zeros (F25).
fn repack_autoawq_gemm(
    qw_bytes: &[u8],
    sc_bytes: &[u8],
    zp_bytes: &[u8],
    in_features: usize,
    out_features: usize,
    groups: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let out_words = out_features.div_ceil(8);
    let k_words = in_features.div_ceil(8);

    let mut row_qw_words = vec![0u32; out_features * k_words];
    for k in 0..in_features {
        let kw = k >> 3;
        let k_shift = 4 * (k & 7);
        for ow in 0..out_words {
            let off = (k * out_words + ow) * 4;
            let word = u32::from_le_bytes(qw_bytes[off..off + 4].try_into().unwrap());
            for (slot, &logical_lane) in AWQ_ORDER.iter().enumerate() {
                let n = ow * 8 + logical_lane;
                if n < out_features {
                    let nib = (word >> (4 * slot)) & 0xFu32;
                    row_qw_words[n * k_words + kw] |= nib << k_shift;
                }
            }
        }
    }
    let mut row_qw = Vec::with_capacity(row_qw_words.len() * 4);
    for w in row_qw_words {
        row_qw.extend_from_slice(&w.to_le_bytes());
    }

    let mut row_sc = vec![0u8; out_features * groups * 2];
    for g in 0..groups {
        for n in 0..out_features {
            let src = (g * out_features + n) * 2;
            let dst = (n * groups + g) * 2;
            row_sc[dst] = sc_bytes[src];
            row_sc[dst + 1] = sc_bytes[src + 1];
        }
    }

    let mut row_zp = vec![0u8; out_features * groups];
    for g in 0..groups {
        for ow in 0..out_words {
            let off = (g * out_words + ow) * 4;
            let word = u32::from_le_bytes(zp_bytes[off..off + 4].try_into().unwrap());
            for (slot, &logical_lane) in AWQ_ORDER.iter().enumerate() {
                let n = ow * 8 + logical_lane;
                if n < out_features {
                    row_zp[n * groups + g] = ((word >> (4 * slot)) & 0xFu32) as u8;
                }
            }
        }
    }

    (row_qw, row_sc, row_zp)
}
