use ion_kernels::linear::{LinearLayout, LinearWeights, WeightFormat};
use ion_model::{Dtype, Model};

use super::linear::upload_linear;
use super::tensor::{upload_bf16_plus_one, upload_raw};
use super::{FinalNormWeights, HyperConnWeights, WeightArenas};

use crate::error::Result;
use crate::plan::Pool;

pub(super) fn load_gated_mixer(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    prefix: &str,
    h: usize,
    b: usize,
    r: usize,
) -> Result<FinalNormWeights> {
    let bh = b * h;
    Ok(FinalNormWeights::GatedMixer {
        hc_norm: upload_bf16_plus_one(
            model,
            arenas,
            pool,
            &format!("{prefix}.hc_norm.weight"),
            &[bh as u64],
        )?,
        in_down: upload_hyperconn_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.input_mix_weight_down.weight"),
            r,
            bh,
        )?,
        in_up: upload_hyperconn_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.input_mix_weight_up.weight"),
            bh,
            r,
        )?,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_gated_residual(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    prefix: &str,
    h: usize,
    b: usize,
    r: usize,
) -> Result<HyperConnWeights> {
    let bh = b * h;
    Ok(HyperConnWeights::GatedResidual {
        hc_norm: upload_bf16_plus_one(
            model,
            arenas,
            pool,
            &format!("{prefix}.hc_norm.weight"),
            &[bh as u64],
        )?,
        in_down: upload_hyperconn_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.input_mix_weight_down.weight"),
            r,
            bh,
        )?,
        in_up: upload_hyperconn_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.input_mix_weight_up.weight"),
            bh,
            r,
        )?,
        block_inject: upload_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.block_inject_weight.weight"),
            b,
            bh,
        )?
        .0,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_hyperconn(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    norm_name: &str,
    prefix: &str,
    h: usize,
    b: usize,
    r: usize,
) -> Result<HyperConnWeights> {
    Ok(HyperConnWeights::Legacy {
        norm: upload_raw(model, arenas, pool, norm_name, Dtype::Bf16, &[h as u64])?,
        in_down: upload_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.in_down.weight"),
            r,
            b * h,
        )?
        .0,
        in_up: upload_linear(model, arenas, pool, &format!("{prefix}.in_up.weight"), b, r)?.0,
        out_down: upload_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.out_down.weight"),
            r,
            h,
        )?
        .0,
        out_up: upload_linear(
            model,
            arenas,
            pool,
            &format!("{prefix}.out_up.weight"),
            b,
            r,
        )?
        .0,
    })
}

/// Uploads a HyperConnections `in_down` (`[256, 8192]`) or `in_up` (`[8192, 256]`) matrix,
/// quantizing BF16 weights on the fly to FP8 E4M3fn Block-128 when `arenas.fp8_hyperconn()` is set.
fn upload_hyperconn_linear(
    model: &Model,
    arenas: &mut WeightArenas,
    pool: Pool,
    name: &str,
    out_features: usize,
    in_features: usize,
) -> Result<LinearWeights> {
    if arenas.fp8_hyperconn()
        && matches!((out_features, in_features), (256, 8192) | (8192, 256))
        && let Some((info, bytes)) = model.weights.tensor(name)
        && info.dtype == Dtype::Bf16
        && info.shape == [out_features as u64, in_features as u64]
    {
        let (fp8_data, scale_bytes) =
            quantize_bf16_to_fp8_block128(bytes, out_features, in_features);
        let data_reg = arenas.reserve(pool, fp8_data.len())?;
        data_reg.write_from_host(&fp8_data)?;
        let scale_reg = arenas.reserve(pool, scale_bytes.len())?;
        scale_reg.write_from_host(&scale_bytes)?;
        return Ok(LinearWeights {
            layout: LinearLayout::RowMajor,
            format: WeightFormat::Fp8Block128,
            out_features,
            in_features,
            data: data_reg.device_ptr(),
            scales: Some(scale_reg.device_ptr()),
            zeros_or_meta: None,
            tensor_scale: 1.0,
            tensor_scale_hi: 1.0,
        });
    }
    Ok(upload_linear(model, arenas, pool, name, out_features, in_features)?.0)
}

#[inline]
fn f32_to_fp8_e4m3fn(v: f32) -> u8 {
    if !v.is_finite() {
        return 0x7E;
    }
    let clamped = v.clamp(-448.0, 448.0);
    let sign = if clamped.is_sign_negative() {
        0x80u8
    } else {
        0u8
    };
    let a = clamped.abs();
    if a == 0.0 {
        return 0;
    }
    if a < 0.015625 {
        let q = (a * 512.0).round_ties_even() as u8;
        return sign | q.min(8);
    }
    let bits = a.to_bits();
    let mut exp = (((bits >> 23) & 0xFF) as i32) - 127 + 7;
    let mant = bits & 0x007F_FFFF;
    let mut m3 = mant >> 20;
    let rem = mant & 0x000F_FFFF;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            exp += 1;
        }
    }
    if exp > 15 || (exp == 15 && m3 > 6) {
        return sign | 0x7E;
    }
    sign | ((exp as u8) << 3) | (m3 as u8)
}

/// Quantizes a row-major `[rows, cols]` BF16 matrix (`rows % 128 == 0, cols % 128 == 0`)
/// into FP8 E4M3fn weights `[rows, cols]` + FP32 `scale_inv[rows / 128, cols / 128]`.
fn quantize_bf16_to_fp8_block128(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    let r_blocks = rows / 128;
    let c_blocks = cols / 128;
    let mut out_fp8 = vec![0u8; rows * cols];
    let mut scales_f32 = vec![0.0f32; r_blocks * c_blocks];
    for rb in 0..r_blocks {
        let r0 = rb * 128;
        for cb in 0..c_blocks {
            let c0 = cb * 128;
            let mut max_abs = 0.0f32;
            for r in r0..r0 + 128 {
                let row_off = (r * cols + c0) * 2;
                let slice = &bf16_bytes[row_off..row_off + 256];
                for pair in slice.chunks_exact(2) {
                    let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
                    let a = f32::from_bits(bits).abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
            let scale = (max_abs / 448.0).max(1e-12);
            let inv_scale = 1.0 / scale;
            scales_f32[rb * c_blocks + cb] = scale;
            for r in r0..r0 + 128 {
                let src_off = (r * cols + c0) * 2;
                let dst_off = r * cols + c0;
                let src_slice = &bf16_bytes[src_off..src_off + 256];
                let dst_slice = &mut out_fp8[dst_off..dst_off + 128];
                for (dst, pair) in dst_slice.iter_mut().zip(src_slice.chunks_exact(2)) {
                    let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
                    *dst = f32_to_fp8_e4m3fn(f32::from_bits(bits) * inv_scale);
                }
            }
        }
    }
    let mut scale_bytes = Vec::with_capacity(scales_f32.len() * 4);
    for s in scales_f32 {
        scale_bytes.extend_from_slice(&s.to_le_bytes());
    }
    (out_fp8, scale_bytes)
}
