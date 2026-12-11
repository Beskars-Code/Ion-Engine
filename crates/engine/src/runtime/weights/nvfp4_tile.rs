use super::{LinearLayout, Nvfp4Parts};

/// Reorder fully aligned dense projections at load time. The target and DFlash
/// share the same LM head descriptor. Dequantized values and scales stay intact.
pub(super) fn layout(
    name: &str,
    rows: usize,
    cols: usize,
    dense_fp4_residual_m8: bool,
) -> LinearLayout {
    if rows % 16 != 0 || cols % 32 != 0 {
        return LinearLayout::RowMajor;
    }
    // Keep shapes handled by `ResidualFp4` (`ion_dense_a4r_m16`) in row-major layout;
    // tile every other aligned NVFP4 matrix (`lm_head`, `out_proj`, `o_proj`, `k/v_proj`,
    // `shared_expert`, `ple.value_proj`) for coalesced `uint2` + `uint16_t` loads.
    if dense_fp4_residual_m8 && cols == 2048 && matches!(rows, 4096 | 8192) {
        return LinearLayout::RowMajor;
    }
    if !dense_fp4_residual_m8
        && [
            ".linear_attn.in_proj_qkv",
            ".linear_attn.in_proj_z",
            ".self_attn.q_proj",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
    {
        LinearLayout::Nvfp4TileInterleaved
    } else {
        LinearLayout::Nvfp4TilePlanes
    }
}

pub(crate) fn pack_planes(
    data: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    let groups = cols / 32;
    let mut packed = vec![0u8; rows / 16 * groups * 256];
    let mut packed_scales = vec![0u8; scales.len()];
    for row_tile in 0..rows / 16 {
        for group in 0..groups {
            let tile = row_tile * groups + group;
            let weights = &mut packed[tile * 256..(tile + 1) * 256];
            let local_scales = &mut packed_scales[tile * 32..(tile + 1) * 32];
            for row in 0..16 {
                let source = row_tile * 16 + row;
                let half = row / 8;
                let base = source * (cols / 2) + group * 16;
                let scale_base = source * (cols / 16) + group * 2;
                for part in 0..4 {
                    let off = ((row % 8 * 4 + part) * 2 + half) * 4;
                    weights[off..off + 4]
                        .copy_from_slice(&data[base + part * 4..base + part * 4 + 4]);
                }
                for part in 0..2 {
                    local_scales[(row % 8 * 2 + part) * 2 + half] = scales[scale_base + part];
                }
            }
        }
    }
    (packed, packed_scales)
}

pub(super) fn pack(
    parts: &Nvfp4Parts,
    rows: usize,
    cols: usize,
    layout: LinearLayout,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let interleaved = layout == LinearLayout::Nvfp4TileInterleaved;
    let stride = if interleaved { 288 } else { 256 };
    let groups = cols / 32;
    let mut packed = vec![0; rows / 16 * groups * stride];
    let mut scales = (!interleaved).then(|| vec![0; parts.scales.len()]);
    for row_tile in 0..rows / 16 {
        for group in 0..groups {
            let tile = row_tile * groups + group;
            let (weights, embedded) = packed[tile * stride..(tile + 1) * stride].split_at_mut(256);
            let local_scales = match &mut scales {
                Some(values) => &mut values[tile * 32..(tile + 1) * 32],
                None => embedded,
            };
            for row in 0..16 {
                let source = row_tile * 16 + row;
                let half = row / 8;
                let base = source * (cols / 2) + group * 16;
                let scale_base = source * (cols / 16) + group * 2;
                for part in 0..4 {
                    let off = ((row % 8 * 4 + part) * 2 + half) * 4;
                    weights[off..off + 4]
                        .copy_from_slice(&parts.data[base + part * 4..base + part * 4 + 4]);
                }
                for part in 0..2 {
                    local_scales[(row % 8 * 2 + part) * 2 + half] = parts.scales[scale_base + part];
                }
            }
        }
    }
    (packed, scales)
}
