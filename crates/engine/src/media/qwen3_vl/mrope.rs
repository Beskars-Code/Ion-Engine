//! Interleaved 3D MRoPE table builder for `Qwen3-VL` text layers and 2D RoPE
//! table builder for the `Qwen3-VL` vision tower.

/// Builds `[seq_len, head_dim/2]` `(cos, sin)` tables for Qwen3-VL text layers
/// using `positions[t] = [pos_t, pos_h, pos_w]` and `mrope_section = [24, 20, 20]`.
pub fn build_mrope_tables(
    positions: &[[i32; 3]],
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
    interleaved: bool,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64))
        .collect();
    let axis_for_dim = build_axis_map(half, mrope_section, interleaved);

    let seq = positions.len();
    let mut cos = vec![0f32; seq * half];
    let mut sin = vec![0f32; seq * half];
    for (t, pos) in positions.iter().enumerate() {
        let row = t * half;
        for d in 0..half {
            let angle = (pos[axis_for_dim[d]] as f64) * inv_freq[d];
            cos[row + d] = angle.cos() as f32;
            sin[row + d] = angle.sin() as f32;
        }
    }
    (cos, sin)
}

fn build_axis_map(half: usize, section: [usize; 3], interleaved: bool) -> Vec<usize> {
    let mut map = vec![0usize; half];
    if !interleaved {
        let mut cursor = 0;
        for (axis, &count) in section.iter().enumerate() {
            for _ in 0..count {
                if cursor < half {
                    map[cursor] = axis;
                    cursor += 1;
                }
            }
        }
        return map;
    }
    // Interleaved layout (`mrope_interleaved: true`): T, H, W, T, H, W, ...
    // until H (axis 1) and W (axis 2) exhaust their counts, remaining dims are T (0).
    let mut h_left = section[1];
    let mut w_left = section[2];
    for (d, slot) in map.iter_mut().enumerate() {
        if d % 3 == 1 && h_left > 0 {
            *slot = 1;
            h_left -= 1;
        } else if d % 3 == 2 && w_left > 0 {
            *slot = 2;
            w_left -= 1;
        } else {
            *slot = 0;
        }
    }
    map
}

/// Builds 3D `(t, h, w)` token positions for a sequence containing text tokens
/// interleaved with `<|image_pad|>` blocks matching `grids` (`(t, merged_h, merged_w)`).
pub fn build_qwen3vl_positions(
    token_ids: &[u32],
    image_token_id: u32,
    grids: &[(usize, usize, usize)],
) -> Vec<[i32; 3]> {
    let mut positions = Vec::with_capacity(token_ids.len());
    let mut idx = 0usize;
    let mut grid_idx = 0usize;
    let mut cur_pos = 0i32;

    while idx < token_ids.len() {
        if token_ids[idx] == image_token_id && grid_idx < grids.len() {
            let (gt, mh, mw) = grids[grid_idx];
            grid_idx += 1;
            for ft in 0..gt {
                for fh in 0..mh {
                    for fw in 0..mw {
                        if idx < token_ids.len() && token_ids[idx] == image_token_id {
                            positions.push([
                                cur_pos + ft as i32,
                                cur_pos + fh as i32,
                                cur_pos + fw as i32,
                            ]);
                            idx += 1;
                        }
                    }
                }
            }
            cur_pos += gt.max(mh).max(mw) as i32;
        } else {
            positions.push([cur_pos, cur_pos, cur_pos]);
            cur_pos += 1;
            idx += 1;
        }
    }
    positions
}

/// Builds 2D rotary `(cos, sin)` tables `[num_patches, head_dim/2]` for the
/// Qwen3-VL ViT encoder (spatial merge order: 2x2 patch blocks grouped contiguously).
pub fn build_vision_2d_rope(
    grid_h: usize,
    grid_w: usize,
    merge: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let axis_dim = half / 2;
    let theta = 10_000.0f64;
    let inv_freq: Vec<f64> = (0..axis_dim)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / half as f64))
        .collect();

    let mh = grid_h / merge;
    let mw = grid_w / merge;
    let num_patches = grid_h * grid_w;
    let mut cos = vec![0f32; num_patches * half];
    let mut sin = vec![0f32; num_patches * half];

    let mut tok = 0usize;
    for bh in 0..mh {
        for bw in 0..mw {
            for sh in 0..merge {
                for sw in 0..merge {
                    let py = (bh * merge + sh) as f64;
                    let px = (bw * merge + sw) as f64;
                    let row = tok * half;
                    for d in 0..axis_dim {
                        let ay = py * inv_freq[d];
                        let ax = px * inv_freq[d];
                        cos[row + d] = ay.cos() as f32;
                        sin[row + d] = ay.sin() as f32;
                        cos[row + axis_dim + d] = ax.cos() as f32;
                        sin[row + axis_dim + d] = ax.sin() as f32;
                    }
                    tok += 1;
                }
            }
        }
    }
    (cos, sin)
}
