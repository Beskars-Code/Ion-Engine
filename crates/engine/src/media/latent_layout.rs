pub(super) fn chw_to_hwc(chw: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; hw * c];
    for ch in 0..c {
        let src_plane = &chw[ch * hw..(ch + 1) * hw];
        for p in 0..hw {
            out[p * c + ch] = src_plane[p];
        }
    }
    out
}

pub(super) fn hwc_to_chw(hwc: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; c * hw];
    for p in 0..hw {
        let src_row = &hwc[p * c..(p + 1) * c];
        for ch in 0..c {
            out[ch * hw + p] = src_row[ch];
        }
    }
    out
}
