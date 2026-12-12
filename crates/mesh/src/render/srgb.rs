//! The sRGB transfer function both ways, through lookup tables.

use std::sync::LazyLock;

const ENCODE_STEPS: usize = 4096;

static TO_LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|value| {
        let c = value as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
});

static FROM_LINEAR: LazyLock<Vec<u8>> = LazyLock::new(|| {
    (0..=ENCODE_STEPS)
        .map(|step| {
            let c = step as f32 / ENCODE_STEPS as f32;
            let encoded = if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (encoded * 255.0).round() as u8
        })
        .collect()
});

pub(crate) fn to_linear(value: u8) -> f32 {
    TO_LINEAR[value as usize]
}

/// Values outside 0..=1 are clamped.
pub(crate) fn from_linear(linear: f32) -> u8 {
    FROM_LINEAR[(linear.clamp(0.0, 1.0) * ENCODE_STEPS as f32).round() as usize]
}
