//! Vertical scale shared by a chart's plot, gridlines and tick labels.

/// Gridline count above the baseline. Every scale divides evenly by it.
pub const INTERVALS: usize = 4;

const NICE_STEPS: [f32; 5] = [1.0, 1.6, 2.0, 4.0, 8.0];

/// Where a chart's vertical scale ends. Every scale starts at zero.
#[derive(Clone, Copy)]
pub enum Ceiling {
    /// A known bound, such as 100 percent.
    Fixed(f32),
    /// Grows with the data, never below `floor`.
    Auto { floor: f32 },
}

impl Ceiling {
    pub fn resolve(self, data_max: f32) -> f32 {
        match self {
            Self::Fixed(max) => max,
            Self::Auto { floor } => nice_ceiling(data_max.max(floor)),
        }
    }
}

/// Smallest round number at or above `value` whose quarter steps are also round.
fn nice_ceiling(value: f32) -> f32 {
    let magnitude = 10f32.powf(value.max(f32::MIN_POSITIVE).log10().floor());
    NICE_STEPS
        .iter()
        .map(|step| step * magnitude)
        .find(|candidate| *candidate >= value)
        .unwrap_or(10.0 * magnitude)
}

/// Tick label for `value`, with as many decimals as the scale's gridline step needs.
pub fn tick_label(value: f32, ceiling: f32) -> String {
    let step = ceiling / INTERVALS as f32;
    if is_whole(step) {
        return format!("{value:.0}");
    }
    if is_whole(step * 10.0) {
        return format!("{value:.1}");
    }
    format!("{value:.2}")
}

fn is_whole(value: f32) -> bool {
    (value - value.round()).abs() < 1e-3
}

/// How a chart's values read: the unit, and the decimals its measure is worth.
#[derive(Clone, Copy)]
pub struct Unit {
    pub name: &'static str,
    pub decimals: usize,
}

impl Unit {
    pub fn reading(self, value: f32) -> String {
        format!("{value:.*} {}", self.decimals, self.name)
    }
}
