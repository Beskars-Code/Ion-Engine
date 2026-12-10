//! The levels at which a hardware reading needs attention.

use crate::ui::Severity;

const MEMORY_WARNING: f32 = 0.85;
const MEMORY_CRITICAL: f32 = 0.95;
const TEMPERATURE_WARNING_C: f32 = 80.0;
const TEMPERATURE_CRITICAL_C: f32 = 90.0;

/// Grades memory or cache use, given as a fraction of capacity.
pub fn memory(share: f32) -> Severity {
    Severity::of(share, MEMORY_WARNING, MEMORY_CRITICAL)
}

pub fn temperature(celsius: f32) -> Severity {
    Severity::of(celsius, TEMPERATURE_WARNING_C, TEMPERATURE_CRITICAL_C)
}
