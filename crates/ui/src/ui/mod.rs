//! Shared interface pieces. Every screen builds from these so the app reads as one system.

mod button;
mod caret;
mod ellipsis;
mod meter;
mod panel;
mod pill;
mod segmented;
mod stat_tile;
mod table;

pub use button::{ButtonKind, button, inert_button};
pub use caret::{caret, caret_up};
pub use ellipsis::ellipsized;
pub use meter::{Severity, gauge};
pub use panel::{field_label, panel, panel_title, value_text};
pub use pill::{Tone, pill, status_dot};
pub use segmented::{segment, segmented};
pub use stat_tile::{StatTile, stat_tile};
pub use table::{Column, table};
