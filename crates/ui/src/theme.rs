//! Apollo-Labs dark palette (`ApolloLabs/app/globals.css`, `.dark`): the app's only color source.
//!
//! Red is the brand and the primary action. Status colors mean state and nothing else.
//! Text never wears a fill color: `accent_text` and `err_text` are the readable steps.

use gpui::{Rgba, rgb};

const TINT_ALPHA: f32 = 0.16;

fn tint(color: Rgba) -> Rgba {
    Rgba {
        a: TINT_ALPHA,
        ..color
    }
}

/// Page background (`--background`).
pub fn canvas() -> Rgba {
    rgb(0x0f0f0f)
}

/// Header and sidebar chrome (`--sidebar-background`).
pub fn chrome() -> Rgba {
    rgb(0x1a1a1a)
}

/// Cards and panels (`--card`).
pub fn surface() -> Rgba {
    rgb(0x1f1f1f)
}

/// Inputs and wells (`--muted`).
pub fn input_bg() -> Rgba {
    rgb(0x262626)
}

/// Selected rows and hovered controls.
pub fn surface_elevated() -> Rgba {
    rgb(0x2e2e2e)
}

/// Dividers inside a surface (`--sidebar-border`).
pub fn hairline() -> Rgba {
    rgb(0x2e2e2e)
}

/// Control and card outlines (`--border`).
pub fn border() -> Rgba {
    rgb(0x373737)
}

/// Hovered outlines.
pub fn border_strong() -> Rgba {
    rgb(0x666666)
}

pub fn text_primary() -> Rgba {
    rgb(0xfafafa)
}

/// Labels and supporting text (`--muted-foreground`).
pub fn text_secondary() -> Rgba {
    rgb(0xa6a6a6)
}

/// Placeholders and units. Lightest gray that still reads 4.5:1 on a well.
pub fn text_muted() -> Rgba {
    rgb(0x8f8f8f)
}

/// Brand red for fills, marks and focus (`--primary`).
pub fn accent() -> Rgba {
    rgb(0xff1744)
}

/// Brand red that reads as text on dark surfaces (`--accent`).
pub fn accent_text() -> Rgba {
    rgb(0xff4066)
}

/// Text on an accent fill (`--primary-foreground`).
pub fn accent_ink() -> Rgba {
    rgb(0xffffff)
}

/// Blue for activity in progress and the second data series (`--secondary`).
pub fn info() -> Rgba {
    rgb(0x14a1ff)
}

pub fn info_dim() -> Rgba {
    tint(info())
}

pub fn ok() -> Rgba {
    rgb(0x22c55e)
}

pub fn ok_dim() -> Rgba {
    tint(ok())
}

pub fn warn() -> Rgba {
    rgb(0xeab308)
}

pub fn warn_dim() -> Rgba {
    tint(warn())
}

pub fn err() -> Rgba {
    rgb(0xef4444)
}

/// Error red that reads as text on dark surfaces.
pub fn err_text() -> Rgba {
    rgb(0xf87171)
}

pub fn err_dim() -> Rgba {
    tint(err())
}

/// Neutral data ink: reference lines, sparklines and meters in their normal state (`--chart-3`).
pub fn neutral() -> Rgba {
    rgb(0xcccccc)
}

/// Unfilled meter tracks, idle bars and chart gridlines.
pub fn track() -> Rgba {
    rgb(0x2e2e2e)
}

/// Idle waveform bars (`--chart-5`).
pub fn bar_idle() -> Rgba {
    rgb(0x666666)
}

pub fn mono_font() -> &'static str {
    "Consolas"
}
