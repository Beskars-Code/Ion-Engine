//! Visual tokens matching `docs/design.md` and `crates/cli/src/tui/ui.rs`.

use gpui::{Rgba, rgb};

pub fn canvas() -> Rgba {
    rgb(0x0f1117)
}

pub fn surface() -> Rgba {
    rgb(0x161922)
}

pub fn input_bg() -> Rgba {
    rgb(0x1c202c)
}

pub fn surface_elevated() -> Rgba {
    rgb(0x222736)
}

pub fn border() -> Rgba {
    rgb(0x262b38)
}

pub fn border_strong() -> Rgba {
    rgb(0x363e52)
}

pub fn accent() -> Rgba {
    rgb(0x22d3ee)
}

pub fn accent_dim() -> Rgba {
    rgb(0x13343d)
}

pub fn accent_ink() -> Rgba {
    rgb(0x091016)
}

pub fn ok() -> Rgba {
    rgb(0x22c55e)
}

pub fn ok_dim() -> Rgba {
    rgb(0x122d1f)
}

pub fn warn() -> Rgba {
    rgb(0xeab308)
}

pub fn warn_dim() -> Rgba {
    rgb(0x2f2612)
}

pub fn err() -> Rgba {
    rgb(0xef4444)
}

pub fn err_dim() -> Rgba {
    rgb(0x31151a)
}

pub fn bar_idle() -> Rgba {
    rgb(0x334155)
}

pub fn mono_font() -> &'static str {
    "Consolas"
}

pub fn text_primary() -> Rgba {
    rgb(0xf8fafc)
}

pub fn text_secondary() -> Rgba {
    rgb(0x94a3b8)
}

pub fn text_muted() -> Rgba {
    rgb(0x64748b)
}
