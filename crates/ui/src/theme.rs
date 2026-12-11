use gpui::{Rgba, rgb, rgba};

const TINT_ALPHA: f32 = 0.16;

fn tint(color: Rgba) -> Rgba {
    Rgba {
        a: TINT_ALPHA,
        ..color
    }
}

pub fn canvas() -> Rgba {
    rgb(0x0f0f0f)
}

pub fn chrome() -> Rgba {
    rgb(0x1a1a1a)
}

pub fn surface() -> Rgba {
    rgb(0x1f1f1f)
}

pub fn input_bg() -> Rgba {
    rgb(0x262626)
}

pub fn surface_elevated() -> Rgba {
    rgb(0x2e2e2e)
}

pub fn hairline() -> Rgba {
    rgb(0x2e2e2e)
}

pub fn border() -> Rgba {
    rgb(0x373737)
}

pub fn border_strong() -> Rgba {
    rgb(0x666666)
}

pub fn text_primary() -> Rgba {
    rgb(0xfafafa)
}

pub fn text_secondary() -> Rgba {
    rgb(0xa6a6a6)
}

pub fn text_muted() -> Rgba {
    rgb(0x8f8f8f)
}

pub fn accent() -> Rgba {
    rgb(0xff1744)
}

pub fn accent_text() -> Rgba {
    rgb(0xff4066)
}

pub fn text_selection() -> Rgba {
    rgba(0xff174445)
}

pub fn accent_ink() -> Rgba {
    rgb(0xffffff)
}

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

pub fn err_dim() -> Rgba {
    tint(err())
}

pub fn neutral() -> Rgba {
    rgb(0xcccccc)
}

pub fn track() -> Rgba {
    rgb(0x2e2e2e)
}

pub fn bar_idle() -> Rgba {
    rgb(0x666666)
}

pub fn mono_font() -> &'static str {
    "Consolas"
}
