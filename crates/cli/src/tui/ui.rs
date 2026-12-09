//! Ratatui renderer for `ion chat` (Claude Code / Codex aesthetic, telemetry always visible).

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Paragraph, Wrap};

use super::app::{ChatApp, TurnRole};
use crate::report::size;

const ACCENT: Color = Color::Cyan;
const OK: Color = Color::Green;
const WARN: Color = Color::Yellow;
const ERR: Color = Color::Red;
const MUTED: Color = Color::DarkGray;
const TEXT: Color = Color::White;
const SOFT: Color = Color::Gray;

pub fn render(frame: &mut Frame<'_>, app: &ChatApp) {
    let area = frame.area();
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(8),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .split(area);

    render_header(frame, outer[0], app);

    // Telemetry panel is ALWAYS visible by default:
    // wide terminals (>= 100 cols) get a dedicated right panel; narrow ones get a docked top strip.
    if area.width >= 100 {
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(60), Constraint::Length(34)])
            .split(outer[1]);
        render_transcript(frame, body[0], app);
        render_telemetry_sidebar(frame, body[1], app);
    } else {
        let body = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(6), Constraint::Min(6)])
            .split(outer[1]);
        render_telemetry_compact(frame, body[0], app);
        render_transcript(frame, body[1], app);
    }

    render_composer(frame, outer[2], app);
    render_footer(frame, outer[3], app);
}

fn render_header(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let s = &app.status;
    let (dot, dot_color, conn_label) = if app.connected {
        ("●", OK, "connected")
    } else {
        ("●", ERR, "disconnected")
    };
    let state_span = if app.bench_running {
        Span::styled(
            "  BENCH",
            Style::default().fg(WARN).add_modifier(Modifier::BOLD),
        )
    } else if app.streaming {
        Span::styled(
            "  STREAM",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        )
    } else {
        Span::raw("")
    };

    let line = Line::from(vec![
        Span::styled(
            " ION ",
            Style::default()
                .fg(Color::Black)
                .bg(ACCENT)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            &s.model_id,
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!(" ({})", s.weight_format), Style::default().fg(SOFT)),
        Span::styled("  │  ", Style::default().fg(MUTED)),
        Span::styled(
            format!("{} {}", s.device_name, s.device_sm),
            Style::default().fg(SOFT),
        ),
        Span::styled("  │  ", Style::default().fg(MUTED)),
        Span::styled(dot, Style::default().fg(dot_color)),
        Span::styled(
            format!(" {conn_label} {}", app.client.base_url()),
            Style::default().fg(SOFT),
        ),
        state_span,
    ]);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MUTED));
    frame.render_widget(Paragraph::new(line).block(block), area);
}

fn render_transcript(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let mut lines: Vec<Line<'_>> = Vec::new();
    if app.turns.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled(
                "  ❯ ",
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "Type a message, or run /bench for automated latency & cache telemetry.",
                Style::default().fg(SOFT),
            ),
        ]));
    }

    for (idx, turn) in app.turns.iter().enumerate() {
        let is_active_stream =
            app.streaming && idx + 1 == app.turns.len() && turn.role == TurnRole::Assistant;
        match turn.role {
            TurnRole::User => {
                if !lines.is_empty() {
                    lines.push(Line::from(""));
                }
                for (li, text_line) in turn.content.lines().enumerate() {
                    let prefix = if li == 0 { "❯ " } else { "  " };
                    lines.push(Line::from(vec![
                        Span::styled(
                            prefix,
                            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            text_line.to_owned(),
                            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
                        ),
                    ]));
                }
            }
            TurnRole::Assistant => {
                let body = if is_active_stream {
                    format!("{}▍", turn.content)
                } else {
                    turn.content.clone()
                };
                for text_line in body.lines() {
                    lines.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(text_line.to_owned(), Style::default().fg(SOFT)),
                    ]));
                }
                if body.is_empty() && is_active_stream {
                    lines.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled("▍", Style::default().fg(ACCENT)),
                    ]));
                }
                if let Some(footer) = &turn.stats_footer {
                    lines.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(footer.clone(), Style::default().fg(MUTED)),
                    ]));
                }
            }
            TurnRole::SystemNote => {
                if !lines.is_empty() {
                    lines.push(Line::from(""));
                }
                for text_line in turn.content.lines() {
                    lines.push(Line::from(vec![
                        Span::styled("  ", Style::default().fg(MUTED)),
                        Span::styled(text_line.to_owned(), Style::default().fg(WARN)),
                    ]));
                }
            }
        }
    }

    let inner_width = area.width.saturating_sub(2).max(1) as usize;
    let inner_height = area.height.saturating_sub(2) as usize;
    let total_wrapped: usize = lines
        .iter()
        .map(|l| l.width().div_ceil(inner_width).max(1))
        .sum();
    let max_scroll = total_wrapped.saturating_sub(inner_height);
    let scroll = max_scroll.saturating_sub(app.scroll_from_bottom as usize);

    let block = Block::default()
        .title(Span::styled(" Chat ", Style::default().fg(SOFT)))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MUTED));

    let para = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((scroll.min(u16::MAX as usize) as u16, 0));
    frame.render_widget(para, area);
}

fn render_telemetry_sidebar(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let s = &app.status;
    let kv_used = s.total_kv_blocks.saturating_sub(s.free_kv_blocks);
    let kv_bar = ascii_bar(kv_used, s.total_kv_blocks.max(1), 14);
    let ttft_ms = app.live_ttft_ms();
    let decode_tps = app.live_decode_tok_s();

    let mut lines = vec![
        section_heading("THROUGHPUT"),
        kv_line("TTFT", format!("{ttft_ms:>7.1} ms"), ACCENT),
        kv_line("Decode", format!("{decode_tps:>7.1} tok/s"), OK),
        kv_line(
            "Batch",
            format!("{}/{} active", s.active_batch_size, s.max_batch),
            TEXT,
        ),
        kv_line(
            "Tokens",
            format!(
                "{} in / {} out",
                s.prompt_tokens_total, s.generated_tokens_total
            ),
            SOFT,
        ),
        Line::from(""),
        section_heading("HYBRID CACHE"),
        kv_line(
            "KV Pages",
            format!("{kv_used}/{}", s.total_kv_blocks),
            ACCENT,
        ),
        Line::from(vec![
            Span::raw("  "),
            Span::styled(kv_bar, Style::default().fg(ACCENT)),
        ]),
        kv_line(
            "Prefix",
            format!(
                "{} hit · {} saved",
                s.prefix_cache_hits_total, s.prefix_cache_tokens_saved_total
            ),
            if s.prefix_cache_hits_total > 0 {
                OK
            } else {
                SOFT
            },
        ),
        Line::from(""),
        section_heading("MEMORY & MOE"),
        kv_line("VRAM", size(s.vram_used_bytes), TEXT),
        kv_line("Host Pin", size(s.host_pinned_bytes), SOFT),
        kv_line(
            "Experts",
            format!("{}/{} resident", s.resident_experts, s.total_experts),
            if s.resident_experts < s.total_experts {
                WARN
            } else {
                OK
            },
        ),
    ];

    let exp_total = s.expert_hits + s.expert_misses;
    if exp_total > 0 {
        let hit_pct = s.expert_hits as f64 / exp_total as f64 * 100.0;
        lines.push(kv_line("Exp Hit", format!("{hit_pct:.1}%"), OK));
        lines.push(kv_line(
            "PCIe",
            format!(
                "{} · {}p/{}zc",
                size(s.expert_pcie_bytes),
                s.expert_promotions,
                s.expert_zero_copy_fallbacks
            ),
            WARN,
        ));
    }

    lines.push(Line::from(""));
    lines.push(section_heading("SPECULATIVE"));
    if s.speculation_depth > 0 {
        let acc_step = if s.spec_steps > 0 {
            s.spec_accepted_tokens as f64 / s.spec_steps as f64
        } else {
            0.0
        };
        let tok_step = if s.spec_steps > 0 {
            s.spec_emitted_tokens as f64 / s.spec_steps as f64
        } else {
            0.0
        };
        lines.push(kv_line(
            if s.dflash_planned_device_bytes > 0 {
                "DFlash2"
            } else {
                "Draft"
            },
            format!("depth {} · {:.2} t/step", s.speculation_depth, tok_step),
            OK,
        ));
        lines.push(kv_line("Accept", format!("{acc_step:.2}/step"), ACCENT));
    } else {
        lines.push(kv_line("Draft", "off (standard)".to_owned(), MUTED));
    }

    lines.push(Line::from(""));
    lines.push(section_heading("SESSION"));
    lines.push(kv_line(
        "Params",
        format!("temp {:.2} · max {}", app.temperature, app.max_tokens),
        SOFT,
    ));

    if let Some(err) = &app.last_error {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!("! {err}"),
            Style::default().fg(ERR),
        )));
    }

    let block = Block::default()
        .title(Span::styled(
            " Telemetry ",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MUTED));
    frame.render_widget(
        Paragraph::new(lines).block(block).wrap(Wrap { trim: true }),
        area,
    );
}

fn render_telemetry_compact(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let s = &app.status;
    let kv_used = s.total_kv_blocks.saturating_sub(s.free_kv_blocks);
    let lines = vec![
        Line::from(vec![
            Span::styled(" TTFT ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{:.1} ms", app.live_ttft_ms()),
                Style::default().fg(ACCENT),
            ),
            Span::styled("  │  Decode ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{:.1} tok/s", app.live_decode_tok_s()),
                Style::default().fg(OK),
            ),
            Span::styled("  │  Batch ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{}/{}", s.active_batch_size, s.max_batch),
                Style::default().fg(TEXT),
            ),
        ]),
        Line::from(vec![
            Span::styled(" KV ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{kv_used}/{} pages", s.total_kv_blocks),
                Style::default().fg(ACCENT),
            ),
            Span::styled("  │  Prefix ", Style::default().fg(MUTED)),
            Span::styled(
                format!(
                    "{} hit ({} saved)",
                    s.prefix_cache_hits_total, s.prefix_cache_tokens_saved_total
                ),
                Style::default().fg(OK),
            ),
        ]),
        Line::from(vec![
            Span::styled(" VRAM ", Style::default().fg(MUTED)),
            Span::styled(size(s.vram_used_bytes), Style::default().fg(TEXT)),
            Span::styled("  │  Host ", Style::default().fg(MUTED)),
            Span::styled(size(s.host_pinned_bytes), Style::default().fg(SOFT)),
            Span::styled("  │  Experts ", Style::default().fg(MUTED)),
            Span::styled(
                format!("{}/{}", s.resident_experts, s.total_experts),
                Style::default().fg(WARN),
            ),
        ]),
    ];
    let block = Block::default()
        .title(Span::styled(
            " Telemetry ",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MUTED));
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_composer(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let border_color = if app.is_busy() { WARN } else { ACCENT };
    let prompt_label = if app.bench_running {
        " Benchmarking... (Esc cancel) "
    } else if app.streaming {
        " Generating... (Esc cancel) "
    } else {
        " Prompt "
    };
    let line = Line::from(vec![
        Span::styled(
            "❯ ",
            Style::default()
                .fg(border_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(&app.input, Style::default().fg(TEXT)),
    ]);
    let block = Block::default()
        .title(Span::styled(
            prompt_label,
            Style::default().fg(border_color),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(border_color));
    frame.render_widget(Paragraph::new(line).block(block), area);

    if !app.is_busy() {
        let prefix_cols = 2u16;
        let cursor_cols = app.input[..app.cursor].chars().count() as u16;
        let x = area
            .x
            .saturating_add(1 + prefix_cols + cursor_cols)
            .min(area.x + area.width.saturating_sub(2));
        let y = area.y + 1;
        frame.set_cursor_position((x, y));
    }
}

fn render_footer(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let text = if app.is_busy() {
        " Esc cancel  ·  PgUp/PgDn scroll  ·  Ctrl+C quit"
    } else {
        " Enter send  ·  /bench  ·  /reset  ·  /system  ·  /temp  ·  PgUp/PgDn scroll  ·  Ctrl+C quit"
    };
    frame.render_widget(
        Paragraph::new(Span::styled(text, Style::default().fg(MUTED))),
        area,
    );
}

fn section_heading(title: &str) -> Line<'_> {
    Line::from(Span::styled(
        format!(" {title}"),
        Style::default().fg(MUTED).add_modifier(Modifier::BOLD),
    ))
}

fn kv_line(label: &str, value: String, color: Color) -> Line<'_> {
    Line::from(vec![
        Span::styled(format!(" {:<9}", label), Style::default().fg(SOFT)),
        Span::styled(value, Style::default().fg(color)),
    ])
}

fn ascii_bar(used: u64, total: u64, width: usize) -> String {
    let filled = ((used as f64 / total.max(1) as f64) * width as f64).round() as usize;
    let filled = filled.min(width);
    format!("[{}{}]", "█".repeat(filled), "░".repeat(width - filled))
}
