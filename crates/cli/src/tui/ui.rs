use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Padding, Paragraph, Wrap};
use unicode_width::UnicodeWidthStr;

use super::app::{ChatApp, TurnRole};
use crate::report::size;

const CANVAS: Color = Color::Rgb(15, 17, 23);
const SURFACE: Color = Color::Rgb(22, 25, 34);
const BORDER: Color = Color::Rgb(38, 43, 56);
const ACCENT: Color = Color::Rgb(34, 211, 238);
const OK: Color = Color::Rgb(34, 197, 94);
const WARN: Color = Color::Rgb(234, 179, 8);
const ERR: Color = Color::Rgb(239, 68, 68);
const MUTED: Color = Color::Rgb(100, 116, 139);
const TEXT: Color = Color::Rgb(248, 250, 252);
const SOFT: Color = Color::Rgb(148, 163, 184);

pub fn render(frame: &mut Frame<'_>, app: &mut ChatApp) {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(CANVAS)), area);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .split(area);

    render_header(frame, outer[0], app);

    if area.width >= 100 {
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(60), Constraint::Length(35)])
            .spacing(1)
            .split(outer[1]);
        render_transcript(frame, body[0], app);
        render_telemetry_sidebar(frame, body[1], app);
    } else if outer[1].height >= 10 {
        let body = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(5), Constraint::Min(3)])
            .spacing(1)
            .split(outer[1]);
        render_telemetry_compact(frame, body[0], app);
        render_transcript(frame, body[1], app);
    } else {
        render_transcript(frame, outer[1], app);
    }

    render_composer(frame, outer[2], app);
    render_footer(frame, outer[3], app);
}

fn render_header(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let s = &app.status;
    let (dot_color, conn_label) = if app.connected {
        (OK, "Connected")
    } else {
        (ERR, "Disconnected")
    };
    let model = if s.model_id.is_empty() {
        "No model loaded"
    } else {
        &s.model_id
    };
    let line = Line::from(vec![
        Span::styled(
            "Ion",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled("?", Style::default().fg(dot_color)),
        Span::styled(format!(" {conn_label}"), Style::default().fg(SOFT)),
        Span::styled(format!("  ?  {model}"), Style::default().fg(TEXT)),
        Span::styled(
            format!("  ?  {}", app.client.base_url()),
            Style::default().fg(SOFT),
        ),
        Span::styled(
            format!("  ?  {} {}", s.device_name, s.device_sm),
            Style::default().fg(SOFT),
        ),
    ]);
    frame.render_widget(Paragraph::new(line).block(panel(SURFACE)), area);
}

fn render_transcript(frame: &mut Frame<'_>, area: Rect, app: &mut ChatApp) {
    let block = panel(CANVAS).title(" Chat ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }

    let width = usize::from(inner.width);
    let prefix_width = usize::from(width >= 3) * 2;
    let mut lines = Vec::new();
    for turn in &app.turns {
        let (prefix, style) = match turn.role {
            TurnRole::User => ("? ", Style::default().fg(TEXT).add_modifier(Modifier::BOLD)),
            TurnRole::Assistant => ("  ", Style::default().fg(TEXT)),
            TurnRole::SystemNote => ("  ", Style::default().fg(SOFT)),
        };
        if turn.role != TurnRole::Assistant && !lines.is_empty() {
            lines.push(Line::default());
        }
        let body = turn.content.trim_end_matches('\n').replace('\t', "    ");
        if !body.is_empty() {
            for (index, text) in textwrap::wrap(&body, width - prefix_width)
                .into_iter()
                .enumerate()
            {
                let marker = match (prefix_width, index) {
                    (0, _) => "",
                    (_, 0) => prefix,
                    _ => "  ",
                };
                lines.push(Line::from(vec![
                    Span::styled(marker, Style::default().fg(ACCENT)),
                    Span::styled(text.into_owned(), style),
                ]));
            }
        }
        if let Some(footer) = &turn.stats_footer {
            let style = Style::default().fg(SOFT);
            for text in textwrap::wrap(footer, width - prefix_width) {
                let indent = if prefix_width == 0 { "" } else { "  " };
                lines.push(Line::from(vec![
                    Span::raw(indent),
                    Span::styled(text, style),
                ]));
            }
        }
    }

    let height = usize::from(inner.height);
    app.max_scroll = lines.len().saturating_sub(height);
    app.scroll_top = app.scroll_top.map(|top| top.min(app.max_scroll));
    let top = app.scroll_top.unwrap_or(app.max_scroll);
    let visible = lines.into_iter().skip(top).take(height).collect::<Vec<_>>();
    frame.render_widget(Paragraph::new(visible), inner);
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
        lines.push(kv_line("Draft", "off".to_owned(), MUTED));
    }

    lines.push(Line::from(""));
    lines.push(section_heading("SESSION"));
    lines.push(kv_line(
        "Params",
        format!("temp {:.2} · max {}", app.temperature, app.max_tokens),
        SOFT,
    ));

    let block = panel(SURFACE).title(" Telemetry ");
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
            Span::styled("TTFT ", Style::default().fg(MUTED)),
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
            Span::styled("KV ", Style::default().fg(MUTED)),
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
            Span::styled("VRAM ", Style::default().fg(MUTED)),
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
    let block = panel(SURFACE).title(" Telemetry ");
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_composer(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let prompt_label = if app.is_loading() {
        " Loading text model "
    } else if app.bench_running {
        " Benchmarking "
    } else if app.streaming {
        " Generating "
    } else {
        " Prompt "
    };
    let border_color = if app.is_busy() { BORDER } else { ACCENT };
    let block = panel(SURFACE)
        .title(prompt_label)
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.is_empty() {
        return;
    }

    let prefix = if inner.width >= 3 { "? " } else { "" };
    let cursor_cols = prefix.width() + app.input[..app.cursor].width();
    let scroll = cursor_cols.saturating_sub(usize::from(inner.width) - 1);
    let line = Line::from(vec![
        Span::styled(prefix, Style::default().fg(ACCENT)),
        Span::styled(&app.input, Style::default().fg(TEXT)),
    ]);
    frame.render_widget(
        Paragraph::new(line).scroll((0, scroll.min(u16::MAX as usize) as u16)),
        inner,
    );
    if !app.is_busy() {
        frame.set_cursor_position((inner.x + (cursor_cols - scroll) as u16, inner.y));
    }
}

fn render_footer(frame: &mut Frame<'_>, area: Rect, app: &ChatApp) {
    let text = if let Some(error) = &app.connection_error {
        error
    } else if app.is_busy() {
        "Esc cancel  ?  PgUp/PgDn scroll  ?  Ctrl+C quit"
    } else {
        "Enter send  ?  PgUp/PgDn scroll  ?  /help"
    };
    frame.render_widget(
        Paragraph::new(Span::styled(text, Style::default().fg(SOFT))),
        area,
    );
}

fn panel(background: Color) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(BORDER))
        .style(Style::default().fg(SOFT).bg(background))
        .padding(Padding::horizontal(1))
}

fn section_heading(title: &str) -> Line<'_> {
    Line::from(Span::styled(
        title.to_owned(),
        Style::default().fg(MUTED).add_modifier(Modifier::BOLD),
    ))
}

fn kv_line(label: &str, value: String, color: Color) -> Line<'_> {
    Line::from(vec![
        Span::styled(format!("{label:<9}"), Style::default().fg(SOFT)),
        Span::styled(value, Style::default().fg(color)),
    ])
}

fn ascii_bar(used: u64, total: u64, width: usize) -> String {
    let filled = ((used as f64 / total.max(1) as f64) * width as f64).round() as usize;
    let filled = filled.min(width);
    format!("[{}{}]", "█".repeat(filled), "░".repeat(width - filled))
}
