# Design

UI and UX do / don't for Ion-Engine (`ion chat` TUI and `ion ui` GPUI desktop studio).

## Do

- Use a dark developer canvas (`#0f1117` background, `#161922` surface, `#262b38` borders) with `#22d3ee` cyan accent, `#22c55e` green ready/ok, `#eab308` yellow warning/busy, `#ef4444` red error, `#f8fafc` primary text, `#94a3b8` secondary text, and `#64748b` muted chrome (matching `crates/cli/src/tui/ui.rs`).
- Keep live telemetry (active model, quantization format, GPU name/SM, connection status, VRAM usage, and step/token throughput) always visible in a compact header bar and right-hand sidebar (or top strip when narrow).
- Drive the studio workspace from `ion serve`'s catalog (`GET /v1/models`) and residency status (`GET /v1/status`): switching between Image, Video, and Text modes or selecting another model updates UI state immediately without loading or swapping GPU residency until the user clicks Generate/Send (or explicitly clicks Load/Unload). Show clearly which model is selected vs currently resident in VRAM.
- Provide native-feeling focusable text inputs (prompt, negative prompt, seed) with visible focus rings, blinking caret, click/drag selection, keyboard navigation (arrows, word jump, Home/End, Ctrl+A/C/X/V, Space, Shift+Enter newline), and Tab cycling; preserve per-mode prompt drafts and settings when switching modes.
- Put prompt entry, input image attachment (when supported by the selected model), and the primary Run/Stop button at first glance; keep secondary knobs (quality presets, resolution presets, steps, CFG, negative prompt, seed, frames, audio, LoRA) one level down in a collapsible Advanced drawer.
- Carry generated outputs directly into the next workflow step with one-click actions (Save, Use as input image for editing or first/last-frame video) without re-picking files from disk.
- Show honest inline progress (current stage, step `i/N`, elapsed time, live VRAM) and preserve prompt and attached inputs on error or cancellation so users can retry immediately.
- Use crisp monospace for numeric telemetry, file paths, and seed values; use clean system sans for prose and prompts.

## Don't

- Add marketing copy, taglines, welcome banners, or subtitles under headings that repeat what controls already show.
- Show empty-state filler prose ("No generations yet. Type a prompt to get started.") when the prompt input and Run button already speak for themselves.
- Render equal-weight toolbars of expert parameters beside the primary prompt input.
- Silently clear the prompt, seed, or attached reference images after a failed or cancelled generation, or wipe drafts when switching between Image, Video, and Text modes.
- Trigger blocking GPU model unloads or loads merely from clicking a mode tab or model dropdown item before the user runs a generation or sends a message.
- Capture global shortcuts like Space or arrow keys while a text input has focus.
- Use emoji as UI icons or add decorative gradients, glow cards, or distracting entrance animations.
- Hardcode model-specific controls in the client when `/v1/models` and `/v1/status` report capabilities dynamically.
