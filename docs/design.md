# Design

UI and UX do / don't for Ion-Engine (`ion chat` TUI and `ion ui` GPUI desktop studio).

## Do

- In the `ion chat` TUI, use a dark developer canvas (`#0f1117` background, `#161922` surface, `#262b38` borders) with `#22d3ee` cyan accent, `#22c55e` green ready/ok, `#eab308` yellow warning/busy, `#ef4444` red error, `#f8fafc` primary text, `#94a3b8` secondary text, and `#64748b` muted chrome (`crates/cli/src/tui/ui.rs`).
- In the desktop studio, use the Apollo-Labs dark palette from `crates/ui/src/theme.rs`: `#0F0F0F` page, `#1A1A1A` bars and side columns, `#1F1F1F` cards, `#262626` inputs, `#2E2E2E` hairlines, `#373737` borders, `#FAFAFA` / `#A6A6A6` / `#8F8F8F` text, `#FF1744` brand red, `#14A1FF` blue, and `#22C55E` / `#EAB308` / `#EF4444` status. Views name a theme token, never a hex.
- Give each color one job. Brand red: the single primary action, the focus ring and caret, the scrubber playhead, and a chart's first series. Blue: work in progress and a chart's second series. Green, yellow, red: status only, always as a dot or fill beside a word (`ui::pill`). Selected tabs, chips and rows are neutral and raised.
- Build every screen from the shared pieces in `crates/ui/src/ui/` (buttons, pills, segmented switches, panels, stat tiles, gauges, tables) so the creation views and the Monitor read as one product.
- Lay the studio out as a chat workspace: a 264 px sidebar beside one main area, with no header. The sidebar holds `New chat`, the views (Chat, Image, Video, 3D, then Monitor), the History of generated media, and the hardware block pinned at the bottom.
- Build each creation view as content that scrolls, then notices, then the composer, in one centered column 840 px wide.
- In the Chat view, right align user messages in a bubble at most 80 percent of the column wide, and render replies as plain markdown (`crates/ui/src/markdown/`) over a caption (model, tokens, speed, time) with a Copy button that copies the answer without its reasoning.
- Fold `<think>` reasoning under a `Reasoning` toggle: closed on a finished reply, open while it streams until the answer starts, and open on a reply that ended with no answer.
- Follow the newest text while a reply streams and after a send, unless the reader has scrolled up.
- On the Image, Video and 3D stage, show one output at a time: the live run, or the selected History item with its prompt, facts and actions.
- Show a 3D result as a model the user turns: a drag orbits, the wheel zooms, a double click resets the view, and one switch flips between Material and Clay shading (absent when the model has no textures). Draw it on the CPU, off the UI thread.
- In 3D, attaching views switches the composer to reconstruction. Preserve the text draft and restore it when the last view is removed.
- Keep live telemetry in sight in every view: GPU load, VRAM, temperature and system memory gauges, the GPU name and the server pill sit at the bottom of the sidebar. Put the full picture on the Monitor page: hardware tiles and time-series charts, every model in the catalog, the resident engine's internals, and the server's recent requests from every client.
- Read hardware and model telemetry from `ion serve` (`GET /v1/telemetry`, once a second), so a remote `--url` shows the server's machine. A sensor the server cannot read shows `n/a`; it is never an error.
- Keep the Monitor read-only: it loads or unloads a model only when the user clicks Load or Unload on that model's row.
- Chart on one axis that starts at zero, with at most two series (red, then blue), capacity as a gray reference line, a legend whenever there are two or more marks, a hover readout that lists every series, gaps where samples are missing, and one time range shared by every chart on the page.
- Leave meters neutral until the reading needs attention (memory at 85 percent, critical at 95 percent; GPU at 80 C, critical at 90 C).
- Shorten one-line text that can outgrow its box with `ui::ellipsized`.
- Drive the studio workspace from `ion serve`'s catalog (`GET /v1/models`) and residency status (`GET /v1/status`): opening the Chat, Image, Video or 3D view or picking another model updates UI state immediately without loading or swapping GPU residency until the user clicks Generate/Send (or explicitly clicks Load now or Unload in the model menu). Mark the resident model with a green dot on its view's row and on the model chip; a selected model that is not resident reads `loads on run`.
- Provide native-feeling focusable text inputs (prompt, negative prompt, seed) with visible focus rings, blinking caret, click/drag selection, keyboard navigation (arrows, word jump, Home/End, Ctrl+A/C/X/V, Space, Shift+Enter newline), and Tab cycling; preserve per-mode prompt drafts and settings when switching modes.
- Keep the composer one card: the prompt (2 to 10 lines), attachment chips, and a footer with Attach (when the selected model takes images), the model picker (its menu opens upward), the settings chip and the single Run/Stop button. Secondary knobs (quality presets, resolution presets, steps, CFG, negative prompt, seed, frames, audio, LoRA, faces, texture size, max tokens, temperature) open inside the card from the settings chip, which shows their summary.
- Carry generated outputs directly into the next workflow step with one-click actions (Save, Use as input image for editing or first/last-frame video) without re-picking files from disk.
- Show honest inline progress (current stage, step `i/N`, elapsed time, live VRAM) and preserve prompt and attached inputs on error or cancellation so users can retry immediately.
- Use crisp monospace for numeric telemetry, file paths, and seed values; use clean system sans for prose and prompts.

## Don't

- Add marketing copy, taglines, welcome banners, or subtitles under headings that repeat what controls already show.
- Show empty-state filler prose ("No generations yet. Type a prompt to get started.") when the prompt input and Run button already speak for themselves.
- Render equal-weight toolbars of expert parameters beside the primary prompt input.
- Silently clear the prompt, seed, or attached reference images after a failed or cancelled generation, or wipe drafts when switching between the Chat, Image, Video and 3D views.
- Trigger blocking GPU model unloads or loads merely from opening a view or picking a model before the user runs a generation or sends a message.
- Capture global shortcuts like Space or arrow keys while a text input has focus.
- Use emoji as UI icons or add decorative gradients, glow cards, or distracting entrance animations.
- Hardcode model-specific controls in the client when `/v1/models` and `/v1/status` report capabilities dynamically.
- Color text, section labels, tags or borders with the brand red or a status color, or mark a state with color alone.
- Draw a chart with two y-axes, a third series hue, or a scale that does not start at zero.
- Call GPUI's `.truncate()` on text. It keeps the text's first measurement, so it clips without an ellipsis or collapses the text to a lone ellipsis.
- Clamp a column of wrapped text with `max_w`. GPUI measures the text before the clamp, so the column comes out shorter than its text. Give it a pixel width that can shrink (`centered` in `crates/ui/src/app.rs`).
- Measure hardware inside the desktop app.
