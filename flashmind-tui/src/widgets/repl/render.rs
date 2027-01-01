//! Drawing the transcript, input area, activity line and footer.

use std::io;

use crate::transcript::{layout_line, text_width};
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Padding, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState, Wrap,
};
use unicode_width::UnicodeWidthStr;

use super::Repl;
use super::transcript_view::{
    PromptJump, TextPoint, find_transcript_match, prompt_lines, transcript_match_position,
};
use crate::event_render::{REPLY_INDENT, format_secs, reply_lines, truncate_display};
use crate::styles;

const MAX_TOOL_PADDING: usize = 5;
/// Rows of text the input shows before it scrolls.
const MAX_INPUT_ROWS: u16 = 10;

impl<'a> Repl<'a> {
    fn input_title_spans(&mut self) -> Vec<Span<'static>> {
        if let Some(query) = &self.transcript_search {
            return vec![Span::styled(
                format!(" Find: {query} | Esc: close "),
                styles::S_ACCENT,
            )];
        }
        if let Some((query, _)) = &self.reverse_search {
            return vec![
                Span::styled(" reverse-i-search: ", styles::S_DIM),
                Span::styled(format!("{query} "), styles::S_USER),
            ];
        }
        let mut spans = Vec::new();
        if let Some(title) = &self.conversation_title {
            spans.push(Span::styled(
                format!(" Esc: back | {title} "),
                styles::S_AGENT,
            ));
        }
        if self.shell_mode {
            spans.push(Span::styled(" shell mode, esc to exit ", styles::S_SHELL));
        }
        if !self.pasted_images.is_empty() {
            let attached: Vec<usize> = self
                .textarea
                .atomic_tokens()
                .iter()
                .filter(|t| self.pasted_images.contains_key(&t.id))
                .map(|t| t.id)
                .collect();
            if !attached.is_empty() {
                let label = attached
                    .iter()
                    .map(|i| format!("#{i}"))
                    .collect::<Vec<_>>()
                    .join(",");
                spans.push(Span::styled(
                    format!("[{label}] "),
                    ratatui::style::Style::default().fg(ratatui::style::Color::Magenta),
                ));
            }
        }
        if let Some((toast, _)) = &self.toast {
            spans.push(Span::styled(
                format!("{toast} "),
                ratatui::style::Style::default().fg(ratatui::style::Color::Green),
            ));
        }

        spans
    }

    fn input_block(&mut self) -> Block<'static> {
        let title = Line::from(self.input_title_spans());
        let block = Block::default()
            .borders(Borders::TOP | Borders::BOTTOM)
            .border_style(if self.transcript_search.is_some() {
                styles::S_ACCENT
            } else if self.shell_mode {
                styles::S_SHELL
            } else {
                styles::S_DIMMER
            })
            .title(title)
            .padding(self.input_padding());
        match self.activity_line() {
            Some(activity) => block.title_bottom(activity),
            None => block,
        }
    }

    /// Room for the prompt glyph on the left of the input text.
    fn input_padding(&self) -> Padding {
        Padding::new(self.config.prompt.width() as u16 + 1, 1, 0, 0)
    }

    /// Activity on the input border while a turn runs.
    fn activity_line(&self) -> Option<Line<'static>> {
        let label = self.activity.as_deref()?;
        let label = if label.is_empty() { "Working" } else { label };
        let mut spans = vec![
            Span::styled(format!(" {} ", self.spinner.current()), styles::S_AGENT),
            Span::styled(format!("{label}\u{2026}"), styles::S_ACCENT),
        ];
        if self.foreground_command.is_some() {
            spans.push(Span::styled(" | Ctrl+B: background", styles::S_DIM));
        }
        let mut details: Vec<String> = self
            .renderer
            .turn_elapsed()
            .map(|elapsed| format_secs(elapsed.as_secs()))
            .into_iter()
            .collect();
        details.extend(self.renderer.turn_usage_parts());
        if !details.is_empty() {
            spans.push(Span::styled(
                format!(" ({})", details.join(" \u{b7} ")),
                styles::S_DIM,
            ));
        }
        spans.push(Span::raw(" "));
        Some(Line::from(spans))
    }

    /// Columns reserved for the pet beside the textarea (0 when hidden).
    /// Narrow terminals, such as a phone, hide the pet to keep room for text.
    fn pet_cols(&self, width: u16) -> u16 {
        if self.pet.is_some() && width >= MIN_PET_WIDTH {
            14
        } else {
            0
        }
    }

    fn input_height(&self, width: u16) -> u16 {
        // The textarea shares the terminal width with an optional pet column.
        // Compute the inner width the way `draw_input` does so wrapping agrees
        // with what is actually rendered (mismatch undercounts wrapped rows
        // when a pet is enabled, clipping the bottom of the input).
        let pet_cols = self.pet_cols(width);
        let pet_enabled = pet_cols > 0;
        let ta_width = width.saturating_sub(pet_cols).max(1);
        let padding = self.input_padding();
        let inner_w = ta_width.saturating_sub(padding.left + padding.right).max(1);
        // +2 for the rules above and below
        let content = self.textarea.visual_line_count(inner_w) as u16 + 2;
        // The pet companion is 3 rows tall; when enabled, reserve at least
        // 3 rows + the rules so it isn't clipped vertically.
        let min = if pet_enabled { 5 } else { 3 };
        content.clamp(min, MAX_INPUT_ROWS + 2)
    }

    pub(super) fn echo_input(&mut self, text: &str) -> io::Result<()> {
        self.tui.end_tool_batch()?;
        let actions = self.renderer.finish_reply();
        self.apply_actions(&actions)?;
        let lines = match text.strip_prefix('!') {
            Some(command) => {
                user_message_lines(command, &shell_prompt(&self.config.prompt), styles::S_SHELL)
            }
            None => user_message_lines(text, "", styles::S_ACCENT),
        };
        self.commit_lines(&lines)
    }

    fn dynamic_lines(&self, width: u16) -> Vec<Line<'static>> {
        let mut lines = self.live_output.clone();
        let reasoning = self.renderer.pending_reasoning();
        if !reasoning.trim().is_empty() {
            let expanded = self.renderer.expand_reasoning();
            let (marker, action) = if expanded {
                ("v", "collapse")
            } else {
                (">", "expand")
            };
            lines.push(Line::from(Span::styled(
                format!("{marker} thinking (live, ctrl+t to {action})"),
                styles::S_DIM,
            )));
            if expanded {
                #[cfg(feature = "markdown")]
                let preview = crate::markdown_render::render_preview_to_lines(reasoning, width);
                #[cfg(not(feature = "markdown"))]
                let preview: Vec<_> = reasoning
                    .lines()
                    .map(|line| Line::from(line.to_owned()))
                    .collect();
                lines.extend(
                    preview
                        .iter()
                        .flat_map(|line| layout_line(line, width))
                        .map(|mut line| {
                            for span in &mut line.spans {
                                span.style = span.style.patch(styles::S_DIM);
                            }
                            line
                        }),
                );
            }
        }

        let partial = self.renderer.pending_text();
        if !partial.is_empty() {
            let inner = text_width(width).saturating_sub(REPLY_INDENT as u16).max(1);
            #[cfg(feature = "markdown")]
            let preview = crate::markdown_render::render_preview_to_lines(partial, inner);
            #[cfg(not(feature = "markdown"))]
            let preview: Vec<Line<'static>> = {
                let _ = inner;
                partial
                    .lines()
                    .map(|line| Line::from(line.to_owned()))
                    .collect()
            };
            lines.extend(reply_lines(preview, self.renderer.reply_open()));
        }
        let subagents = self
            .subagent_source
            .as_ref()
            .map(|source| source.list())
            .unwrap_or_default();
        lines.extend(self.subagent_progress.lines_with_info(width, &subagents));
        lines
    }

    fn queued_line(&self, width: usize) -> Option<Line<'static>> {
        let (text, _) = self.pending_inputs.back()?;
        let label = match self.pending_inputs.len() {
            1 => "Queued  ".to_owned(),
            n => format!("Queued ({n})  "),
        };
        let hint = if self.textarea.is_empty() && !self.shell_mode && width >= label.width() + 18 {
            "  Up: edit"
        } else {
            ""
        };
        let room = width.saturating_sub(label.width() + hint.width());
        let preview = truncate_display(
            text.lines()
                .find(|line| !line.trim().is_empty())
                .unwrap_or(""),
            room,
        );
        Some(Line::from(vec![
            Span::styled(label, styles::S_HINT),
            Span::styled(preview, styles::S_DIM),
            Span::styled(hint, styles::S_HINT),
        ]))
    }

    pub(super) fn live_reasoning_row(&self) -> Option<usize> {
        (!self.renderer.pending_reasoning().trim().is_empty()).then(|| {
            self.transcript_layout.rows()
                + self
                    .live_output
                    .iter()
                    .map(|line| layout_line(line, self.transcript_area.width.max(1)).len())
                    .sum::<usize>()
        })
    }

    /// Draw the transcript and input with the current application state.
    pub fn draw_input(&mut self) -> io::Result<()> {
        self.collect_history(false)?;
        self.trim_transcript()?;
        self.request_near_gap();
        self.start_wanted_page();
        self.draw_once()?;
        // A search or a jump that found nothing above asks for more; the page
        // is drawn when it arrives.
        self.start_wanted_page();

        Ok(())
    }

    fn draw_once(&mut self) -> io::Result<()> {
        if self.search_pending
            && let Some(query) = self.transcript_search.as_deref()
            && self.tui.reveal_tool_matches(query)?
        {
            self.transcript_layout.invalidate();
            self.search_match = None;
            self.selection = None;
        }
        if self.subagent_view.is_some() {
            return self.draw_subagent_view();
        }
        let tui = self.tui.clone();
        tui.draw_with_links(|frame, history| {
            self.render_input_frame(frame, history);
            self.screen_links.clone()
        })
    }

    pub(super) fn render_input_frame(&mut self, frame: &mut Frame<'_>, history: &[Line<'static>]) {
        self.screen_links.clear();
        let mut area = chat_area(frame.area());
        if area.is_empty() {
            return;
        }
        if area.height >= 8 && (self.session_heading.is_some() || self.status.is_some()) {
            let location = self
                .status
                .as_ref()
                .map(|status| {
                    [status.display_directory(), status.git_branch.clone()]
                        .into_iter()
                        .flatten()
                        .collect::<Vec<_>>()
                        .join("  ")
                })
                .unwrap_or_default();
            let heading = self.session_heading.as_deref().unwrap_or("");
            let width = usize::from(area.width);
            let location_width = if heading.is_empty() { width } else { width / 2 };
            let location = truncate_display(&location, location_width);
            let heading = truncate_display(heading, width.saturating_sub(location.width() + 2));
            let gap = width.saturating_sub(heading.width() + location.width());
            frame.render_widget(
                Line::from(vec![
                    Span::styled(heading, styles::S_AGENT),
                    Span::raw(" ".repeat(gap)),
                    Span::styled(location, styles::S_DIM),
                ]),
                Rect::new(area.x, area.y, area.width, 1),
            );
            area.y += 1;
            area.height -= 1;
        }
        self.transcript_area = Rect::default();
        self.renderer
            .set_width(area.width.saturating_sub(1) as usize);
        self.textarea
            .set_placeholder_text(if self.cancel_token.is_some() && !self.shell_mode {
                "Add a follow-up..."
            } else {
                &self.config.placeholder
            });
        let pet_cols = self.pet_cols(area.width);
        let block = self.input_block();
        self.textarea.set_block(block);
        let dropdown_lines = if self.show_shortcuts {
            shortcut_lines(area)
        } else {
            self.dropdown
                .as_ref()
                .map(|dropdown| {
                    dropdown
                        .lines_for_height(area.width, (area.height.saturating_sub(3) / 2) as usize)
                })
                .unwrap_or_default()
        };
        let dropdown_height = dropdown_lines.len() as u16;
        let input_height = self
            .input_height(area.width)
            .min(area.height.saturating_sub(dropdown_height))
            .max(1);
        let queue = (area.height > input_height + dropdown_height + 2)
            .then(|| self.queued_line(area.width.into()))
            .flatten();
        let queue_height = u16::from(queue.is_some());
        let extra_height = area
            .height
            .saturating_sub(input_height + dropdown_height + queue_height + 1);
        if extra_height > 0 {
            let body = Rect::new(area.x, area.y, area.width.saturating_sub(1), extra_height);
            let width = body.width.max(1);
            let anchor = (!self.transcript_scroll.following
                && self.transcript_layout.width() != width)
                .then(|| self.transcript_layout.window(self.transcript_scroll.top, 1));
            let reflowed = anchor.is_some();
            if self.transcript_layout.width() != width {
                self.tool_rows = self.tool_rows.map(|_| 0);
            }
            self.transcript_layout.measure(history, width);
            let mut dynamic = self.dynamic_lines(width);
            let mut dynamic_rows = if dynamic.is_empty() {
                0
            } else {
                Paragraph::new(
                    dynamic
                        .iter()
                        .flat_map(|line| layout_line(line, width))
                        .collect::<Vec<_>>(),
                )
                .wrap(Wrap { trim: false })
                .line_count(width)
            };
            if let Some(previous_rows) = self.tool_rows.as_mut() {
                let rows = self.transcript_layout.rows() + dynamic_rows;
                let height = usize::from(body.height);
                // Keep short tool previews steady without scrolling past the visible output.
                let limit = if rows > height {
                    MAX_TOOL_PADDING.min(height / 2)
                } else {
                    0
                };
                let padding = previous_rows.saturating_sub(rows).min(limit);
                *previous_rows = rows + padding;
                dynamic.extend(std::iter::repeat_n(Line::default(), padding));
                dynamic_rows += padding;
            }
            self.transcript_scroll
                .update(self.transcript_layout.rows() + dynamic_rows, body.height);
            if let Some(anchor) = anchor
                && anchor.entries.start < history.len()
            {
                self.transcript_scroll.jump_to(
                    self.transcript_layout.entry_row(anchor.entries.start)
                        + anchor.row_offset as usize,
                );
            }
            if let Some(top) = self.pending_scroll_top.take() {
                self.transcript_scroll.jump_to(top);
            }
            if self.search_pending {
                self.search_pending = false;
                if let Some(query) = self
                    .transcript_search
                    .as_deref()
                    .filter(|query| !query.is_empty())
                {
                    if let Some(index) = find_transcript_match(
                        history,
                        query,
                        self.search_match,
                        self.search_backwards,
                    ) {
                        self.search_match = Some(index);
                        self.search_position =
                            Some(transcript_match_position(history, query, index));
                        self.transcript_scroll
                            .jump_to(self.transcript_layout.entry_row(index));
                    } else if self.search_backwards && self.can_load_older() {
                        // Look further back before giving up.
                        self.search_pending = true;
                        self.older_wanted = true;
                    } else {
                        self.search_position = None;
                        self.show_toast("No matches");
                    }
                }
            }
            if let Some(jump) = self.pending_prompt_jump.take() {
                let top = self.transcript_scroll.top;
                let mut rows =
                    prompt_lines(history).map(|index| self.transcript_layout.entry_row(index));
                let target = match jump {
                    PromptJump::Previous => rows.filter(|&row| row < top).last(),
                    PromptJump::Next => rows.find(|&row| row > top),
                };
                match target {
                    Some(row) if row < self.transcript_scroll.max => {
                        self.transcript_scroll.jump_to(row)
                    }
                    Some(_) => self.transcript_scroll.latest(),
                    None if jump == PromptJump::Next => self.transcript_scroll.latest(),
                    None if self.can_load_older() => {
                        self.pending_prompt_jump = Some(PromptJump::Previous);
                        self.older_wanted = true;
                    }
                    None => {}
                }
            }
            if reflowed {
                // Rows reflow at a new width, so the selected text moved.
                self.selection = None;
                self.copy_pending = false;
            }
            let highlight = self
                .search_match
                .filter(|_| self.transcript_search.is_some());
            let top = self.transcript_scroll.top;
            let paragraph = self.transcript_paragraph(history, &dynamic, top, body, highlight);
            frame.render_widget(paragraph, body);
            self.transcript_area = body;
            if let Some(selection) = &self.selection {
                for y in body.y..body.bottom() {
                    let row = top + (y - body.y) as usize;
                    for x in body.x..body.right() {
                        if selection.contains(TextPoint { row, column: x }) {
                            frame.buffer_mut()[(x, y)].set_style(styles::S_SELECTION);
                        }
                    }
                }
            }
            if std::mem::take(&mut self.copy_pending) {
                self.copy_selected_text(history, &dynamic, body);
            }
            if self.transcript_scroll.following {
                self.history_len_when_scrolled = None;
            }
            self.latest_button = if self.transcript_scroll.top < self.transcript_scroll.max {
                let since = *self.history_len_when_scrolled.get_or_insert(history.len());
                let new_lines = history.len().saturating_sub(since);
                render_latest_button(frame.buffer_mut(), body, new_lines)
            } else {
                None
            };
            if let Some(button) = self.latest_button {
                self.screen_links
                    .retain(|position, _| !button.contains(*position));
            }
            // Ratatui adds the viewport length to the number of scroll positions.
            let mut scrollbar = ScrollbarState::new(self.transcript_scroll.max + 1)
                .position(self.transcript_scroll.top)
                .viewport_content_length(body.height as usize);
            if self.transcript_scroll.max > 0 {
                frame.render_stateful_widget(
                    Scrollbar::new(ScrollbarOrientation::VerticalRight)
                        .begin_symbol(None)
                        .end_symbol(None),
                    Rect::new(area.x, area.y, area.width, extra_height),
                    &mut scrollbar,
                );
            }
        }
        if let Some(line) = queue {
            frame.render_widget(
                line,
                Rect::new(area.x, area.y + extra_height, area.width, 1),
            );
        }
        let input_area = Rect::new(
            area.x,
            area.y + extra_height + queue_height,
            area.width.saturating_sub(pet_cols),
            input_height,
        );
        let padding = self.input_padding();
        self.textarea.ensure_cursor_visible(
            input_area
                .width
                .saturating_sub(padding.left + padding.right)
                .max(1),
            input_area.height.saturating_sub(2).max(1),
        );
        frame.render_widget(&self.textarea, input_area);
        if input_area.height > 2 && input_area.width > padding.left {
            let prompt = if self.shell_mode {
                Span::styled(shell_prompt(&self.config.prompt), styles::S_SHELL)
            } else {
                Span::styled(self.config.prompt.clone(), styles::S_ACCENT)
            };
            frame.render_widget(
                prompt,
                Rect::new(input_area.x, input_area.y + 1, padding.left, 1),
            );
        }
        if let Some(pet) = &self.pet
            && pet_cols > 0
        {
            let pet_area = Rect::new(input_area.right(), input_area.y, pet_cols, input_height);
            pet.render(frame.buffer_mut(), pet_area);
        }
        if dropdown_height > 0 {
            frame.render_widget(
                Paragraph::new(dropdown_lines),
                Rect::new(area.x, input_area.bottom(), area.width, dropdown_height),
            );
        }
        if area.height > 2 {
            let ctrl = |code| KeyEvent::new(code, KeyModifiers::CONTROL);
            let (parts, separator) = if let Some(query) = &self.transcript_search {
                let position = self
                    .search_position
                    .filter(|_| self.search_match.is_some())
                    .map(|position| format!(" ({} of {})", position.current, position.total))
                    .unwrap_or_default();
                (
                    vec![
                        HintPart::text(format!("Find: {query}{position}")),
                        HintPart::key("Enter: next", KeyEvent::from(KeyCode::Enter)),
                        HintPart::key(
                            "Shift+Enter: previous",
                            KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT),
                        ),
                        HintPart::key("Esc: close", KeyEvent::from(KeyCode::Esc)),
                    ],
                    " | ",
                )
            } else if self.transcript_scroll.following {
                let label = if self.show_shortcuts {
                    "F1 Close"
                } else {
                    "F1 Help"
                };
                (
                    vec![HintPart::key(label, KeyEvent::from(KeyCode::F(1)))],
                    "",
                )
            } else {
                (
                    vec![HintPart::key("Ctrl+End: follow latest", ctrl(KeyCode::End))],
                    "",
                )
            };
            let hint = parts
                .iter()
                .map(|part| part.label.as_str())
                .collect::<Vec<_>>()
                .join(separator);
            let width = area.width as usize;
            let mode = self.mode().to_string();
            let mut footer = if self.transcript_search.is_some() {
                Vec::new()
            } else {
                vec![Span::styled(
                    truncate_display(&mode, width),
                    styles::S_ACCENT,
                )]
            };
            let mode_width = Line::from(footer.clone()).width();
            if self.transcript_search.is_none() {
                footer.extend(
                    self.status
                        .as_ref()
                        .map(|status| {
                            status.to_spans(
                                width.saturating_sub(mode_width + hint.width() + 2),
                                self.show_shortcuts,
                            )
                        })
                        .unwrap_or_default(),
                );
            }
            let used = Line::from(footer.clone()).width();
            let row = area.bottom() - 1;
            self.footer_buttons.clear();
            if self.transcript_search.is_none() {
                self.footer_buttons.push(FooterButton {
                    area: Rect::new(area.x, row, mode.width().min(width) as u16, 1),
                    key: KeyEvent::from(KeyCode::BackTab),
                });
            }
            let hint_x = if footer.is_empty() {
                footer.push(Span::styled(truncate_display(&hint, width), styles::S_DIM));
                Some(area.x)
            } else if used + hint.width() + 2 <= width {
                let x = area.x + (width - hint.width()) as u16;
                footer.push(Span::raw(" ".repeat(width - used - hint.width())));
                footer.push(Span::styled(hint, styles::S_DIM));
                Some(x)
            } else {
                None
            };
            if let Some(mut x) = hint_x {
                for part in &parts {
                    let part_width = part.label.width() as u16;
                    if x + part_width > area.right() {
                        break;
                    }
                    if let Some(key) = part.key {
                        self.footer_buttons.push(FooterButton {
                            area: Rect::new(x, row, part_width, 1),
                            key,
                        });
                    }
                    x += part_width + separator.width() as u16;
                }
            }
            frame.render_widget(
                Line::from(footer),
                Rect::new(area.x, area.bottom() - 1, area.width, 1),
            );
        }
        if let Some(cursor) = self.textarea.cursor_screen_pos(input_area) {
            frame.set_cursor_position(cursor);
        }
        if let Some(text) = self.pending_screen_copy.take() {
            self.copy_selected(&text);
        }
        self.screen_selection.render(frame.buffer_mut());
    }
}

pub(super) fn chat_area(area: Rect) -> Rect {
    let margin = if area.width >= 60 { 2 } else { 0 };
    Rect::new(
        area.x + margin,
        area.y,
        area.width.saturating_sub(margin * 2),
        area.height,
    )
}

fn shortcut_lines(area: Rect) -> Vec<Line<'static>> {
    let bindings = [
        ("Shift+Tab", "Switch Read / Act"),
        ("Ctrl+O", "Expand tool output"),
        ("Ctrl+T", "Expand thinking"),
        ("PgUp / PgDn", "Scroll transcript"),
        ("Ctrl+F", "Find in transcript"),
        ("Up", "Edit queued follow-up"),
        ("Esc", "Close help"),
    ];
    bindings
        .into_iter()
        .take(usize::from(area.height.saturating_sub(4)))
        .map(|(key, action)| {
            Line::from(vec![
                Span::styled(format!("{key:<14}"), styles::S_HINT),
                Span::raw(action),
            ])
        })
        .collect()
}

/// `!` padded to the width of `prompt`, so shell mode keeps the input aligned.
/// A footer region that acts like pressing `key` when clicked.
pub(super) struct FooterButton {
    pub(super) area: Rect,
    pub(super) key: KeyEvent,
}

/// One footer hint, clickable when it names a key.
struct HintPart {
    label: String,
    key: Option<KeyEvent>,
}

impl HintPart {
    fn text(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            key: None,
        }
    }

    fn key(label: &str, key: KeyEvent) -> Self {
        Self {
            label: label.into(),
            key: Some(key),
        }
    }
}

/// Draws the "jump to latest" button on the bottom row of `body`, flush
/// right, and returns where it landed. `new_lines` counts history lines that
/// arrived since the view left the bottom. `None` when `body` is too small.
fn render_latest_button(buffer: &mut Buffer, body: Rect, new_lines: usize) -> Option<Rect> {
    let label = match new_lines {
        0 => " Jump to latest ".to_string(),
        1 => " Jump to latest (1 new line) ".to_string(),
        count => format!(" Jump to latest ({count} new lines) "),
    };
    let width = label.width() as u16;
    if body.height < 2 || body.width < width {
        return None;
    }
    let button = Rect::new(body.right() - width, body.bottom() - 1, width, 1);
    buffer.set_stringn(button.x, button.y, &label, width as usize, styles::S_BUTTON);
    Some(button)
}

fn shell_prompt(prompt: &str) -> String {
    format!("{:<width$}", "!", width = prompt.width().max(1))
}

/// A user message as a shaded bar, with the prompt hanging to its left.
fn user_message_lines(text: &str, prompt: &str, prompt_style: Style) -> Vec<Line<'static>> {
    let mut lines = vec![Line::default()];
    for (index, text) in text.split('\n').enumerate() {
        let prefix = if index == 0 {
            format!("{prompt} ")
        } else {
            " ".repeat(prompt.width() + 1)
        };
        lines.push(
            Line::from(vec![
                Span::styled(prefix, prompt_style),
                Span::raw(text.to_owned()),
            ])
            .style(styles::S_USER_ECHO),
        );
    }
    lines
}

/// Narrowest terminal that shows the pet. A phone in portrait is about 100
/// columns wide.
const MIN_PET_WIDTH: u16 = 120;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event_render::{EventRenderer, RenderAction, apply_to_lines};
    use crate::widgets::pet::Pet;
    use crate::widgets::repl::{ReplConfig, StatusInfo};
    use flashmind_types::AgentEvent;
    use ratatui::backend::TestBackend;
    use ratatui::{Terminal, TerminalOptions, Viewport};
    use rust_decimal::Decimal;
    use std::io::Write;

    #[test]
    fn consecutive_commands_keep_the_transcript_position() {
        let mut repl = Repl::new(ReplConfig::default());
        let history: Vec<_> = (0..40)
            .map(|index| Line::from(format!("history {index}")))
            .collect();
        repl.tui.append_lines(&history).unwrap();
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let mut previous_top = 0;
        for (index, count) in [5, 1, 5, 0].into_iter().enumerate() {
            let id = index.to_string();
            let events = [
                AgentEvent::ToolStart {
                    id: id.clone(),
                    name: "exec".into(),
                    humanized: "example command".into(),
                    arguments: Default::default(),
                },
                AgentEvent::ToolResult {
                    id,
                    name: "exec".into(),
                    output: (0..count).map(|row| format!("output {row}\n")).collect(),
                    success: true,
                    elapsed_ms: 1,
                    sources: Vec::new(),
                },
            ];
            for (step, event) in events.into_iter().enumerate() {
                repl.apply_event(&event).unwrap();
                let history = repl.tui.transcript_lines();
                terminal
                    .draw(|frame| repl.render_input_frame(frame, &history))
                    .unwrap();
                if index > 0 {
                    assert_eq!(
                        repl.transcript_scroll.top,
                        previous_top + usize::from(step == 0)
                    );
                }
                previous_top = repl.transcript_scroll.top;
            }
        }
        repl.apply_event(&AgentEvent::TextDelta("reply".into()))
            .unwrap();
        let history = repl.tui.transcript_lines();
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        assert!(repl.transcript_scroll.top >= previous_top);
    }

    #[test]
    fn queued_followup_stays_by_the_input_while_reading_history() {
        let mut repl = Repl::new(ReplConfig::default());
        repl.pending_inputs.push_back(("First".into(), Vec::new()));
        repl.pending_inputs
            .push_back(("Check whitespace too.\nSecond line".into(), Vec::new()));
        let history: Vec<_> = (0..60)
            .map(|n| Line::from(format!("History {n}")))
            .collect();
        let mut terminal = Terminal::new(TestBackend::new(60, 14)).unwrap();
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        repl.process_key(KeyEvent::from(KeyCode::PageUp));
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        assert!(!repl.transcript_scroll.following);
        let y = repl.transcript_area.bottom();
        let row: String = (0..60)
            .map(|x| terminal.backend().buffer()[(x, y)].symbol())
            .collect();
        assert!(row.contains("Queued (2)  Check whitespace too.  Up: edit"));
        repl.process_key(KeyEvent::from(KeyCode::Up));
        assert_eq!(repl.textarea.text(), "Check whitespace too.\nSecond line");
        assert_eq!(repl.pending_inputs.len(), 1);
    }

    #[test]
    fn transcript_search_is_visible_and_preserves_the_draft() {
        use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

        for width in [40, 80] {
            let mut repl = Repl::new(ReplConfig::default());
            repl.textarea.insert_str("draft input");
            let mut terminal = Terminal::new(TestBackend::new(width, 24)).unwrap();
            repl.process_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
            terminal
                .draw(|frame| repl.render_input_frame(frame, &[]))
                .unwrap();
            let screen = terminal.backend().buffer();
            let search_row = (0..screen.area.height)
                .find(|&y| {
                    (0..width)
                        .map(|x| screen[(x, y)].symbol())
                        .collect::<String>()
                        .contains("Find:  | Esc: close")
                })
                .expect("Search mode has a visible input title.");
            let footer: String = (0..width)
                .map(|x| screen[(x, screen.area.height - 1)].symbol())
                .collect();
            assert!(footer.contains("Enter: next"));

            repl.process_key(KeyEvent::from(KeyCode::Char('x')));
            terminal
                .draw(|frame| repl.render_input_frame(frame, &[]))
                .unwrap();
            let search_title: String = (0..width)
                .map(|x| terminal.backend().buffer()[(x, search_row)].symbol())
                .collect();
            assert!(search_title.contains("Find: x | Esc: close"));
            assert_eq!(repl.textarea.text(), "draft input");

            repl.process_key(KeyEvent::from(KeyCode::Esc));
            terminal
                .draw(|frame| repl.render_input_frame(frame, &[]))
                .unwrap();
            let screen: String = terminal
                .backend()
                .buffer()
                .content
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            assert!(!screen.contains("Find:"));
            assert_eq!(repl.textarea.text(), "draft input");
        }
    }

    #[test]
    fn subagent_shortcut_is_visible_while_a_command_runs() {
        use flashmind_types::tool::BackgroundRequest;

        let mut repl = Repl::new(ReplConfig::default());
        repl.activity = Some("Working".into());
        repl.apply_event(&AgentEvent::SpawnedEvent {
            id: "worker".into(),
            task: "Inspect the code".into(),
            model: None,
            event: Box::new(AgentEvent::TextDelta(String::new())),
        })
        .unwrap();
        repl.apply_event(&AgentEvent::ToolBackgroundReady {
            id: "command".into(),
            request: Some(BackgroundRequest::default()),
        })
        .unwrap();

        assert!(
            repl.dynamic_lines(80)
                .iter()
                .any(|line| line.to_string().contains("Ctrl+G: open"))
        );
        assert!(
            repl.activity_line()
                .unwrap()
                .to_string()
                .contains("Ctrl+B: background")
        );
    }

    #[test]
    fn starting_and_stopping_activity_preserves_the_visible_transcript() {
        let history: Vec<_> = (0..40).map(|i| Line::from(format!("Line {i}"))).collect();
        for (width, height) in [(80, 24), (32, 8)] {
            let mut repl = Repl::new(ReplConfig::default());
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal
                .draw(|frame| repl.render_input_frame(frame, &history))
                .unwrap();
            let idle = terminal.backend().buffer().clone();
            for activity in [Some("Working".into()), None] {
                repl.activity = activity;
                terminal
                    .draw(|frame| repl.render_input_frame(frame, &history))
                    .unwrap();
                let screen = terminal.backend().buffer();
                let status_y = height - 2;
                let row: String = (0..width).map(|x| screen[(x, status_y)].symbol()).collect();
                assert_eq!(row.contains("Working"), repl.activity.is_some());
                assert!(idle.diff(screen).iter().all(|(_, y, _)| *y == status_y));
            }
        }
    }

    #[test]
    fn completed_commands_keep_one_row_and_the_elapsed_time() {
        let mut repl = Repl::new(ReplConfig::default());
        let label = "Run example checks with a description that needs wrapping in a small terminal";
        repl.renderer.render(&AgentEvent::ToolStart {
            name: "exec".into(),
            id: "1".into(),
            humanized: label.into(),
            arguments: Default::default(),
        });
        let actions = repl.renderer.render(&AgentEvent::ToolResult {
            name: "exec".into(),
            id: "1".into(),
            success: true,
            elapsed_ms: 1_300,
            output: String::new(),
            sources: vec![],
        });
        let history = match &actions[0] {
            RenderAction::FinishTool { output, .. } => vec![output.collapsed.clone()],
            _ => panic!("a completed tool replaces its live row"),
        };
        assert!(history[0].to_string().contains(label));
        let mut terminal = Terminal::new(TestBackend::new(200, 24)).unwrap();
        for width in [200, 40, 100, 20, 200] {
            terminal.backend_mut().resize(width, 24);
            terminal
                .draw(|frame| repl.render_input_frame(frame, &history))
                .unwrap();
            assert_eq!(repl.transcript_layout.rows(), 1);
            let body = repl.transcript_area;
            let buffer = terminal.backend().buffer();
            let first_row: String = (body.x..body.right())
                .map(|x| buffer[(x, body.y)].symbol())
                .collect();
            assert!(first_row.trim_end().ends_with("  1.3 s"), "{first_row:?}");
            let text: String = (body.y..body.bottom())
                .flat_map(|y| (body.x..body.right()).map(move |x| buffer[(x, y)].symbol()))
                .collect();
            if width == 200 {
                assert_eq!(repl.transcript_layout.rows(), 1);
                assert!(text.contains(label));
            }
        }
    }

    #[test]
    fn help_shows_live_cost_and_the_header_keeps_workspace_details() {
        let mut repl = Repl::new(ReplConfig::default());
        repl.show_shortcuts = true;
        repl.set_status(StatusInfo {
            working_dir: Some("/srv/project".into()),
            model: "provider/example-model".into(),
            cost: Some(Decimal::new(50, 2)),
            context: Some((25, 100)),
            git_branch: Some("example-branch".into()),
            ..StatusInfo::default()
        });
        let mut terminal = Terminal::new(TestBackend::new(200, 24)).unwrap();
        for (cost, expected) in [
            (Decimal::new(50, 2), "$0.500"),
            (Decimal::new(125, 2), "$1.25"),
            (Decimal::new(125, 2), "$1.25"),
        ] {
            repl.set_cost(cost);
            terminal
                .draw(|frame| repl.render_input_frame(frame, &[]))
                .unwrap();
            let buffer = terminal.backend().buffer();
            let footer: String = (0..200).map(|x| buffer[(x, 23)].symbol()).collect();
            for field in ["provider/example-model", "Context 25%", expected] {
                assert!(footer.contains(field), "missing footer field: {field}");
            }
            let header: String = (0..200).map(|x| buffer[(x, 0)].symbol()).collect();
            assert!(header.contains("srv/project") && header.contains("example-branch"));
            if cost > Decimal::ONE {
                assert!(!footer.contains("$0.500"));
            }
        }
    }

    #[test]
    fn status_shows_only_the_parent_and_current_directory() {
        for (directory, expected) in [
            ("/srv/team/project", "team/project"),
            ("/workspace", "workspace"),
            ("/", "/"),
            ("parent/current/", "parent/current"),
            ("current", "current"),
            (".", "."),
        ] {
            let status = StatusInfo {
                working_dir: Some(directory.into()),
                ..Default::default()
            };
            assert_eq!(status.display_directory().as_deref(), Some(expected));
        }
    }

    #[test]
    fn header_shows_the_current_directory_after_a_workspace_switch() {
        use std::path::Path;

        let mut repl = Repl::new(ReplConfig::default());
        repl.set_status(StatusInfo {
            model: "provider/example-model".into(),
            ..Default::default()
        });
        for width in [40, 80, 200] {
            let mut terminal = Terminal::new(TestBackend::new(width, 24)).unwrap();
            for (directory, displayed) in [
                ("/srv/team/project", "team/project"),
                ("/path/to/work", "to/work"),
            ] {
                repl.set_working_dir(Path::new(directory));
                terminal
                    .draw(|frame| repl.render_input_frame(frame, &[]))
                    .unwrap();
                let buffer = terminal.backend().buffer();
                let header: String = (0..width).map(|x| buffer[(x, 0)].symbol()).collect();
                let footer: String = (0..width).map(|x| buffer[(x, 23)].symbol()).collect();
                assert!(
                    header.contains(displayed),
                    "missing directory at width {width}"
                );
                assert!(!header.contains(directory));
                if directory == "/path/to/work" {
                    assert!(!header.contains("team/project"));
                }
                if width == 200 {
                    assert!(footer.contains("provider/example-model"));
                }
            }
        }
    }

    #[test]
    fn chat_uses_the_terminal_width_and_footer_fields_do_not_overlap() {
        let mut repl = Repl::new(ReplConfig::default());
        repl.set_status(StatusInfo {
            working_dir: Some("/srv/project".into()),
            model: "provider/example-model".into(),
            thinking: Some(flashmind_types::ReasoningLevel::Medium),
            cost: Some(rust_decimal::Decimal::new(123, 4)),
            context: Some((25, 100)),
            git_branch: Some("example-branch".into()),
        });
        repl.set_usage(1234, 56);
        let history = vec![Line::from("example text ".repeat(35))];
        for width in [24, 40, 80, 200] {
            let mut terminal = Terminal::new(TestBackend::new(width, 20)).unwrap();
            terminal
                .draw(|frame| repl.render_input_frame(frame, &history))
                .unwrap();
            let margin = if width >= 60 { 2 } else { 0 };
            assert_eq!(repl.transcript_area.width, width - margin * 2 - 1);
            let buffer = terminal.backend().buffer();
            let footer: String = (0..width).map(|x| buffer[(x, 19)].symbol()).collect();
            assert!(footer.contains("Act"));
            if width == 200 {
                assert!(footer.contains("example-model"));
                assert!(footer.contains("F1 Help"));
                for y in 0..20 {
                    for x in width - margin..width {
                        assert_eq!(buffer[(x, y)].symbol(), " ");
                    }
                }
            }
            let status = repl
                .status
                .as_ref()
                .unwrap()
                .to_spans(width as usize, false);
            assert!(Line::from(status).width() <= width as usize);
        }
    }

    #[test]
    fn footer_shows_read_mode_even_on_a_narrow_terminal() {
        use flashmind_types::InteractionMode;
        let mut repl = Repl::new(ReplConfig::default());
        repl.set_mode(InteractionMode::Read);
        repl.set_status(StatusInfo {
            model: "provider/long-example-model".into(),
            ..Default::default()
        });
        for width in [24, 80, 200] {
            let mut terminal = Terminal::new(TestBackend::new(width, 20)).unwrap();
            terminal
                .draw(|frame| repl.render_input_frame(frame, &[]))
                .unwrap();
            let buffer = terminal.backend().buffer();
            let footer: String = (0..width).map(|x| buffer[(x, 19)].symbol()).collect();
            assert!(footer.contains("Read") && footer.contains("F1 Help"));
        }
    }

    #[test]
    fn user_messages_are_a_shaded_bar_with_a_hanging_prompt() {
        let lines = user_message_lines("First line\nSecond line", ">", styles::S_ACCENT);
        assert_eq!(
            lines.iter().map(Line::to_string).collect::<Vec<_>>(),
            ["", "> First line", "  Second line"]
        );
        assert!(lines[1..].iter().all(|line| line.style.bg.is_some()));
        for row in layout_line(&lines[1], 8) {
            let mut buffer = ratatui::buffer::Buffer::empty(Rect::new(0, 0, 8, 1));
            buffer.set_line(0, 0, &row, 8);
            assert_eq!(buffer[(2, 0)].fg, ratatui::style::Color::Rgb(235, 235, 240));
        }
        let rows = layout_line(&lines[1], 20);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].width(), 20);
    }

    #[test]
    #[cfg(feature = "markdown")]
    fn link_labels_survive_streaming_completion_and_reflow() {
        let mut repl = Repl::new(ReplConfig::default());
        let label = "a reference label that wraps across terminal rows";
        repl.renderer.render(&AgentEvent::TextDelta(format!(
            "Read [{label}](https://example.com/reference) for details."
        )));
        let mut terminal = Terminal::new(TestBackend::new(100, 12)).unwrap();
        let mut history = Vec::new();
        for completed in [false, true] {
            if completed {
                let actions = repl.renderer.flush();
                repl.renderer.record_actions(&actions);
                history = repl.renderer.lines().to_vec();
            }
            for width in [35, 100] {
                terminal.backend_mut().resize(width, 12);
                terminal
                    .draw(|frame| repl.render_input_frame(frame, &history))
                    .unwrap();
                assert!(!repl.screen_links.is_empty());
                assert!(
                    repl.screen_links
                        .values()
                        .all(|target| target.as_str() == "https://example.com/reference")
                );
                let buffer = terminal.backend().buffer();
                let mut positions: Vec<_> = repl.screen_links.keys().collect();
                positions.sort_unstable_by_key(|position| (position.y, position.x));
                let linked_text = positions
                    .iter()
                    .map(|position| buffer[**position].symbol())
                    .collect::<String>();
                if width == 100 {
                    assert_eq!(linked_text, label);
                }
                if repl.transcript_scroll.max > 0 {
                    repl.transcript_scroll.jump_to(1);
                    terminal
                        .draw(|frame| repl.render_input_frame(frame, &history))
                        .unwrap();
                    assert!(!repl.screen_links.is_empty());
                    assert!(
                        repl.screen_links
                            .keys()
                            .all(|position| repl.transcript_area.contains(*position))
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(feature = "markdown")]
    fn completed_reply_reflows_when_the_terminal_shrinks_and_grows() {
        let mut repl = Repl::new(ReplConfig::default());
        let text = "A completed response should reflow to the current terminal width. ".repeat(8);
        repl.renderer.set_width(30);
        let actions = repl.renderer.render(&AgentEvent::TextDelta(text.clone()));
        repl.renderer.record_actions(&actions);
        let actions = repl.renderer.flush();
        repl.renderer.record_actions(&actions);
        let history = repl.renderer.lines().to_vec();
        assert_eq!(
            history
                .iter()
                .filter(|line| !line.to_string().is_empty())
                .count(),
            1
        );
        let mut terminal = Terminal::new(TestBackend::new(40, 12)).unwrap();
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        let narrow_rows = repl.transcript_layout.rows();
        terminal.backend_mut().resize(200, 12);
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        assert_eq!(repl.transcript_area.width, 195);
        assert!(repl.transcript_layout.rows() < narrow_rows);
        terminal.backend_mut().resize(40, 12);
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        assert_eq!(repl.transcript_layout.rows(), narrow_rows);
        let cursor = terminal.get_cursor_position().unwrap();
        assert!(terminal.backend().buffer().area.contains(cursor));
    }

    #[test]
    fn live_preview_keeps_all_lines_of_an_open_paragraph() {
        let mut repl = Repl::new(ReplConfig::default());
        let actions = repl
            .renderer
            .render(&AgentEvent::TextDelta("First line\nsecond line".into()));
        assert!(actions.is_empty());
        let text = repl
            .dynamic_lines(40)
            .iter()
            .map(Line::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("First line"));
        assert!(text.contains("second line"));
    }

    #[test]
    #[cfg(feature = "markdown")]
    fn live_preview_shows_unclosed_code_and_expanded_reasoning() {
        let mut repl = Repl::new(ReplConfig::default());
        repl.renderer.render(&AgentEvent::TextDelta(
            "```rust\nlet first = 1;\nlet second = 2;".into(),
        ));
        let text = repl
            .dynamic_lines(80)
            .iter()
            .map(Line::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("let first = 1;"));
        assert!(text.contains("let second = 2;"));
        repl.set_expand_reasoning(true).unwrap();
        repl.renderer
            .render(&AgentEvent::ReasoningDelta("considering options".into()));
        let text = repl
            .dynamic_lines(80)
            .iter()
            .map(Line::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("considering options"));
        repl.set_expand_reasoning(false).unwrap();
        let text = repl
            .dynamic_lines(80)
            .iter()
            .map(Line::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("thinking (live, ctrl+t to expand)"));
        assert!(!text.contains("considering options"));
    }

    #[test]
    fn collapsed_live_thinking_keeps_a_single_summary_row() {
        let mut repl = Repl::new(ReplConfig::default());
        for _ in 0..12 {
            repl.renderer.render(&AgentEvent::ReasoningDelta(
                "a long thought with several words\n\n".into(),
            ));
            let lines = repl.dynamic_lines(20);
            assert_eq!(lines.len(), 1);
            assert!(lines[0].to_string().contains("thinking (live"));
        }
        repl.set_expand_reasoning(true).unwrap();
        let lines = repl.dynamic_lines(20);
        assert!(lines.len() > 12);
        assert!(
            lines
                .iter()
                .any(|line| line.to_string().contains("a long thought"))
        );
    }

    #[test]
    fn pet_hides_on_narrow_terminals() {
        let mut repl = Repl::new(ReplConfig::default());
        repl.enable_pet(Pet::Cat);
        assert_eq!(repl.pet_cols(MIN_PET_WIDTH - 1), 0);
        assert!(repl.pet_cols(MIN_PET_WIDTH) > 0);
    }

    #[test]
    fn input_cursor_stays_inside_frame_with_progress_and_wrapped_input() {
        let mut repl = Repl::new(ReplConfig::default());
        repl.textarea.insert_str(&"example input ".repeat(80));
        repl.enable_pet(Pet::Cat);
        repl.live_output = (0..40)
            .map(|index| Line::from(format!("progress {index}")))
            .collect();
        for (width, height) in [(80, 12), (40, 8), (16, 5)] {
            let area = Rect::new(0, 4, width, height);
            let mut terminal = Terminal::with_options(
                TestBackend::new(width, height + 4),
                TerminalOptions {
                    viewport: Viewport::Fixed(area),
                },
            )
            .unwrap();
            terminal
                .draw(|frame| repl.render_input_frame(frame, &[]))
                .unwrap();
            let cursor = terminal.get_cursor_position().unwrap();
            assert!(area.contains(cursor), "cursor {cursor:?} outside {area:?}");
            let screen: String = terminal
                .backend()
                .buffer()
                .content
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            assert!(screen.contains("example"));
        }
    }

    #[test]
    fn a_new_transcript_line_redraws_a_few_rows_not_the_screen() {
        #[derive(Clone, Default)]
        struct Sink(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl Write for Sink {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut repl = Repl::new(ReplConfig::default());
        let mut history = user_message_lines("example question", ">", styles::S_ACCENT);
        history.extend((0..60).map(|index| {
            Line::from(vec![
                Span::raw("  "),
                Span::raw(format!("line {index} {}", "word ".repeat(20))),
            ])
        }));
        let sink = Sink::default();
        let mut presenter = crate::present::Presenter::new(sink.clone()).unwrap();
        let mut written = Vec::new();
        for _ in 0..2 {
            sink.0.lock().unwrap().clear();
            presenter
                .draw((120, 40), |frame| repl.render_input_frame(frame, &history))
                .unwrap();
            written.push(sink.0.lock().unwrap().len());
            history.push(Line::from("    \u{2713} exec  example command"));
        }
        assert!(written[1] * 5 < written[0], "{written:?}");
    }

    #[test]
    fn tool_output_space_survives_replies_and_later_tools() {
        let mut repl = Repl::new(ReplConfig::default());
        let history: Vec<_> = (0..30)
            .map(|i| Line::from(format!("history {i}")))
            .collect();
        let mut terminal = Terminal::new(TestBackend::new(80, 12)).unwrap();
        let start = AgentEvent::ToolStart {
            name: "exec".into(),
            id: "first".into(),
            humanized: "First command".into(),
            arguments: Default::default(),
        };
        repl.apply_event(&start).unwrap();
        repl.live_output = (0..4).map(|i| Line::from(format!("output {i}"))).collect();
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        let peak = repl.transcript_scroll.max;

        repl.apply_event(&AgentEvent::TextDelta("Reply".into()))
            .unwrap();
        repl.live_output = vec![Line::from("reply")];
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        assert_eq!(repl.transcript_scroll.max, peak);

        repl.echo_input("next prompt").unwrap();
        repl.apply_event(&AgentEvent::ToolStart {
            name: "exec".into(),
            id: "second".into(),
            humanized: "Second command".into(),
            arguments: Default::default(),
        })
        .unwrap();
        repl.live_output = vec![Line::from("one line")];
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
        assert_eq!(repl.transcript_scroll.max, peak);
    }

    #[test]
    fn completed_edit_keeps_its_summary_visible_after_a_large_diff() {
        use flashmind_types::tool::DiffLine;

        for history_rows in [2, 40] {
            let mut repl = Repl::new(ReplConfig::default());
            let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
            let history: Vec<_> = (0..history_rows)
                .map(|i| Line::from(format!("history {i}")))
                .collect();
            repl.commit_lines(&history).unwrap();
            repl.apply_event(&AgentEvent::ToolStart {
                name: "edit".into(),
                id: "edit".into(),
                humanized: "Editing example.rs".into(),
                arguments: Default::default(),
            })
            .unwrap();
            repl.apply_event(&AgentEvent::FileDiff {
                path: "example.rs".into(),
                diff: (1..=50)
                    .map(|line| DiffLine::Added {
                        content: "new content".into(),
                        line,
                    })
                    .collect(),
            })
            .unwrap();
            let history = repl.tui.transcript_lines();
            terminal
                .draw(|frame| repl.render_input_frame(frame, &history))
                .unwrap();
            repl.process_key(KeyEvent::from(KeyCode::PageUp));
            assert!(repl.transcript_scroll.top < repl.transcript_scroll.max);

            repl.apply_event(&AgentEvent::ToolResult {
                name: "edit".into(),
                id: "edit".into(),
                output: "OK".into(),
                success: true,
                elapsed_ms: 1,
                sources: Vec::new(),
            })
            .unwrap();
            let history = repl.tui.transcript_lines();
            terminal
                .draw(|frame| repl.render_input_frame(frame, &history))
                .unwrap();
            let body = repl.transcript_area;
            let buffer = terminal.backend().buffer();
            let summary_row = (body.y..body.bottom()).find(|&row| {
                let text: String = (body.x..body.right())
                    .map(|x| buffer[(x, row)].symbol())
                    .collect();
                text.contains("Changed example.rs")
            });
            if history_rows == 2 {
                assert_eq!(repl.transcript_scroll.max, 0);
                assert!(summary_row.is_some());
            } else {
                assert!(summary_row.is_some_and(|row| body.bottom() - row <= 6));
            }
            assert!(repl.latest_button.is_none());
        }
    }

    #[test]
    fn tool_progress_replaces_live_lines_and_preserves_preceding_output() {
        let mut renderer = EventRenderer::new();
        let mut live = vec![Line::from("preceding answer")];
        let start = AgentEvent::ToolStart {
            name: "exec".into(),
            id: "call-1".into(),
            humanized: "Example command".into(),
            arguments: Default::default(),
        };
        apply_to_lines(&mut live, &renderer.render(&start), true);
        for index in 0..100 {
            let event = AgentEvent::ToolProgress {
                id: "call-1".into(),
                line: format!("progress {index}"),
            };
            apply_to_lines(&mut live, &renderer.render(&event), true);
            assert!(live.len() <= 15);
        }
        let result = AgentEvent::ToolResult {
            name: "exec".into(),
            id: "call-1".into(),
            output: "command completed".into(),
            success: true,
            elapsed_ms: 1,
            sources: Vec::new(),
        };
        apply_to_lines(&mut live, &renderer.render(&result), true);
        let text: String = live
            .iter()
            .flat_map(|line| line.spans.iter().map(|span| span.content.as_ref()))
            .collect();
        assert!(text.contains("preceding answer"));
        assert!(text.contains("command completed"));
        assert!(text.contains("progress 0"));
        assert!(text.contains("progress 99"));
        assert!(!renderer.tool_running());
    }
}
