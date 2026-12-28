//! Interactive choice selection widget.
//!
//! Presents a list of options that the user can navigate and select.  Some
//! options may accept free-form text input.  The widget is a standalone state
//! machine — call [`ChoicePicker::handle_key`] with keyboard events and
//! [`ChoicePicker::lines`] to render the current state.
//!
//! Long lists use a bounded viewport to keep the selection and controls visible.
//! Pickers created with
//! [`ChoicePicker::searchable`] additionally accept typed characters to filter
//! the visible options.

use ratatui::Frame;
use ratatui::crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::exit_confirm::{EXIT_HINT, ExitConfirm};
use crate::styles::S_DIM;

// ---------------------------------------------------------------------------
// Public types

#[derive(Debug, Clone)]
pub struct ChoiceOption {
    pub label: String,
    pub accepts_input: bool,
}

#[derive(Debug, Clone)]
pub struct ChoiceResponse {
    pub selected: usize,
    pub label: String,
    pub input: String,
}

#[derive(Debug)]
pub enum ChoicePickerAction {
    Select(ChoiceResponse),
    Cancel,
    Delete(usize),
    /// Ctrl-C pressed twice: leave the whole flow, not just this picker.
    Quit,
}

// ---------------------------------------------------------------------------
// Widget

#[derive(Debug, Clone)]
struct TabDef {
    label: String,
    members: Vec<usize>,
}

#[derive(Debug)]
pub struct ChoicePicker {
    pub title: String,
    pub options: Vec<ChoiceOption>,
    /// Index into `options` of the highlighted entry.
    pub selected: usize,
    pub input_buffer: String,
    pub editing_input: bool,
    previews: Vec<String>,
    /// Show previews as they are, with keys to scroll them, from this row.
    /// `None` shows the first rows only.
    preview_from: Option<usize>,
    /// When enabled, typed characters filter the list and `^D` deletes.
    searchable: bool,
    query: String,
    /// Indices into `options` that match the current query, in original order.
    filtered: Vec<usize>,
    /// Optional tab groups. Empty means no tabs (single flat list).
    tabs: Vec<TabDef>,
    active_tab: usize,
    /// What Esc does, shown in the key hint (e.g. "cancel" or "back").
    esc_hint: &'static str,
    cancel_on_input_esc: bool,
    exit: ExitConfirm,
    /// Mask typed input with `*` (for secrets). Tab toggles `revealed`.
    secret: bool,
    revealed: bool,
}

impl ChoicePicker {
    pub fn new(title: String, options: Vec<ChoiceOption>) -> Self {
        let filtered = (0..options.len()).collect();
        Self {
            title,
            options,
            selected: 0,
            input_buffer: String::new(),
            editing_input: false,
            previews: Vec::new(),
            preview_from: None,
            searchable: false,
            query: String::new(),
            filtered,
            tabs: Vec::new(),
            active_tab: 0,
            esc_hint: "cancel",
            cancel_on_input_esc: false,
            exit: ExitConfirm::default(),
            secret: false,
            revealed: false,
        }
    }

    /// Label the Esc key in the hint line. Esc still returns `Cancel`; this
    /// lets multi-step flows describe it as "back".
    pub fn esc_hint(mut self, label: &'static str) -> Self {
        self.esc_hint = label;
        self
    }

    /// Cancel on Esc while editing input instead of leaving input mode.
    pub fn cancel_on_input_esc(mut self) -> Self {
        self.cancel_on_input_esc = true;
        self
    }

    /// Show typed input as `*` until the user presses Tab to reveal it.
    pub fn secret(mut self) -> Self {
        self.secret = true;
        self
    }

    pub fn with_previews(mut self, previews: Vec<String>) -> Self {
        self.previews = previews;
        self
    }

    /// Show previews in full. One that does not fit says so, and PageUp and
    /// PageDown scroll it.
    pub fn whole_previews(mut self) -> Self {
        self.preview_from = Some(0);
        self
    }

    /// Enable type-to-search filtering. In this mode printable keys edit a
    /// query that filters the list, and `Ctrl+D` deletes the highlighted entry.
    pub fn searchable(mut self, on: bool) -> Self {
        self.searchable = on;
        self
    }

    /// Attach tab groups. Each tab names a subset of `options` by index. The
    /// active tab's members are intersected with the search query. Empty tabs
    /// leave the picker as a single flat list.
    pub fn with_tabs(mut self, tabs: Vec<(String, Vec<usize>)>) -> Self {
        self.tabs = tabs
            .into_iter()
            .map(|(label, members)| TabDef { label, members })
            .collect();
        self.active_tab = 0;
        self.refilter();
        self
    }

    pub fn active_tab(&self) -> usize {
        self.active_tab
    }

    /// Cycle to the next (`forward`) or previous tab, wrapping. No-op without tabs.
    fn switch_tab(&mut self, forward: bool) {
        if self.tabs.is_empty() {
            return;
        }
        let n = self.tabs.len();
        self.active_tab = if forward {
            (self.active_tab + 1) % n
        } else {
            (self.active_tab + n - 1) % n
        };
        self.refilter();
        self.selected = self.filtered.first().copied().unwrap_or(0);
    }

    pub fn respond(&self) -> ChoiceResponse {
        let Some(option) = self.options.get(self.selected) else {
            return ChoiceResponse {
                selected: 0,
                label: String::new(),
                input: String::new(),
            };
        };
        ChoiceResponse {
            selected: self.selected,
            label: option.label.clone(),
            input: if option.accepts_input {
                self.input_buffer.clone()
            } else {
                String::new()
            },
        }
    }

    pub fn handle_event(&mut self, event: Event) -> Option<ChoicePickerAction> {
        match event {
            Event::Key(key) => self.handle_key(key),
            Event::Paste(text) => {
                self.handle_paste(&text);
                None
            }
            _ => None,
        }
    }

    /// Paste into the selected input or search query without submitting it.
    fn handle_paste(&mut self, text: &str) {
        let text: String = text.chars().filter(|c| !c.is_control()).collect();
        if self
            .options
            .get(self.selected)
            .is_some_and(|o| o.accepts_input)
        {
            self.editing_input = true;
            self.input_buffer.push_str(&text);
        } else if self.searchable {
            self.query.push_str(&text);
            self.refilter();
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Option<ChoicePickerAction> {
        if ExitConfirm::is_ctrl_c(&key) {
            return self.exit.press().then_some(ChoicePickerAction::Quit);
        }

        if self.options.is_empty() {
            return match key.code {
                KeyCode::Esc => Some(ChoicePickerAction::Cancel),
                _ => None,
            };
        }

        if self.editing_input {
            match key.code {
                KeyCode::Enter => return Some(ChoicePickerAction::Select(self.respond())),
                KeyCode::Esc if self.cancel_on_input_esc => {
                    return Some(ChoicePickerAction::Cancel);
                }
                KeyCode::Esc => self.editing_input = false,
                KeyCode::Up => self.up(),
                KeyCode::Tab if self.secret => self.revealed = !self.revealed,
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.input_buffer.push(c);
                }
                KeyCode::Backspace => {
                    self.input_buffer.pop();
                }
                _ => {}
            }
            return None;
        }

        if self.searchable {
            return self.handle_key_search(key);
        }

        // Ctrl+D deletes the selected option, matching searchable mode and the
        // PlanPicker.  (Esc cancels in every mode.)
        if key.code == KeyCode::Char('d') && key.modifiers.contains(KeyModifiers::CONTROL) {
            return Some(ChoicePickerAction::Delete(self.selected));
        }

        match key.code {
            KeyCode::Up => self.up(),
            KeyCode::Down => self.down(),
            KeyCode::PageUp | KeyCode::PageDown => {
                let (width, height) = ratatui::crossterm::terminal::size().unwrap_or((80, 24));
                self.scroll_preview(key.code == KeyCode::PageDown, width.into(), height.into());
            }
            KeyCode::Tab => self.switch_tab(true),
            KeyCode::BackTab => self.switch_tab(false),
            KeyCode::Enter => {
                if self.options[self.selected].accepts_input {
                    self.editing_input = true;
                    return None;
                }
                return Some(ChoicePickerAction::Select(self.respond()));
            }
            KeyCode::Esc => return Some(ChoicePickerAction::Cancel),
            KeyCode::Char('d') | KeyCode::Delete => {
                return Some(ChoicePickerAction::Delete(self.selected));
            }
            _ => {}
        }
        None
    }

    /// Key handling for searchable pickers: printable chars edit the query.
    fn handle_key_search(&mut self, key: KeyEvent) -> Option<ChoicePickerAction> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);

        if ctrl {
            return match key.code {
                KeyCode::Char('d') => {
                    if self.filtered.is_empty() {
                        None
                    } else {
                        Some(ChoicePickerAction::Delete(self.selected))
                    }
                }
                KeyCode::Char('u') => {
                    self.query.clear();
                    self.refilter();
                    None
                }
                _ => None,
            };
        }

        match key.code {
            KeyCode::Up => self.up(),
            KeyCode::Down => self.down(),
            KeyCode::Tab => self.switch_tab(true),
            KeyCode::BackTab => self.switch_tab(false),
            KeyCode::Enter => {
                if self.filtered.is_empty() {
                    return None;
                }
                return Some(ChoicePickerAction::Select(self.respond()));
            }
            KeyCode::Esc => return Some(ChoicePickerAction::Cancel),
            KeyCode::Backspace => {
                self.query.pop();
                self.refilter();
            }
            KeyCode::Char(c) => {
                self.query.push(c);
                self.refilter();
            }
            _ => {}
        }
        None
    }

    pub fn lines(&self) -> Vec<Line<'static>> {
        let (width, height) = ratatui::crossterm::terminal::size().unwrap_or((80, 24));
        self.lines_for_size(width as usize, height as usize)
    }

    pub fn render(&self, frame: &mut Frame<'_>) {
        let area = frame.area();
        let lines = self.lines_for_size(area.width as usize, area.height as usize);
        frame.render_widget(Paragraph::new(lines), area);
    }

    /// All rows of the selected preview, and how many fit on the screen with
    /// the options.
    fn whole_preview(&self, width: usize, height: usize) -> (Vec<String>, usize) {
        let text = self.previews.get(self.selected).map_or("", String::as_str);
        let rows = wrap_all(text, width.saturating_sub(3));
        // The rows that `lines_for_size` keeps for itself, and the row that
        // tells what is not shown.
        let fits = height.saturating_sub(self.filtered.len() + 8).max(1);
        (rows, fits)
    }

    fn scroll_preview(&mut self, down: bool, width: usize, height: usize) {
        let (rows, fits) = self.whole_preview(width, height);
        if let Some(from) = &mut self.preview_from {
            *from = if down {
                (*from + fits).min(rows.len().saturating_sub(fits))
            } else {
                from.saturating_sub(fits)
            };
        }
    }

    /// The rows of the selected preview to show.
    fn preview_rows(&self, width: usize, height: usize) -> Vec<String> {
        let Some(from) = self.preview_from else {
            return self
                .previews
                .get(self.selected)
                .map(|preview| wrap_preview(preview, width.saturating_sub(3)))
                .unwrap_or_default();
        };
        let (rows, fits) = self.whole_preview(width, height);
        if rows.len() <= fits {
            return rows;
        }
        // The window can have changed since the last key.
        let from = from.min(rows.len() - fits);
        let note = format!(
            "[rows {}-{} of {}: PageUp/PageDown shows the rest]",
            from + 1,
            from + fits,
            rows.len()
        );
        let shown = rows.into_iter().skip(from).take(fits);
        std::iter::once(note).chain(shown).collect()
    }

    fn lines_for_size(&self, width: usize, height: usize) -> Vec<Line<'static>> {
        let has_previews = !self.previews.is_empty();
        let selected_preview = self.preview_rows(width, height);
        let width = width.saturating_sub(1);
        let preview_rows = if selected_preview.is_empty() {
            0
        } else {
            selected_preview.len() + 1
        };
        let reserved = 4
            + usize::from(self.searchable)
            + usize::from(!self.tabs.is_empty())
            + preview_rows
            + 2
            + usize::from(self.editing_input);
        let window = height.saturating_sub(reserved).max(1);

        // Center the cursor within the viewport when the list overflows.
        let total = self.filtered.len();
        let cursor = self.cursor_pos();
        let scroll = if total <= window {
            0
        } else {
            cursor.saturating_sub(window / 2).min(total - window)
        };
        let end = (scroll + window).min(total);

        let mut lines = Vec::new();

        lines.push(Line::from(Span::styled(
            format!("  {}", self.title),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )));
        if !self.tabs.is_empty() {
            let mut spans = vec![Span::styled("  ", S_DIM)];
            for (i, tab) in self.tabs.iter().enumerate() {
                if i > 0 {
                    spans.push(Span::styled(" · ", S_DIM));
                }
                let text = format!("{} ({})", tab.label, tab.members.len());
                let style = if i == self.active_tab {
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else {
                    S_DIM
                };
                spans.push(Span::styled(text, style));
            }
            lines.push(Line::from(spans));
        }
        if self.searchable {
            let q = if self.query.is_empty() {
                Span::styled("(type to search)", S_DIM)
            } else {
                Span::styled(self.query.clone(), Style::default().fg(Color::Yellow))
            };
            lines.push(Line::from(vec![Span::styled("  search: ", S_DIM), q]));
        }
        lines.push(Line::from(""));

        if total == 0 {
            lines.push(Line::from(Span::styled("  (no matches)", S_DIM)));
        }

        if scroll > 0 {
            lines.push(Line::from(Span::styled(
                format!("  \u{2191} {scroll} more"),
                S_DIM,
            )));
        }

        for &i in &self.filtered[scroll..end] {
            let option = &self.options[i];
            let is_selected = self.selected == i;

            let mut spans = vec![];

            if is_selected {
                spans.push(Span::styled("▸ ", Style::default().fg(Color::Blue)));
            } else {
                spans.push(Span::raw("  "));
            }

            spans.push(Span::styled(
                format!("{}. ", i + 1),
                Style::default().fg(Color::DarkGray),
            ));

            let label_style = if option.accepts_input && !is_selected {
                Style::default().add_modifier(Modifier::DIM)
            } else if is_selected {
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::White)
            };
            spans.push(Span::styled(option.label.clone(), label_style));

            lines.push(Line::from(spans));

            if option.accepts_input && is_selected && self.editing_input {
                let input = if self.secret && !self.revealed {
                    "*".repeat(self.input_buffer.chars().count())
                } else {
                    self.input_buffer.clone()
                };
                lines.push(Line::from(Span::styled(
                    format!("    {input}_"),
                    Style::default().fg(Color::Yellow),
                )));
            }
        }

        if end < total {
            lines.push(Line::from(Span::styled(
                format!("  \u{2193} {} more", total - end),
                S_DIM,
            )));
        }

        if !selected_preview.is_empty() {
            lines.push(Line::from(""));
            for preview in selected_preview {
                lines.push(Line::from(Span::styled(format!("  {preview}"), S_DIM)));
            }
        }

        lines.push(Line::from(""));

        let keys = if self.searchable {
            "  type: search  \u{2191}/\u{2193}: navigate  Enter: select  ^D: delete"
        } else if has_previews {
            "  \u{2191}/\u{2193}: navigate  Enter: select  d: delete"
        } else {
            "  \u{2191}/\u{2193}: navigate  Enter: select"
        };
        let mut hint = format!("{keys}  Esc: {}", self.esc_hint);
        if !self.tabs.is_empty() {
            hint.push_str("  Tab: switch");
        } else if self.secret && self.editing_input {
            hint.push_str(if self.revealed {
                "  Tab: hide"
            } else {
                "  Tab: show"
            });
        }
        if self.exit.pending() {
            lines.push(Line::from(Span::styled(
                format!("  {EXIT_HINT}"),
                Style::default().fg(Color::Yellow),
            )));
        } else {
            lines.push(Line::from(Span::styled(hint, S_DIM)));
        }

        lines
            .into_iter()
            .take(height)
            .map(|mut line| {
                let mut remaining = width;
                for span in &mut line.spans {
                    let text = fit_text(&span.content, remaining);
                    remaining = remaining.saturating_sub(text.width());
                    span.content = text.into();
                }
                line
            })
            .collect()
    }

    pub fn set_previews(&mut self, previews: Vec<String>) {
        self.previews = previews;
    }

    pub fn remove(&mut self, index: usize) {
        if index >= self.options.len() {
            return;
        }
        self.options.remove(index);
        if index < self.previews.len() {
            self.previews.remove(index);
        }
        for tab in &mut self.tabs {
            tab.members.retain(|&m| m != index);
            for m in &mut tab.members {
                if *m > index {
                    *m -= 1;
                }
            }
        }
        if self.selected >= self.options.len() && self.selected > 0 {
            self.selected -= 1;
        }
        self.refilter();
    }

    /// Position of the highlighted entry within the filtered view.
    fn cursor_pos(&self) -> usize {
        self.filtered
            .iter()
            .position(|&i| i == self.selected)
            .unwrap_or(0)
    }

    /// Recompute `filtered` from the current query and keep `selected` valid.
    fn refilter(&mut self) {
        let q = self.query.to_lowercase();
        let base: Vec<usize> = if self.tabs.is_empty() {
            (0..self.options.len()).collect()
        } else {
            self.tabs
                .get(self.active_tab)
                .map(|t| t.members.clone())
                .unwrap_or_default()
        };
        self.filtered = base
            .into_iter()
            .filter(|&i| {
                let Some(o) = self.options.get(i) else {
                    return false;
                };
                if q.is_empty() {
                    return true;
                }
                if o.label.to_lowercase().contains(&q) {
                    return true;
                }
                self.previews
                    .get(i)
                    .map(|p| p.to_lowercase().contains(&q))
                    .unwrap_or(false)
            })
            .collect();

        // Keep the highlight on a visible entry.
        if !self.filtered.contains(&self.selected) {
            self.selected = self.filtered.first().copied().unwrap_or(0);
        }
    }

    fn up(&mut self) {
        if self.editing_input {
            self.editing_input = false;
        }
        let cursor = self.cursor_pos();
        if cursor > 0 {
            self.selected = self.filtered[cursor - 1];
        }
    }

    fn down(&mut self) {
        let cursor = self.cursor_pos();
        if cursor + 1 < self.filtered.len() {
            self.selected = self.filtered[cursor + 1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    fn opts(labels: &[&str]) -> Vec<ChoiceOption> {
        labels
            .iter()
            .map(|l| ChoiceOption {
                label: (*l).to_string(),
                accepts_input: false,
            })
            .collect()
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl_c() -> KeyEvent {
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
    }

    #[test]
    fn ctrl_c_twice_quits_and_shows_hint_after_first() {
        let mut picker = ChoicePicker::new("Pick".into(), opts(&["a", "b"]));
        assert!(picker.handle_key(ctrl_c()).is_none());
        let hint = picker.lines_for_size(80, 24).last().unwrap().to_string();
        assert!(hint.contains(EXIT_HINT), "{hint}");
        assert!(matches!(
            picker.handle_key(ctrl_c()),
            Some(ChoicePickerAction::Quit)
        ));
    }

    #[test]
    fn ctrl_c_does_not_type_into_input() {
        let mut picker = ChoicePicker::new(
            "Key".into(),
            vec![ChoiceOption {
                label: "API key".into(),
                accepts_input: true,
            }],
        );
        picker.handle_key(key(KeyCode::Enter));
        picker.handle_key(key(KeyCode::Char('x')));
        picker.handle_key(ctrl_c());
        assert_eq!(picker.input_buffer, "x");
        assert!(matches!(
            picker.handle_key(ctrl_c()),
            Some(ChoicePickerAction::Quit)
        ));
    }

    #[test]
    fn session_previews_stay_below_list_and_fit_terminal() {
        let options = (0..89)
            .map(|index| ChoiceOption {
                label: format!("Session {index}: {}", "界".repeat(50)),
                accepts_input: false,
            })
            .collect();
        let mut picker = ChoicePicker::new("Sessions".into(), options)
            .with_previews(
                (0..89)
                    .map(|index| format!("details {index}\n{}", "界".repeat(200)))
                    .collect(),
            )
            .searchable(true);
        picker.selected = 2;
        for (width, height) in [(120, 32), (80, 24), (40, 18), (10, 8)] {
            let lines = picker.lines_for_size(width, height);
            assert!(lines.len() <= height);
            assert!(lines.iter().all(|line| line.width() < width));
            let text = lines
                .iter()
                .map(|line| {
                    line.spans
                        .iter()
                        .map(|span| span.content.as_ref())
                        .collect::<String>()
                })
                .collect::<Vec<_>>();
            assert!(!text.iter().any(|line| line.contains("details 1")));
            if width >= 40 {
                let preview = text
                    .iter()
                    .position(|line| line.contains("details 2"))
                    .unwrap();
                assert!(
                    text[..preview]
                        .iter()
                        .any(|line| line.contains("Session 2"))
                );
                assert!(!text[preview..].iter().any(|line| line.contains("Session ")));
            }
        }
    }

    #[test]
    fn preview_wrap_uses_display_width_and_handles_zero_width() {
        assert_eq!(wrap_preview("界界界", 4), vec!["界界", "界"]);
        assert!(wrap_preview("example", 0).is_empty());
        assert_eq!(fit_text("a\tb", 3), "a b");
    }

    #[test]
    fn paste_edits_selected_input_without_submitting() {
        let mut picker = ChoicePicker::new(
            "API key".into(),
            vec![ChoiceOption {
                label: "Key".into(),
                accepts_input: true,
            }],
        );
        assert!(
            picker
                .handle_event(Event::Paste("example-key\r\n".into()))
                .is_none()
        );
        assert_eq!(picker.respond().input, "example-key");
        assert!(
            picker
                .handle_event(Event::Paste("-suffix".into()))
                .is_none()
        );
        let Some(ChoicePickerAction::Select(response)) = picker.handle_key(key(KeyCode::Enter))
        else {
            panic!("Enter should submit the pasted input");
        };
        assert_eq!(response.input, "example-key-suffix");
    }

    #[test]
    fn esc_cancels_input_when_enabled() {
        for paste in [false, true] {
            let mut picker = ChoicePicker::new(
                "API key".into(),
                vec![ChoiceOption {
                    label: "Key".into(),
                    accepts_input: true,
                }],
            )
            .esc_hint("back")
            .cancel_on_input_esc()
            .secret();
            if paste {
                picker.handle_event(Event::Paste("example-key".into()));
            } else {
                picker.handle_key(key(KeyCode::Enter));
                for c in "example-key".chars() {
                    picker.handle_key(key(KeyCode::Char(c)));
                }
            }
            assert!(matches!(
                picker.handle_key(key(KeyCode::Esc)),
                Some(ChoicePickerAction::Cancel)
            ));
            assert_eq!(picker.input_buffer, "example-key");
        }
    }

    #[test]
    fn esc_leaves_input_mode_by_default() {
        let mut picker = ChoicePicker::new(
            "Input".into(),
            vec![ChoiceOption {
                label: "Text".into(),
                accepts_input: true,
            }],
        );
        picker.handle_event(Event::Paste("example".into()));
        assert!(picker.handle_key(key(KeyCode::Esc)).is_none());
        assert!(!picker.editing_input);
        assert_eq!(picker.input_buffer, "example");
        assert!(matches!(
            picker.handle_key(key(KeyCode::Esc)),
            Some(ChoicePickerAction::Cancel)
        ));
    }

    #[test]
    fn secret_input_is_masked_until_tab() {
        let mut picker = ChoicePicker::new(
            "API key".into(),
            vec![ChoiceOption {
                label: "Key".into(),
                accepts_input: true,
            }],
        )
        .secret();
        picker.handle_event(Event::Paste("sk-123".into()));
        let shown = |p: &ChoicePicker| p.lines().iter().map(|l| l.to_string()).collect::<String>();
        assert!(shown(&picker).contains("******_"));
        assert!(!shown(&picker).contains("sk-123"));
        picker.handle_key(key(KeyCode::Tab));
        assert!(shown(&picker).contains("sk-123_"));
        assert_eq!(picker.respond().input, "sk-123");
    }

    #[test]
    fn paste_filters_searchable_choices() {
        let mut picker =
            ChoicePicker::new("Models".into(), opts(&["apple", "banana"])).searchable(true);
        assert!(picker.handle_event(Event::Paste("ban".into())).is_none());
        assert_eq!(picker.filtered, vec![1]);
        assert_eq!(picker.respond().label, "banana");
        assert!(picker.respond().input.is_empty());
    }

    #[test]
    fn tabs_filter_to_active_members() {
        // options: a b c d ; tab0 = {0,2}, tab1 = {0,1,2,3}
        let p = ChoicePicker::new("t".into(), opts(&["a", "b", "c", "d"])).with_tabs(vec![
            ("even".into(), vec![0, 2]),
            ("all".into(), vec![0, 1, 2, 3]),
        ]);
        assert_eq!(p.active_tab(), 0);
        assert_eq!(p.filtered, vec![0, 2]);
    }

    #[test]
    fn tab_key_cycles_and_wraps() {
        let mut p = ChoicePicker::new("t".into(), opts(&["a", "b", "c"]))
            .with_tabs(vec![("x".into(), vec![0]), ("y".into(), vec![1, 2])]);
        assert!(p.handle_key(key(KeyCode::Tab)).is_none());
        assert_eq!(p.active_tab(), 1);
        assert_eq!(p.filtered, vec![1, 2]);
        // wrap forward back to 0
        assert!(p.handle_key(key(KeyCode::Tab)).is_none());
        assert_eq!(p.active_tab(), 0);
        // back-tab wraps to last
        assert!(p.handle_key(key(KeyCode::BackTab)).is_none());
        assert_eq!(p.active_tab(), 1);
    }

    #[test]
    fn query_intersects_active_tab() {
        let mut p = ChoicePicker::new("t".into(), opts(&["apple", "apricot", "banana"]))
            .with_tabs(vec![("all".into(), vec![0, 1, 2])])
            .searchable(true);
        // type "ap" -> apple, apricot
        p.handle_key(key(KeyCode::Char('a')));
        p.handle_key(key(KeyCode::Char('p')));
        assert_eq!(p.filtered, vec![0, 1]);
    }

    #[test]
    fn remove_keeps_tab_members_valid() {
        let mut p = ChoicePicker::new("t".into(), opts(&["a", "b", "c"]))
            .with_tabs(vec![("all".into(), vec![0, 1, 2])]);
        // remove option index 1 ("b"); members should become {0,1} pointing at a,c
        p.remove(1);
        assert_eq!(p.options.len(), 2);
        assert_eq!(p.tabs[0].members, vec![0, 1]);
        assert_eq!(p.filtered, vec![0, 1]);
    }

    #[test]
    fn a_whole_preview_says_what_is_not_shown_and_scrolls_to_it() {
        let options = ["yes", "no"].map(|label| ChoiceOption {
            label: label.into(),
            accepts_input: false,
        });
        let command: String = (0..40).map(|n| format!("  step {n}\n")).collect();
        let mut p = ChoicePicker::new("t".into(), options.into())
            .with_previews(vec![command; 2])
            .whole_previews();
        let text = |p: &ChoicePicker| {
            let lines = p.lines_for_size(60, 20);
            assert!(lines.len() <= 20);
            let text: Vec<String> = lines.iter().map(|line| line.to_string()).collect();
            // The options and the hint are always there.
            assert!(text.iter().any(|line| line.contains("no")), "{text:?}");
            assert!(text.last().unwrap().contains("Enter"), "{text:?}");
            text.join("\n")
        };
        assert!(text(&p).contains("[rows 1-10 of 40"), "{}", text(&p));
        let mut seen = text(&p);
        for _ in 0..5 {
            p.scroll_preview(true, 60, 20);
            seen.push_str(&text(&p));
        }
        for n in 0..40 {
            assert!(seen.contains(&format!("    step {n}\n")), "step {n}");
        }
        assert!(text(&p).contains("[rows 31-40 of 40"));
        p.scroll_preview(false, 60, 20);
        assert!(text(&p).contains("[rows 21-30 of 40"));
        // A long line is not cut either.
        p.set_previews(vec![format!("{}end", "x".repeat(500)); 2]);
        assert!(text(&p).contains("end"));
    }
}

#[allow(clippy::items_after_test_module)]
fn fit_text(text: &str, width: usize) -> String {
    let mut used = 0;
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .take_while(|ch| {
            used += ch.width().unwrap_or(0);
            used <= width
        })
        .collect()
}

/// `text` in rows of at most `width`, with its blank lines and indentation.
#[allow(clippy::items_after_test_module)]
fn wrap_all(text: &str, width: usize) -> Vec<String> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let mut row = String::new();
        for c in line.chars().map(|c| if c.is_control() { ' ' } else { c }) {
            if row.width() + c.width().unwrap_or(0) > width.max(1) {
                rows.push(std::mem::take(&mut row));
            }
            row.push(c);
        }
        rows.push(row);
    }
    rows
}

#[allow(clippy::items_after_test_module)]
fn wrap_preview(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return Vec::new();
    }
    let mut lines = Vec::new();
    for source in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut remaining = source;
        while !remaining.is_empty() && lines.len() < 6 {
            let chunk = fit_text(remaining, width);
            if chunk.is_empty() {
                break;
            }
            // Control characters are replaced with ASCII spaces by fit_text.
            let consumed = remaining
                .char_indices()
                .nth(chunk.chars().count())
                .map_or(remaining.len(), |(offset, _)| offset);
            lines.push(chunk);
            remaining = &remaining[consumed..];
        }
        if lines.len() == 6 {
            break;
        }
    }
    lines
}
