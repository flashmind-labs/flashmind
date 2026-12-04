//! Older history read on demand, so the transcript holds only a tail.

use std::io;
use std::sync::Arc;

use flashmind_types::AgentEvent;
use ratatui::text::{Line, Span};

use super::Repl;
use super::transcript_view::prompt_lines;
use crate::styles::{S_AGENT, S_DIM};
use crate::transcript::TranscriptLayout;

/// Lines the transcript may hold before its oldest turns are dropped.
pub(super) const TRANSCRIPT_MAX_LINES: usize = 2000;

/// Lines left after dropping.
pub(super) const TRANSCRIPT_KEEP_LINES: usize = 1500;

/// What shows one entry of older history.
pub enum HistoryEvent {
    User(String),
    Skill { name: String, body: String },
    Agent(AgentEvent),
}

/// One page of older history.
pub struct HistoryPage {
    /// Oldest event first.
    pub events: Vec<HistoryEvent>,
    /// Where the page before this one ends, or `None` at the start.
    pub older: Option<u64>,
}

/// Where older history comes from. Positions are the source's own: the
/// transcript starts at one and a page ends where the next older one begins.
pub trait HistorySource: Send + Sync {
    /// The page of history that ends at `before`.
    fn older(&self, before: u64) -> Result<HistoryPage, String>;
}

impl Repl<'_> {
    /// Use `source` for what is older than the transcript, which now starts
    /// where `older` is, or at the start of the history if that is `None`.
    pub fn set_history_source(&mut self, source: Arc<dyn HistorySource>, older: Option<u64>) {
        self.history_source = Some(source);
        self.history_before = older;
        self.older_wanted = false;
        self.prompt_marks.clear();
    }

    /// Note that the latest prompt in the transcript is saved from `offset`
    /// of the source on, so history can be read from there again after
    /// the transcript drops it.
    pub fn mark_prompt_offset(&mut self, offset: u64) {
        let last = self
            .tui
            .with_lines(|lines| prompt_lines(lines).last())
            .ok()
            .flatten();
        if let Some(line) = last {
            self.prompt_marks.retain(|(at, _)| *at < line);
            self.prompt_marks.push((line, offset));
        }
    }

    /// Whether there may be history older than the transcript.
    pub(super) fn can_load_older(&self) -> bool {
        self.history_source.is_some() && self.history_before.is_some()
    }

    /// Show a skill's instructions under the message that ran it.
    pub fn show_skill(&mut self, name: &str, body: &str) -> io::Result<()> {
        let mut lines = vec![
            Line::default(),
            Line::from(Span::styled(format!("  Skill: /{name}"), S_AGENT)),
        ];
        lines.extend(
            body.lines()
                .map(|line| Line::from(Span::styled(format!("  {line}"), S_DIM))),
        );
        lines.push(Line::default());
        self.print_lines(&lines)
    }

    /// Drop the oldest turns once the transcript is over its budget. A turn
    /// goes whole, never the latest one, and not while it is on screen.
    pub(super) fn trim_transcript(&mut self) -> io::Result<()> {
        let (len, prompts) = self
            .tui
            .with_lines(|lines| (lines.len(), prompt_lines(lines).collect::<Vec<_>>()))?;
        if len <= TRANSCRIPT_MAX_LINES {
            return Ok(());
        }
        // A turn can go once a later one has begun, and its prompt is saved
        // so it can be read again. Without a source nothing is read again
        // and any turn can go.
        let last = prompts.last().copied().unwrap_or(0);
        let older: Vec<(usize, Option<u64>)> = if self.history_source.is_some() {
            self.prompt_marks
                .iter()
                .filter(|(line, _)| *line < last)
                .map(|&(line, offset)| (line, Some(offset)))
                .collect()
        } else {
            prompts
                .iter()
                .filter(|&&line| line < last)
                .map(|&line| (line, None))
                .collect()
        };
        let Some(&(cut, offset)) = older
            .iter()
            .find(|(start, _)| len - start <= TRANSCRIPT_KEEP_LINES)
            .or_else(|| older.last())
        else {
            return Ok(());
        };
        let rows = self.transcript_layout.entry_row(cut);
        let visible = usize::from(self.transcript_area.height);
        if !self.transcript_scroll.following && self.transcript_scroll.top < rows + visible {
            // Someone is reading that part.
            return Ok(());
        }
        self.tui.drop_front(cut)?;
        self.transcript_layout.invalidate();
        self.shift_up(cut, rows);
        // What was dropped is read from the source again if it is scrolled to.
        if offset.is_some() {
            self.history_before = offset;
        }
        self.prompt_marks.retain(|(line, _)| *line >= cut);
        for (line, _) in &mut self.prompt_marks {
            *line -= cut;
        }

        Ok(())
    }

    /// Move what points into the transcript after `lines` lines, or `rows`
    /// rows, went from its front.
    fn shift_up(&mut self, lines: usize, rows: usize) {
        self.transcript_scroll.top = self.transcript_scroll.top.saturating_sub(rows);
        self.pending_scroll_top = self.pending_scroll_top.map(|top| top.saturating_sub(rows));
        self.search_match = self.search_match.and_then(|index| index.checked_sub(lines));
        self.history_len_when_scrolled = self
            .history_len_when_scrolled
            .map(|len| len.saturating_sub(lines));
        self.selection = None;
        self.copy_pending = false;
    }

    /// Move what points into the transcript after `lines` lines, or `rows`
    /// rows, came to its front.
    fn shift_down(&mut self, lines: usize, rows: usize) {
        self.transcript_scroll.top += rows;
        self.pending_scroll_top = self.pending_scroll_top.map(|top| top + rows);
        self.search_match = self.search_match.map(|index| index + lines);
        self.history_len_when_scrolled = self.history_len_when_scrolled.map(|len| len + lines);
        self.selection = None;
        self.copy_pending = false;
    }

    /// Read the next older page and put it in front of the transcript.
    pub(super) fn load_older(&mut self) -> io::Result<()> {
        let Some(source) = self.history_source.clone() else {
            return Ok(());
        };
        let Some(before) = self.history_before else {
            return Ok(());
        };
        let page = match source.older(before) {
            Ok(page) => page,
            Err(error) => {
                self.history_before = None;
                self.toast = Some((format!("Could not read older history: {error}"), self.tick));
                return Ok(());
            }
        };
        self.history_before = page.older;
        let events = page.events;
        // The page goes through the usual calls, beside a turn that may be
        // running: it gets its own renderer and its own transcript.
        let blank = self.renderer.blank_copy();
        let running = std::mem::replace(&mut self.renderer, blank);
        self.tui.begin_prepend()?;
        let shown = self.show_history(events);
        let added = self.tui.finish_prepend();
        self.renderer = running;
        shown?;
        let added = added?;
        let width = self.transcript_layout.width().max(1);
        let rows = self.tui.with_lines(|lines| {
            let mut layout = TranscriptLayout::default();
            layout.measure(&lines[..added], width);
            layout.rows()
        })?;
        self.transcript_layout.invalidate();
        self.shift_down(added, rows);
        for (line, _) in &mut self.prompt_marks {
            *line += added;
        }

        Ok(())
    }

    /// Show history events at the end of the transcript, as a resumed
    /// session does.
    pub fn show_history(&mut self, events: Vec<HistoryEvent>) -> io::Result<()> {
        for event in events {
            match event {
                HistoryEvent::User(text) => self.replay_user_input(&text)?,
                HistoryEvent::Skill { name, body } => self.show_skill(&name, &body)?,
                HistoryEvent::Agent(event) => self.replay_event(&event)?,
            }
        }
        self.replay_finish_turn()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;
    use crate::widgets::repl::ReplConfig;

    fn config() -> ReplConfig {
        ReplConfig {
            prompt: ">".into(),
            ..ReplConfig::default()
        }
    }

    fn turn(repl: &mut Repl<'_>, number: usize) {
        repl.replay_user_input(&format!("question {number}"))
            .unwrap();
        for event in [
            AgentEvent::ToolStart {
                id: format!("call {number}"),
                name: "exec".into(),
                humanized: "example".into(),
            },
            AgentEvent::ToolResult {
                id: format!("call {number}"),
                name: "exec".into(),
                output: "line one\nline two\nline three\n".into(),
                success: true,
                elapsed_ms: 1,
                sources: Vec::new(),
            },
            AgentEvent::TextDelta(format!("answer {number}\n")),
        ] {
            repl.replay_event(&event).unwrap();
        }
        repl.replay_finish_turn().unwrap();
    }

    fn draw(repl: &mut Repl<'_>, terminal: &mut Terminal<TestBackend>) {
        let history = repl.tui.transcript_lines();
        terminal
            .draw(|frame| repl.render_input_frame(frame, &history))
            .unwrap();
    }

    #[test]
    fn ten_thousand_turns_stay_under_the_transcript_budget() {
        let mut repl = Repl::new(config());
        let source = Arc::new(Pages {
            pages: Mutex::new(Vec::new()),
            asked: Mutex::new(Vec::new()),
        });
        repl.set_history_source(source, None);
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let mut most_lines = 0;
        for number in 0..10_000 {
            turn(&mut repl, number);
            repl.mark_prompt_offset(number as u64);
            if number % 50 == 0 {
                draw(&mut repl, &mut terminal);
            }
            repl.trim_transcript().unwrap();
            most_lines = most_lines.max(repl.tui.transcript_lines().len());
        }
        draw(&mut repl, &mut terminal);
        repl.trim_transcript().unwrap();

        let lines = repl.tui.transcript_lines();
        assert!(most_lines <= TRANSCRIPT_MAX_LINES + 100, "{most_lines}");
        assert!(lines.len() <= TRANSCRIPT_MAX_LINES);
        assert!(repl.tui.fold_count() <= TRANSCRIPT_MAX_LINES / 3);
        assert!(
            lines
                .iter()
                .any(|line| line.to_string().contains("answer 9999"))
        );
        assert!(
            !lines
                .iter()
                .any(|line| line.to_string().contains("answer 0\n"))
        );
        // What was dropped can be read again from where it started.
        assert!(repl.history_before.is_some_and(|offset| offset > 9_000));
    }

    struct Pages {
        pages: Mutex<Vec<Vec<usize>>>,
        asked: Mutex<Vec<u64>>,
    }

    impl HistorySource for Pages {
        fn older(&self, before: u64) -> Result<HistoryPage, String> {
            self.asked.lock().unwrap().push(before);
            let turns = self.pages.lock().unwrap().pop().unwrap_or_default();
            let older = (!self.pages.lock().unwrap().is_empty()).then_some(before - 1);
            Ok(HistoryPage {
                events: turns
                    .into_iter()
                    .flat_map(|n| {
                        [
                            HistoryEvent::User(format!("question {n}")),
                            HistoryEvent::Agent(AgentEvent::TextDelta(format!("answer {n}\n"))),
                        ]
                    })
                    .collect(),
                older,
            })
        }
    }

    #[test]
    fn scrolling_to_the_first_row_reads_an_older_page_and_keeps_the_view_in_place() {
        let mut repl = Repl::new(config());
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        let source = Arc::new(Pages {
            pages: Mutex::new(vec![vec![0, 1, 2], vec![3, 4, 5]]),
            asked: Mutex::new(Vec::new()),
        });
        repl.set_history_source(source.clone(), Some(100));
        for number in 6..16 {
            turn(&mut repl, number);
        }
        draw(&mut repl, &mut terminal);
        let before = repl.tui.transcript_lines().len();

        // Scroll up to the first row.
        repl.transcript_scroll.jump_to(0);
        repl.older_wanted = true;
        repl.load_older().unwrap();
        repl.older_wanted = false;
        draw(&mut repl, &mut terminal);

        let lines = repl.tui.transcript_lines();
        assert!(lines.len() > before);
        assert_eq!(*source.asked.lock().unwrap(), [100]);
        assert!(
            lines
                .iter()
                .any(|line| line.to_string().contains("answer 5"))
        );
        assert!(
            repl.transcript_scroll.top > 0,
            "the view moved with its content"
        );
        assert_eq!(repl.history_before, Some(99));

        repl.load_older().unwrap();
        assert_eq!(*source.asked.lock().unwrap(), [100, 99]);
        assert_eq!(repl.history_before, None);
        assert!(!repl.can_load_older());
        let order: Vec<String> = repl
            .tui
            .transcript_lines()
            .iter()
            .map(|line| line.to_string().trim().to_owned())
            .filter(|line| line.contains("question"))
            .collect();
        assert_eq!(order.first().map(String::as_str), Some("question 0"));
        assert_eq!(order.last().map(String::as_str), Some("question 15"));
    }
    #[test]
    fn a_view_without_a_source_trims_its_oldest_turns() {
        let mut repl = Repl::new(config());
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        for number in 0..3_000 {
            turn(&mut repl, number);
            if number % 50 == 0 {
                draw(&mut repl, &mut terminal);
            }
            repl.trim_transcript().unwrap();
        }
        let lines = repl.tui.transcript_lines();
        assert!(lines.len() <= TRANSCRIPT_MAX_LINES);
        assert!(
            lines
                .iter()
                .any(|line| line.to_string().contains("answer 2999"))
        );
        assert!(repl.history_before.is_none());
    }
}
