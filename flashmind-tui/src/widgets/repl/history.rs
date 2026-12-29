//! Older history read on demand, so the transcript holds only a tail.

use std::io;
use std::ops::Range;
use std::sync::{Arc, mpsc};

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

/// A turn run of history between two positions of the source.
pub struct GapPage {
    /// Oldest event first.
    pub events: Vec<HistoryEvent>,
    /// Where what is still missing begins, or `None` if the span is shown.
    pub rest: Option<u64>,
}

/// Where older history comes from. Positions are the source's own: the
/// transcript starts at one and a page ends where the next older one begins.
pub trait HistorySource: Send + Sync {
    /// The page of history that ends at `before`.
    fn older(&self, before: u64) -> Result<HistoryPage, String>;

    /// The start of the history from `start` up to `end`.
    fn span(&self, start: u64, end: u64) -> Result<GapPage, String>;
}

/// A prompt, or a gap row, of the transcript and where the source has it.
#[derive(Clone, Copy)]
pub(super) struct Mark {
    pub line: usize,
    pub offset: u64,
    /// For a gap row, where the history it stands for ends.
    pub gap_end: Option<u64>,
}

/// What a thread read, so drawing never waits for the file, and the bounds
/// it was asked for.
pub(super) enum Loaded {
    Older {
        before: u64,
        page: Result<HistoryPage, String>,
    },
    Gap {
        start: u64,
        end: u64,
        page: Result<GapPage, String>,
    },
}

fn gap_row() -> Line<'static> {
    Line::from(Span::styled(
        "  ... earlier turns are not loaded, scroll down to load them ...",
        S_DIM,
    ))
}

/// Screens of rows around the viewport that stay loaded.
const NEAR_SCREENS: usize = 2;

impl Repl<'_> {
    /// Use `source` for what is older than the transcript, which now starts
    /// where `older` is, or at the start of the history if that is `None`.
    pub fn set_history_source(&mut self, source: Arc<dyn HistorySource>, older: Option<u64>) {
        self.history_source = Some(source);
        self.history_job = None;
        self.history_before = older;
        self.older_wanted = false;
        self.prompt_marks.clear();
        self.prompt_marks.extend(older.map(|offset| Mark {
            line: 0,
            offset,
            gap_end: None,
        }));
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
            self.prompt_marks.retain(|mark| mark.line < line);
            self.prompt_marks.push(Mark {
                line,
                offset,
                gap_end: None,
            });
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

    /// Keep the transcript within its budget. The oldest turns are dropped,
    /// and when someone is reading them, the turns far below the screen
    /// become a gap row instead. A turn goes whole, never the latest one.
    pub(super) fn trim_transcript(&mut self) -> io::Result<()> {
        let (len, prompts) = self
            .tui
            .with_lines(|lines| (lines.len(), prompt_lines(lines).collect::<Vec<_>>()))?;
        // Rows are known after a draw; until then positions are guesses.
        if len <= TRANSCRIPT_MAX_LINES || self.transcript_layout.rows() == 0 {
            return Ok(());
        }
        // A turn can go once a later one has begun, and its prompt is saved
        // so it can be read again. Without a source nothing is read again
        // and any turn can go.
        let last = prompts.last().copied().unwrap_or(0);
        let older: Vec<(usize, Option<u64>)> = if self.history_source.is_some() {
            self.prompt_marks
                .iter()
                .filter(|mark| mark.line < last && mark.gap_end.is_none())
                .map(|mark| (mark.line, Some(mark.offset)))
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
            return self.collapse_far_turns(last);
        }
        self.tui.drop_front(cut)?;
        self.transcript_layout.invalidate();
        self.shift_up(cut, rows);
        // What was dropped is read from the source again if it is scrolled to.
        if offset.is_some() {
            self.history_before = offset;
        }
        self.prompt_marks.retain(|mark| mark.line >= cut);
        for mark in &mut self.prompt_marks {
            mark.line -= cut;
        }

        Ok(())
    }

    /// Turn the saved turns far below the screen, up to the latest one, into
    /// one gap row.
    fn collapse_far_turns(&mut self, last: usize) -> io::Result<()> {
        let visible = usize::from(self.transcript_area.height);
        let limit = self.transcript_scroll.top + (NEAR_SCREENS + 2) * visible;
        let Some(end) = self
            .prompt_marks
            .iter()
            .find(|mark| mark.line == last && mark.gap_end.is_none())
            .map(|mark| mark.offset)
        else {
            return Ok(());
        };
        let Some(first) = self
            .prompt_marks
            .iter()
            .find(|mark| mark.line < last && self.transcript_layout.entry_row(mark.line) >= limit)
            .copied()
        else {
            return Ok(());
        };
        if last - first.line < 2 {
            return Ok(());
        }
        self.tui.collapse(first.line, last, gap_row())?;
        let removed = last - first.line - 1;
        self.transcript_layout.invalidate();
        // A match below the gap moves up with the lines; one in it is gone.
        self.search_match = self.search_match.and_then(|index| {
            if index < first.line {
                Some(index)
            } else if index >= last {
                Some(index - removed)
            } else {
                None
            }
        });
        self.history_len_when_scrolled = self
            .history_len_when_scrolled
            .map(|len| len.saturating_sub(removed));
        self.selection = None;
        self.copy_pending = false;
        self.prompt_marks
            .retain(|mark| mark.line < first.line || mark.line >= last);
        for mark in &mut self.prompt_marks {
            if mark.line >= last {
                mark.line -= removed;
            }
        }
        let at = self
            .prompt_marks
            .partition_point(|mark| mark.line < first.line);
        self.prompt_marks.insert(
            at,
            Mark {
                line: first.line,
                offset: first.offset,
                gap_end: Some(end),
            },
        );

        Ok(())
    }

    /// Start reading the part of a gap row the screen is about to reach.
    pub(super) fn request_near_gap(&mut self) {
        let Some(source) = self.history_source.clone() else {
            return;
        };
        if self.history_job.is_some() || self.transcript_layout.rows() == 0 {
            return;
        }
        let visible = usize::from(self.transcript_area.height);
        let limit = self.transcript_scroll.top + (NEAR_SCREENS + 1) * visible;
        let Some(gap) = self.prompt_marks.iter().find(|mark| {
            mark.gap_end.is_some() && self.transcript_layout.entry_row(mark.line) < limit
        }) else {
            return;
        };
        let (start, end) = (gap.offset, gap.gap_end.unwrap_or(gap.offset));
        self.start_read(move || Loaded::Gap {
            start,
            end,
            page: source.span(start, end),
        });
    }

    /// Put the part of a gap row that was read in its place.
    fn insert_gap(&mut self, start: u64, end: u64, page: GapPage) -> io::Result<()> {
        let Some(index) = self
            .prompt_marks
            .iter()
            .position(|mark| mark.offset == start && mark.gap_end == Some(end))
        else {
            // The gap went while it was read.
            return Ok(());
        };
        let gap = self.prompt_marks[index];
        let rest = page.rest.map(|offset| Mark {
            line: 0,
            offset,
            gap_end: Some(end),
        });
        let trailing = rest.map(|_| gap_row());
        let row = self.transcript_layout.entry_row(gap.line);
        let old_rows = self
            .transcript_layout
            .entry_row(gap.line + 1)
            .saturating_sub(row);
        let measured = self.transcript_layout.rows() > 0;
        let added = self.render_at(page.events, gap.line, 1, trailing.clone())?;
        // The gap row is replaced; what follows moves by the difference.
        let shown = added - usize::from(trailing.is_some());
        self.prompt_marks.remove(index);
        for mark in &mut self.prompt_marks[index..] {
            mark.line = mark.line + added - 1;
        }
        let mut put = vec![Mark {
            line: gap.line,
            offset: gap.offset,
            gap_end: None,
        }];
        if let Some(mut rest) = rest {
            rest.line = gap.line + shown;
            put.push(rest);
        }
        for (n, mark) in put.into_iter().enumerate() {
            self.prompt_marks.insert(index + n, mark);
        }
        self.search_match = self
            .search_match
            .map(|at| if at > gap.line { at + added - 1 } else { at });
        self.history_len_when_scrolled = self.history_len_when_scrolled.map(|len| len + added - 1);
        self.selection = None;
        self.copy_pending = false;
        // A gap above the screen grows what is above the view, which moves
        // down with it.
        if measured && row + old_rows <= self.transcript_scroll.top {
            let rows = self.rows_of(gap.line..gap.line + added)?;
            self.transcript_scroll.top =
                (self.transcript_scroll.top + rows).saturating_sub(old_rows);
            self.pending_scroll_top = self
                .pending_scroll_top
                .map(|top| (top + rows).saturating_sub(old_rows));
        }
        self.transcript_layout.invalidate();

        Ok(())
    }

    /// Rows the given transcript lines take at the width last drawn.
    fn rows_of(&self, lines: Range<usize>) -> io::Result<usize> {
        let width = self.transcript_layout.width().max(1);
        self.tui.with_lines(|all| {
            let mut layout = TranscriptLayout::default();
            layout.measure(&all[lines], width);
            layout.rows()
        })
    }

    /// Render history events into the transcript in place of `remove` lines
    /// from line `at`, followed by `trailing`. Returns how many lines went in.
    fn render_at(
        &mut self,
        events: Vec<HistoryEvent>,
        at: usize,
        remove: usize,
        trailing: Option<Line<'static>>,
    ) -> io::Result<usize> {
        // The events go through the usual calls, beside a turn that may be
        // running: they get their own renderer and their own transcript.
        let blank = self.renderer.blank_copy();
        let running = std::mem::replace(&mut self.renderer, blank);
        self.tui.begin_prepend()?;
        let shown = self.show_history(events);
        let added = self.tui.finish_splice(at, remove, trailing);
        self.renderer = running;
        shown?;
        added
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

    #[cfg(test)]
    pub(super) fn load_older(&mut self) -> io::Result<()> {
        self.request_older();
        self.collect_history(true).map(drop)
    }

    #[cfg(test)]
    pub(super) fn fill_near_gaps(&mut self) -> io::Result<()> {
        self.request_near_gap();
        self.collect_history(true).map(drop)
    }

    /// Start the read that something asked for. The request stays until a
    /// read starts: another may be running.
    pub(super) fn start_wanted_page(&mut self) {
        // With nothing older to read the request is moot.
        if !self.can_load_older() || (self.older_wanted && self.request_older()) {
            self.older_wanted = false;
        }
    }

    /// Start reading the next older page. Returns whether a read started.
    pub(super) fn request_older(&mut self) -> bool {
        let Some(source) = self.history_source.clone() else {
            return false;
        };
        let Some(before) = self.history_before else {
            return false;
        };
        if self.history_job.is_some() {
            return false;
        }
        self.start_read(move || Loaded::Older {
            before,
            page: source.older(before),
        });
        true
    }

    fn start_read(&mut self, read: impl FnOnce() -> Loaded + Send + 'static) {
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(read());
        });
        self.history_job = Some(receiver);
    }

    /// Take in what the reading thread has sent, if it has. With `wait` the
    /// thread is waited for. Returns whether the transcript changed.
    pub(super) fn collect_history(&mut self, wait: bool) -> io::Result<bool> {
        let Some(job) = self.history_job.take() else {
            return Ok(false);
        };
        let loaded = if wait {
            job.recv().map_err(|_| mpsc::TryRecvError::Disconnected)
        } else {
            job.try_recv()
        };
        let loaded = match loaded {
            Ok(loaded) => loaded,
            Err(mpsc::TryRecvError::Empty) => {
                self.history_job = Some(job);
                return Ok(false);
            }
            Err(mpsc::TryRecvError::Disconnected) => return Ok(false),
        };
        match loaded {
            Loaded::Older { before, page } => {
                // The transcript may have dropped its front meanwhile.
                if self.history_before != Some(before) {
                    return Ok(false);
                }
                match page {
                    Ok(page) => self.insert_older(page)?,
                    Err(error) => {
                        self.history_before = None;
                        self.show_toast(format!("Could not read older history: {error}"));
                    }
                }
            }
            Loaded::Gap { start, end, page } => match page {
                Ok(page) => self.insert_gap(start, end, page)?,
                Err(error) => {
                    self.prompt_marks
                        .retain(|mark| !(mark.offset == start && mark.gap_end == Some(end)));
                    self.show_toast(format!("Could not read history: {error}"));
                }
            },
        }

        Ok(true)
    }

    /// Whether the transcript changed because a page arrived, for the tick
    /// that redraws. A failure shows as a toast.
    pub(super) fn poll_history(&mut self) -> bool {
        match self.collect_history(false) {
            Ok(changed) => changed,
            Err(error) => {
                self.show_toast(format!("History failed: {error}"));
                true
            }
        }
    }

    /// Put a page that was read in front of the transcript.
    fn insert_older(&mut self, page: HistoryPage) -> io::Result<()> {
        self.history_before = page.older;
        let added = self.render_at(page.events, 0, 0, None)?;
        let rows = self.rows_of(0..added)?;
        self.transcript_layout.invalidate();
        self.shift_down(added, rows);
        for mark in &mut self.prompt_marks {
            mark.line += added;
        }
        if let Some(offset) = page.older {
            self.prompt_marks.insert(
                0,
                Mark {
                    line: 0,
                    offset,
                    gap_end: None,
                },
            );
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
                arguments: Default::default(),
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

    #[cfg(feature = "markdown")]
    #[test]
    fn restored_rules_and_tables_fit_the_transcript() {
        use crate::transcript::layout_line;
        use crate::widgets::repl::render::chat_area;
        use ratatui::layout::Rect;

        let cell = "wide ".repeat(30);
        let reply = format!("Above\n\n---\n\n| a | b |\n|---|---|\n| {cell} | {cell} |\n\nEnd\n");
        for width in [40, 60, 80, 100, 120, 200] {
            let mut repl = Repl::new(config());
            // As the command line starts, before the first draw.
            repl.set_renderer_width(width.into());
            repl.show_history(vec![
                HistoryEvent::Agent(AgentEvent::TextDelta(reply.clone())),
                HistoryEvent::Agent(AgentEvent::Done(String::new())),
            ])
            .unwrap();
            let body = chat_area(Rect::new(0, 0, width, 24)).width - 1;
            for line in repl.tui.transcript_lines() {
                let rows = layout_line(&line, body).len();
                assert_eq!(rows, 1, "at {width}: {line}");
            }
        }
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

        fn span(&self, _: u64, _: u64) -> Result<GapPage, String> {
            Ok(GapPage {
                events: Vec::new(),
                rest: None,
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
    /// Turns 0..total, each a question and an answer, read in pages of 30.
    struct Turns {
        total: u64,
    }

    impl Turns {
        const PAGE: u64 = 30;

        fn events(from: u64, to: u64) -> Vec<HistoryEvent> {
            (from..to)
                .flat_map(|n| {
                    [
                        HistoryEvent::User(format!("question {n}")),
                        HistoryEvent::Agent(AgentEvent::TextDelta(format!("answer {n}\n"))),
                    ]
                })
                .collect()
        }
    }

    impl HistorySource for Turns {
        fn older(&self, before: u64) -> Result<HistoryPage, String> {
            let start = before.saturating_sub(Self::PAGE);
            Ok(HistoryPage {
                events: Self::events(start, before.min(self.total)),
                older: (start > 0).then_some(start),
            })
        }

        fn span(&self, start: u64, end: u64) -> Result<GapPage, String> {
            let to = (start + Self::PAGE).min(end);
            Ok(GapPage {
                events: Self::events(start, to),
                rest: (to < end).then_some(to),
            })
        }
    }

    fn numbers(repl: &Repl<'_>, word: &str) -> Vec<u64> {
        repl.tui
            .transcript_lines()
            .iter()
            .filter_map(|line| {
                line.to_string()
                    .trim()
                    .trim_start_matches('\u{25cf}')
                    .trim()
                    .strip_prefix(word)
                    .and_then(|rest| rest.trim().parse().ok())
            })
            .collect()
    }

    #[test]
    fn paging_back_through_ten_thousand_turns_stays_bounded_and_scrolling_down_restores_them() {
        let total = 10_000;
        let mut repl = Repl::new(config());
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        repl.set_history_source(Arc::new(Turns { total }), Some(total - Turns::PAGE));
        repl.show_history(Turns::events(total - Turns::PAGE, total))
            .unwrap();
        turn(&mut repl, total as usize);
        repl.mark_prompt_offset(total);
        draw(&mut repl, &mut terminal);

        // Read back to the very first turn, always from the top of the screen.
        let mut most = 0;
        while repl.can_load_older() {
            repl.transcript_scroll.jump_to(0);
            repl.load_older().unwrap();
            draw(&mut repl, &mut terminal);
            repl.trim_transcript().unwrap();
            draw(&mut repl, &mut terminal);
            most = most.max(repl.tui.transcript_lines().len());
        }
        assert!(most <= TRANSCRIPT_MAX_LINES, "{most}");
        assert!(repl.tui.fold_count() <= TRANSCRIPT_MAX_LINES);
        assert_eq!(numbers(&repl, "question").first(), Some(&0));
        assert!(repl.prompt_marks.iter().any(|mark| mark.gap_end.is_some()));

        // Read forward again, a little at a time.
        for _ in 0..20_000 {
            let gaps = repl.prompt_marks.iter().any(|mark| mark.gap_end.is_some());
            if !gaps && repl.transcript_scroll.top >= repl.transcript_scroll.max {
                break;
            }
            let top = repl.transcript_scroll.top + 60;
            repl.transcript_scroll.jump_to(top);
            repl.fill_near_gaps().unwrap();
            draw(&mut repl, &mut terminal);
            repl.trim_transcript().unwrap();
            draw(&mut repl, &mut terminal);
            assert!(repl.tui.transcript_lines().len() <= TRANSCRIPT_MAX_LINES + 400);
        }

        let questions = numbers(&repl, "question");
        let answers = numbers(&repl, "answer");
        assert_eq!(questions.last(), Some(&total));
        assert!(questions.windows(2).all(|pair| pair[1] == pair[0] + 1));
        assert_eq!(answers, questions);
    }
    /// Waits for a signal before it answers.
    struct Gated {
        gate: Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl HistorySource for Gated {
        fn older(&self, _: u64) -> Result<HistoryPage, String> {
            self.gate.lock().unwrap().recv().unwrap();
            Ok(HistoryPage {
                events: Turns::events(0, 2),
                older: None,
            })
        }

        fn span(&self, _: u64, _: u64) -> Result<GapPage, String> {
            unreachable!()
        }
    }

    #[test]
    fn a_page_is_read_beside_the_screen_and_taken_in_when_it_arrives() {
        let mut repl = Repl::new(config());
        let (open, gate) = std::sync::mpsc::channel();
        repl.set_history_source(
            Arc::new(Gated {
                gate: Mutex::new(gate),
            }),
            Some(10),
        );
        turn(&mut repl, 5);
        let before = repl.tui.transcript_lines().len();

        repl.request_older();
        // The source is still reading: nothing waits for it.
        assert!(!repl.collect_history(false).unwrap());
        assert_eq!(repl.tui.transcript_lines().len(), before);
        // A second request while one runs is ignored.
        repl.request_older();

        open.send(()).unwrap();
        assert!(repl.collect_history(true).unwrap());
        assert!(repl.tui.transcript_lines().len() > before);
        assert!(!repl.can_load_older());
    }

    #[test]
    fn filling_a_gap_above_the_screen_keeps_the_view_in_place() {
        let mut repl = Repl::new(config());
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        repl.set_history_source(Arc::new(Turns { total: 100 }), None);
        let mut lines: Vec<Line<'static>> =
            (0..60).map(|n| Line::from(format!("above {n}"))).collect();
        lines.push(gap_row());
        lines.extend((0..200).map(|n| Line::from(format!("below {n}"))));
        repl.tui.append_lines(&lines).unwrap();
        repl.prompt_marks.push(Mark {
            line: 60,
            offset: 10,
            gap_end: Some(40),
        });
        draw(&mut repl, &mut terminal);
        repl.transcript_scroll.jump_to(150);
        draw(&mut repl, &mut terminal);
        let top_line = |repl: &Repl<'_>| {
            let window = repl.transcript_layout.window(repl.transcript_scroll.top, 1);
            repl.tui.transcript_lines()[window.entries.start].to_string()
        };
        let before = top_line(&repl);
        assert!(before.starts_with("below"));

        // The gap is far above, but a read of it is due when asked for.
        let gap = repl.prompt_marks[0];
        repl.insert_gap(10, 40, Turns { total: 100 }.span(gap.offset, 40).unwrap())
            .unwrap();
        draw(&mut repl, &mut terminal);

        assert!(repl.tui.transcript_lines().len() > 261);
        assert_eq!(top_line(&repl), before);
    }

    #[test]
    fn collapsing_turns_keeps_a_search_match_below_them_and_the_new_line_count() {
        let mut repl = Repl::new(config());
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        repl.set_history_source(Arc::new(Turns { total: 1000 }), Some(1000 - Turns::PAGE));
        repl.show_history(Turns::events(1000 - Turns::PAGE, 1000))
            .unwrap();
        for number in 1000..1600 {
            turn(&mut repl, number);
            repl.mark_prompt_offset(number as u64);
        }
        draw(&mut repl, &mut terminal);
        assert!(repl.tui.transcript_lines().len() > TRANSCRIPT_MAX_LINES);
        // Reading the top, a match sits in the newest turn.
        repl.transcript_scroll.jump_to(0);
        let lines = repl.tui.transcript_lines();
        let target = lines.len() - 2;
        let text = lines[target].to_string();
        repl.search_match = Some(target);
        repl.history_len_when_scrolled = Some(lines.len());

        repl.trim_transcript().unwrap();

        let now = repl.tui.transcript_lines();
        assert!(repl.prompt_marks.iter().any(|mark| mark.gap_end.is_some()));
        let found = repl.search_match.expect("the match survives");
        assert_eq!(now[found].to_string(), text);
        assert_eq!(repl.history_len_when_scrolled, Some(now.len()));
    }
    #[test]
    fn a_wanted_page_waits_for_a_gap_read_to_end_instead_of_being_lost() {
        let mut repl = Repl::new(config());
        let (open, gate) = std::sync::mpsc::channel();
        repl.set_history_source(
            Arc::new(Gated {
                gate: Mutex::new(gate),
            }),
            Some(10),
        );
        // A read of something else is running.
        let (_sender, receiver) = mpsc::channel();
        repl.history_job = Some(receiver);
        repl.older_wanted = true;

        repl.start_wanted_page();
        assert!(repl.older_wanted, "the request stays while a read runs");

        repl.history_job = None;
        repl.start_wanted_page();
        assert!(!repl.older_wanted);
        assert!(repl.history_job.is_some());
        open.send(()).unwrap();
        assert!(repl.collect_history(true).unwrap());
    }
}
