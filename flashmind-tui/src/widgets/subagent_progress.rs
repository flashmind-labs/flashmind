//! Structured progress display for spawned subagents.
//!
//! Renders completed tool history in a compact progress section for active agents.

use std::sync::Arc;
use std::time::Instant;

use flashmind_types::utils::truncate_utf8;
use flashmind_types::{AgentEvent, Model};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

use crate::event_render::{format_secs, truncate_display};
use crate::styles::*;
use crate::widgets::repl::subagents::SubagentInfo;

const MAX_DISPLAY: usize = 10;
const MAX_COMPLETED_TOOLS_SHOWN: usize = 3;

/// State of a single spawned subagent.
#[derive(Debug)]
struct SubagentEntry {
    id: String,
    task: Arc<str>,
    model: Option<Model>,
    completed_tools: Vec<String>,
    started_at: Instant,
}

/// Tracks and renders progress for all spawned subagents.
#[derive(Debug, Default)]
pub struct SubagentProgress {
    entries: Vec<SubagentEntry>,
}

impl SubagentProgress {
    pub fn new() -> Self {
        Self::default()
    }

    /// Process a `SpawnedEvent` and update the corresponding subagent state.
    pub fn handle_event(&mut self, event: &AgentEvent) {
        let AgentEvent::SpawnedEvent {
            id,
            task,
            model,
            event,
        } = event
        else {
            return;
        };

        if matches!(
            event.as_ref(),
            AgentEvent::Done(_) | AgentEvent::Error(_) | AgentEvent::Cancelled
        ) {
            self.entries.retain(|entry| entry.id != *id);
            return;
        }
        if !matches!(
            event.as_ref(),
            AgentEvent::TextDelta(_)
                | AgentEvent::ReasoningDelta(_)
                | AgentEvent::ToolStart { .. }
                | AgentEvent::ToolResult { .. }
                | AgentEvent::Status(_)
        ) {
            return;
        }

        let entry = match self.entries.iter_mut().find(|e| e.id == *id) {
            Some(e) => e,
            None => {
                self.entries.push(SubagentEntry {
                    id: id.clone(),
                    task: task.clone(),
                    model: model.clone(),
                    completed_tools: Vec::new(),
                    started_at: Instant::now(),
                });
                self.entries.last_mut().unwrap()
            }
        };

        if model.is_some() {
            entry.model = model.clone();
        }

        if let AgentEvent::ToolResult {
            name,
            success: true,
            ..
        } = event.as_ref()
        {
            entry.completed_tools.push(name.clone());
        }
    }

    /// Whether there are any tracked subagents.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of lines the progress section will render.
    pub fn height(&self) -> usize {
        if self.entries.is_empty() {
            return 0;
        }
        let count = self.entries.len().min(MAX_DISPLAY);
        let mut h = 1; // separator
        for entry in self.entries.iter().rev().take(count) {
            h += 2; // header and task
            if !entry.completed_tools.is_empty() {
                h += 1;
            }
        }
        h
    }

    /// Render the progress section as styled lines.
    pub fn lines(&self, width: u16) -> Vec<Line<'static>> {
        self.lines_for_model(width, None)
    }

    pub(crate) fn lines_for_model(
        &self,
        width: u16,
        parent_model: Option<&str>,
    ) -> Vec<Line<'static>> {
        self.lines_at(width, Instant::now(), parent_model)
    }

    pub(crate) fn lines_with_info(&self, width: u16, infos: &[SubagentInfo]) -> Vec<Line<'static>> {
        self.lines_at_with_info(width, Instant::now(), infos)
    }

    fn lines_at(&self, width: u16, now: Instant, parent_model: Option<&str>) -> Vec<Line<'static>> {
        let _ = parent_model;
        self.lines_at_with_info(width, now, &[])
    }

    fn lines_at_with_info(
        &self,
        width: u16,
        now: Instant,
        infos: &[SubagentInfo],
    ) -> Vec<Line<'static>> {
        if self.entries.is_empty() {
            return Vec::new();
        }

        let w = width as usize;
        let mut lines = Vec::new();

        // Separator
        let heading = " Subagents | Ctrl+G: open ";
        let heading = truncate_display(heading, w.saturating_sub(1));
        lines.push(Line::from(Span::styled(
            format!(
                "{heading}{}",
                "\u{2500}".repeat(w.saturating_sub(heading.width() + 1))
            ),
            S_DIM,
        )));

        let count = self.entries.len().min(MAX_DISPLAY);
        for entry in self.entries.iter().rev().take(count) {
            let duration = now.duration_since(entry.started_at);
            let elapsed = truncate_display(&format_secs(duration.as_secs()), w);
            let short_id = truncate_utf8(&entry.id, 8);
            let info = infos.iter().find(|info| info.id.to_string() == entry.id);
            let name = info.map_or(short_id, |info| {
                info.title.split(" (").next().unwrap_or(short_id)
            });
            let persona = info.and_then(|info| info.persona.as_deref());
            let model = info
                .map(|info| info.model.as_str())
                .or_else(|| entry.model.as_ref().map(|model| model.name()));
            let mut label = format!("  ▸ {name}");
            if let Some(persona) = persona {
                label.push_str(&format!("  ·  {persona}"));
            }
            if let Some(model) = model {
                label.push_str(&format!("  ·  {model}"));
            }
            let status = format!("running  {elapsed}");
            let status = truncate_display(&status, w);
            let text = truncate_display(&label, w.saturating_sub(status.width() + 1));
            let padding = " ".repeat(w.saturating_sub(text.width() + status.width()));
            lines.push(Line::from(vec![
                Span::styled(text, S_SUBAGENT),
                Span::styled(format!("{padding}{status}"), S_DIM),
            ]));
            let task = info.map_or(&*entry.task, |info| info.task.as_str());
            let has_more = task.lines().count() > 1;
            let task = task
                .lines()
                .find(|line| !line.trim().is_empty())
                .unwrap_or_default()
                .trim();
            lines.push(Line::from(Span::styled(
                truncate_display(
                    &format!("    {task}{}", if has_more { "..." } else { "" }),
                    w,
                ),
                S_DIM,
            )));

            // Completed tools
            if !entry.completed_tools.is_empty() {
                let total = entry.completed_tools.len();
                let shown: Vec<&str> = entry
                    .completed_tools
                    .iter()
                    .rev()
                    .take(MAX_COMPLETED_TOOLS_SHOWN)
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let mut tools_text = format!("      \u{25cf} {}", shown.join(", "));
                if total > MAX_COMPLETED_TOOLS_SHOWN {
                    tools_text
                        .push_str(&format!(", +{} others", total - MAX_COMPLETED_TOOLS_SHOWN));
                }
                lines.push(Line::from(Span::styled(
                    truncate_display(&tools_text, w),
                    S_DIM,
                )));
            }
        }

        lines
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn spawn_event(id: &str, task: &str, inner: AgentEvent) -> AgentEvent {
        AgentEvent::SpawnedEvent {
            id: id.to_string(),
            task: task.into(),
            model: None,
            event: Box::new(inner),
        }
    }

    #[test]
    fn model_label_shows_overrides_and_stays_visible_before_long_tasks() {
        let mut progress = SubagentProgress::new();
        progress.handle_event(&AgentEvent::SpawnedEvent {
            id: "abcdef12".into(),
            task: "review changes ".repeat(20).into(),
            model: Some("openrouter:example/reviewer".parse().unwrap()),
            event: Box::new(AgentEvent::TextDelta(String::new())),
        });
        let header = progress.lines_for_model(80, Some("example/parent"))[1].to_string();
        assert!(header.contains("abcdef12  ·  example/reviewer"));
        assert!(header.ends_with(" 0s"));
        assert!(
            progress.lines_for_model(80, Some("example/reviewer"))[1]
                .to_string()
                .contains("example/reviewer")
        );
        for width in 0..100 {
            for line in progress.lines_for_model(width, Some("example/parent")) {
                assert!(line.width() <= width as usize, "{width}: {line:?}");
            }
        }
    }

    #[test]
    fn task_stays_on_one_line_and_metadata_is_visible() {
        let mut progress = SubagentProgress::new();
        let id = uuid::Uuid::nil();
        progress.handle_event(&spawn_event(
            &id.to_string(),
            "Long task\nExtra details",
            AgentEvent::TextDelta(String::new()),
        ));
        let info = SubagentInfo {
            id,
            title: "worker (00000000)".into(),
            label: String::new(),
            task: "A long task ".repeat(20) + "\nExtra details",
            persona: Some("reviewer".into()),
            model: "provider:model".into(),
            status: "running".into(),
            running: true,
        };
        for width in 0..100 {
            let lines = progress.lines_with_info(width, std::slice::from_ref(&info));
            assert_eq!(lines.len(), 3);
            assert!(lines.iter().all(|line| line.width() <= width as usize));
            assert!(!lines[2].to_string().contains("Extra details"));
        }
        let lines = progress.lines_with_info(80, &[info]);
        let header = lines[1].to_string();
        assert!(
            header.contains("worker")
                && header.contains("reviewer")
                && header.contains("provider:model")
        );
        assert!(header.contains("running"));
    }

    #[test]
    fn model_metadata_can_arrive_after_the_first_event() {
        let mut progress = SubagentProgress::new();
        progress.handle_event(&spawn_event(
            "worker",
            "task",
            AgentEvent::TextDelta(String::new()),
        ));
        progress.handle_event(&AgentEvent::SpawnedEvent {
            id: "worker".into(),
            task: "task".into(),
            model: Some("ollama:reviewer".parse().unwrap()),
            event: Box::new(AgentEvent::TextDelta(String::new())),
        });
        progress.handle_event(&spawn_event(
            "worker",
            "task",
            AgentEvent::TextDelta(String::new()),
        ));
        assert!(progress.lines(80)[1].to_string().contains("reviewer"));
    }

    #[test]
    fn tracks_new_subagent() {
        let mut progress = SubagentProgress::new();
        assert!(progress.is_empty());

        progress.handle_event(&spawn_event(
            "abc12345",
            "find bugs",
            AgentEvent::ToolStart {
                name: "grep".into(),
                id: "t1".into(),
                humanized: "Searching files".into(),
                arguments: Default::default(),
            },
        ));

        assert!(!progress.is_empty());
        assert_eq!(progress.entries.len(), 1);
        assert_eq!(progress.height(), 3);
        assert_eq!(progress.lines(80).len(), 3);
    }

    #[test]
    fn tool_result_adds_to_completed_history() {
        let mut progress = SubagentProgress::new();
        progress.handle_event(&spawn_event(
            "abc",
            "task",
            AgentEvent::ToolStart {
                name: "exec".into(),
                id: "t1".into(),
                humanized: "Running tests".into(),
                arguments: Default::default(),
            },
        ));
        progress.handle_event(&spawn_event(
            "abc",
            "task",
            AgentEvent::ToolResult {
                name: "exec".into(),
                id: "t1".into(),
                output: String::new(),
                success: true,
                elapsed_ms: 100,
                sources: Vec::new(),
            },
        ));

        assert_eq!(progress.entries[0].completed_tools.len(), 1);
    }

    #[test]
    fn finished_agents_disappear_while_other_agents_stay_visible() {
        for outcome in [
            AgentEvent::Done("result".into()),
            AgentEvent::Error("request failed".into()),
            AgentEvent::Cancelled,
        ] {
            let mut progress = SubagentProgress::new();
            progress.handle_event(&spawn_event(
                "first",
                "first task",
                AgentEvent::TextDelta(String::new()),
            ));
            progress.handle_event(&spawn_event(
                "second",
                "second task",
                AgentEvent::TextDelta(String::new()),
            ));
            progress.handle_event(&spawn_event("first", "first task", outcome));
            let lines = progress.lines(80);
            assert!(
                lines
                    .iter()
                    .all(|line| !line.to_string().contains("first task"))
            );
            assert!(
                lines
                    .iter()
                    .any(|line| line.to_string().contains("second task"))
            );
            progress.handle_event(&spawn_event(
                "second",
                "second task",
                AgentEvent::Done("result".into()),
            ));
            assert!(progress.is_empty());
            assert_eq!(progress.height(), 0);
            assert!(progress.lines(80).is_empty());
            progress.handle_event(&spawn_event(
                "second",
                "second task",
                AgentEvent::Usage(Default::default()),
            ));
            assert!(progress.is_empty());
        }
    }

    #[test]
    fn follow_up_restarts_the_elapsed_timer() {
        let mut progress = SubagentProgress::new();
        progress.handle_event(&spawn_event(
            "worker",
            "task",
            AgentEvent::Done("result".into()),
        ));
        progress.handle_event(&spawn_event(
            "worker",
            "task",
            AgentEvent::TextDelta("follow-up".into()),
        ));
        let now = Instant::now();
        assert_ne!(
            progress.lines_at(80, now, None),
            progress.lines_at(80, now + Duration::from_secs(60), None),
        );
    }

    #[test]
    fn active_tools_do_not_change_rendered_lines_or_height() {
        let mut progress = SubagentProgress::new();
        progress.handle_event(&spawn_event(
            "abcdef12",
            "find bugs",
            AgentEvent::TextDelta(String::new()),
        ));
        let now = Instant::now();

        for completed in [false, true] {
            if completed {
                progress.handle_event(&spawn_event(
                    "abcdef12",
                    "find bugs",
                    AgentEvent::ToolResult {
                        name: "grep".into(),
                        id: "t1".into(),
                        output: String::new(),
                        success: true,
                        elapsed_ms: 100,
                        sources: Vec::new(),
                    },
                ));
            }
            let lines = progress.lines_at(80, now, None);
            assert_eq!(lines.len(), if completed { 4 } else { 3 });
            assert_eq!(progress.height(), lines.len());
            if completed {
                assert!(lines[3].to_string().contains("grep"));
            }
            for humanized in ["Searching files", "Running tests", "Reading results"] {
                progress.handle_event(&spawn_event(
                    "abcdef12",
                    "find bugs",
                    AgentEvent::ToolStart {
                        name: "exec".into(),
                        id: "t2".into(),
                        humanized: humanized.into(),
                        arguments: Default::default(),
                    },
                ));
                assert_eq!(progress.lines_at(80, now, None), lines);
                assert_eq!(progress.height(), lines.len());
            }
        }
    }

    #[test]
    fn headers_fit_viewport_and_keep_elapsed_time() {
        for task in ["review changes ".repeat(20), "界".repeat(100)] {
            let mut progress = SubagentProgress::new();
            progress.handle_event(&spawn_event(
                "abcdef12",
                &task,
                AgentEvent::TextDelta(String::new()),
            ));

            for width in 0..100 {
                let lines = progress.lines(width);
                let header = &lines[1];
                assert!(header.width() <= width as usize, "{width}: {header:?}");
                if width >= 20 {
                    assert_eq!(header.width(), width as usize);
                    assert!(header.to_string().ends_with(" 0s"));
                }
            }
        }
    }

    #[test]
    fn tool_rows_fit_viewport() {
        let mut progress = SubagentProgress::new();
        let tool = "界".repeat(100);
        for _ in 0..4 {
            progress.handle_event(&spawn_event(
                "abcdef12",
                "review changes",
                AgentEvent::ToolResult {
                    name: tool.clone(),
                    id: "t1".into(),
                    output: String::new(),
                    success: true,
                    elapsed_ms: 100,
                    sources: Vec::new(),
                },
            ));
        }
        progress.handle_event(&spawn_event(
            "abcdef12",
            "review changes",
            AgentEvent::ToolStart {
                name: "exec".into(),
                id: "t2".into(),
                humanized: tool,
                arguments: Default::default(),
            },
        ));

        for width in 0..100 {
            let lines = progress.lines(width);
            assert_eq!(lines.len(), progress.height());
            for line in &lines[2..] {
                assert!(line.width() <= width as usize, "{width}: {line:?}");
            }
        }
    }
}
