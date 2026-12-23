//! Background job news for a `--prompt` run, which has no user to watch jobs.

use std::collections::BTreeMap;

use flashmind_tools::background::{JobEnd, JobEvent, Jobs};
use tokio::sync::mpsc::UnboundedReceiver;
use uuid::Uuid;

/// Output lines a note quotes from a job that ended.
const TAIL_LINES: usize = 20;

/// Follows the run's background jobs, so the model hears when one ends and
/// which ones still run when it answers.
pub(crate) struct JobWatch {
    jobs: Jobs,
    events: UnboundedReceiver<JobEvent>,
    /// Commands of the jobs still running, by job.
    running: BTreeMap<Uuid, String>,
    reminded: bool,
}

impl JobWatch {
    pub(crate) fn new(jobs: Jobs) -> Self {
        let events = jobs.subscribe();
        Self {
            jobs,
            events,
            running: BTreeMap::new(),
            reminded: false,
        }
    }

    /// A note on the jobs that ended since the last call, with their status
    /// and last output lines.
    pub(crate) fn ended_note(&mut self) -> Option<String> {
        let mut notes = Vec::new();
        while let Ok(event) = self.events.try_recv() {
            match event {
                JobEvent::Started { id, command, .. } => {
                    self.running.insert(id, command);
                }
                JobEvent::Ended { id, end, .. } => {
                    let command = self.running.remove(&id).unwrap_or_default();
                    let end = match end {
                        JobEnd::Completed => "completed",
                        JobEnd::Failed => "failed",
                        JobEnd::Stopped => "was stopped",
                    };
                    let tail = self.jobs.tail(id, TAIL_LINES).unwrap_or_default();
                    notes.push(format!(
                        "Background process {id} (`{command}`) {end}.\n{tail}"
                    ));
                }
            }
        }
        (!notes.is_empty()).then(|| notes.join("\n\n"))
    }

    /// Once per run, a follow-up turn naming the jobs still running when the
    /// model has answered.
    pub(crate) fn still_running_prompt(&mut self) -> Option<String> {
        // Ended jobs leave `running` here; their note is not needed after an answer.
        let _ = self.ended_note();
        if self.reminded || self.running.is_empty() {
            return None;
        }
        self.reminded = true;
        let list = self
            .running
            .iter()
            .map(|(id, command)| format!("- {id}: `{command}`"))
            .collect::<Vec<_>>()
            .join("\n");
        Some(format!(
            "These background processes are still running:\n{list}\n\nIf any of them must finish before the task is done (a build, a training run, a test), wait for it with process action=wait and check its result. A service the task needs running can stay up. Then give your final answer."
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use flashmind_tools::background::BackgroundExecTool;
    use flashmind_tools::bash::BashTool;
    use flashmind_tools::protected::ProtectedPaths;
    use flashmind_types::tool::{Tool, ToolContext};
    use serde_json::json;
    use tokio_util::sync::CancellationToken;

    use super::*;

    async fn start(exec: &BackgroundExecTool, command: &str) {
        let cancel = CancellationToken::new();
        let result = exec
            .execute(ToolContext::new(
                "test",
                json!({ "command": command, "run_in_background": true }),
                None,
                &cancel,
            ))
            .await
            .unwrap();
        assert!(result.is_success(), "{}", result.output());
    }

    #[tokio::test]
    async fn ended_jobs_are_reported_once_and_running_jobs_once_after_the_answer() {
        let cwd = tempfile::tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(BashTool {
            protected: Arc::new(ProtectedPaths::new(cwd.path())),
            secrets: Vec::new(),
            forbidden_cmds: Vec::new(),
            allowlist: None,
            env: Default::default(),
        }));
        let mut watch = JobWatch::new(exec.jobs());
        start(&exec, "printf 'example output\\n'; exit 3").await;
        start(&exec, "sleep 30").await;

        let note = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(note) = watch.ended_note() {
                    break note;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(
            note.contains("`printf 'example output\\n'; exit 3`) failed"),
            "{note}"
        );
        assert!(note.contains("example output"), "{note}");
        assert_eq!(watch.ended_note(), None);

        let prompt = watch.still_running_prompt().unwrap();
        assert!(prompt.contains("`sleep 30`"), "{prompt}");
        assert!(!prompt.contains("exit 3"), "{prompt}");
        assert_eq!(watch.still_running_prompt(), None);
    }
}
