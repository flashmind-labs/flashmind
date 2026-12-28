//! Agent handles, retained transcripts, and status tracking.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use flashmind_types::{AgentEvent, LlmProvider, Model};
use tokio::sync::{Notify, mpsc::UnboundedSender};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::ConversationEntry;

/// Current state of a spawned agent.
#[derive(Debug, Clone)]
pub enum AgentStatus {
    /// Agent is actively processing turns.
    Running { turn: usize },
    /// Agent finished successfully.
    Completed { result: String },
    /// Agent encountered an error.
    Failed { error: String },
    /// Agent was cancelled by the parent.
    Cancelled,
}

impl AgentStatus {
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running { .. })
    }

    pub fn is_finished(&self) -> bool {
        !self.is_running()
    }
}

impl fmt::Display for AgentStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Running { turn } => write!(f, "running (turn {turn})"),
            Self::Completed { .. } => write!(f, "completed"),
            Self::Failed { error } => write!(f, "failed: {error}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

/// Events a retained transcript holds before its oldest are dropped.
const MAX_EVENTS: usize = 2000;

/// Events left after dropping.
const KEEP_EVENTS: usize = 1500;

/// An entry in a subagent's display transcript.
#[derive(Debug, Clone)]
pub enum SubagentEvent {
    User(ConversationEntry),
    Agent(AgentEvent),
}

/// What a subagent has done in its current response, so a parent can tell
/// a busy agent from a stuck one.
#[derive(Debug, Clone)]
pub struct Activity {
    /// When the current response started.
    pub started: Instant,
    /// When the agent last produced any event, including streamed text.
    pub last_event: Instant,
    /// The tool the agent called most recently.
    pub last_tool: Option<String>,
    /// How many tools the agent has called in this response.
    pub tool_calls: usize,
}

impl Activity {
    pub(crate) fn new() -> Self {
        let now = Instant::now();
        Self {
            started: now,
            last_event: now,
            last_tool: None,
            tool_calls: 0,
        }
    }

    /// Note an event of the current response.
    pub(crate) fn saw(&mut self, event: &AgentEvent) {
        self.last_event = Instant::now();
        if let AgentEvent::ToolStart { name, .. } = event {
            self.last_tool = Some(name.clone());
            self.tool_calls += 1;
        }
    }
}

pub(crate) struct SessionState {
    /// The display transcript, kept only when the manager retains it.
    pub events: Vec<SubagentEvent>,
    /// How many events were dropped from the front of `events`.
    pub dropped: usize,
    pub retain: bool,
    /// How many responses have finished, however many events are kept.
    pub responses: usize,
    pub queue: VecDeque<ConversationEntry>,
    pub active: bool,
    pub closed: bool,
    pub cancel: CancellationToken,
    pub model: Model,
    pub pending_model: Option<Model>,
    pub pending_provider: Option<Arc<dyn LlmProvider>>,
    pub activity: Activity,
}

/// What an agent's handle and its background task share. The task holds this
/// and never the [`AgentHandle`], whose drop is what ends the task.
pub(crate) struct Session {
    pub id: Uuid,
    pub name: Option<String>,
    pub task: Arc<str>,
    pub event_sender: Option<UnboundedSender<AgentEvent>>,
    pub wake: Notify,
    pub state: Mutex<SessionState>,
    pub status: Arc<Mutex<AgentStatus>>,
    pub changed: Arc<Notify>,
}

/// Lock `mutex`, also after a panic elsewhere left it poisoned.
pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Session {
    pub fn state(&self) -> MutexGuard<'_, SessionState> {
        lock(&self.state)
    }

    pub fn set_status(&self, status: AgentStatus) {
        *lock(&self.status) = status;
    }

    /// Forward an event of this agent to the parent, if it listens.
    pub fn emit(&self, model: &Model, event: AgentEvent) {
        if let Some(sender) = &self.event_sender {
            let _ = sender.send(AgentEvent::SpawnedEvent {
                id: self.id.to_string(),
                task: self.task.clone(),
                model: Some(model.clone()),
                event: Box::new(event),
            });
        }
    }
}

/// A retained subagent conversation. Follow-ups use the same runtime and history.
pub struct AgentHandle {
    pub id: Uuid,
    pub name: Option<String>,
    pub persona: Option<String>,
    pub task: String,
    pub(crate) session: Arc<Session>,
}

/// A finished response and how many responses the agent has finished.
pub struct AgentCompletion {
    pub responses: usize,
    pub status: AgentStatus,
}

impl SessionState {
    pub(crate) fn new(model: Model, retain: bool) -> Self {
        Self {
            events: Vec::new(),
            dropped: 0,
            retain,
            responses: 0,
            queue: VecDeque::new(),
            active: false,
            closed: false,
            cancel: CancellationToken::new(),
            model,
            pending_model: None,
            pending_provider: None,
            activity: Activity::new(),
        }
    }

    /// Keep an event for the display transcript, if it is kept at all.
    pub(crate) fn record(&mut self, event: SubagentEvent) {
        if self.retain {
            self.events.push(event);
            if self.events.len() > MAX_EVENTS {
                let excess = self.events.len() - KEEP_EVENTS;
                self.events.drain(..excess);
                self.dropped += excess;
            }
        }
    }
}

impl AgentHandle {
    /// Return a new completion after the first `offset` responses.
    pub fn completion_since(&self, offset: usize) -> Option<AgentCompletion> {
        let state = self.session.state();
        if state.responses <= offset {
            return None;
        }
        let status = self.status();
        status.is_finished().then(|| AgentCompletion {
            responses: state.responses,
            status,
        })
    }

    /// Model used for the current response, or the most recent model request.
    pub fn model(&self) -> Model {
        self.session.state().model.clone()
    }

    pub(crate) fn set_model(&self, model: Model) -> anyhow::Result<()> {
        let mut state = self.session.state();
        if model.provider != state.model.provider {
            anyhow::bail!(
                "subagent model must use the current provider ({})",
                state.model.provider
            );
        }
        if state.closed {
            anyhow::bail!("agent conversation is closed");
        }
        state.pending_model = Some(model);
        Ok(())
    }

    pub(crate) fn set_provider(&self, provider: Arc<dyn LlmProvider>) {
        let mut state = self.session.state();
        let current = state
            .pending_model
            .as_ref()
            .map_or(&state.model.provider, |model| &model.provider);
        if !state.closed && *current == provider.provider() {
            state.pending_provider = Some(provider);
        }
    }

    /// What the agent has done in its current or last response.
    pub fn activity(&self) -> Activity {
        self.session.state().activity.clone()
    }

    pub fn status(&self) -> AgentStatus {
        lock(&self.session.status).clone()
    }

    pub fn status_ref(&self) -> &Arc<Mutex<AgentStatus>> {
        &self.session.status
    }

    pub fn is_finished(&self) -> bool {
        self.status().is_finished()
    }

    /// Return transcript entries after the given offset without consuming
    /// them. Offsets count every event recorded; dropped ones are skipped.
    pub fn events_since(&self, offset: usize) -> Vec<SubagentEvent> {
        self.events_from(offset).1
    }

    /// Like [`events_since`](Self::events_since), with the offset the first
    /// event returned has, which is later than asked if older ones were
    /// dropped.
    pub fn events_from(&self, offset: usize) -> (usize, Vec<SubagentEvent>) {
        let state = self.session.state();
        let start = offset.max(state.dropped);
        let events = state
            .events
            .get(start - state.dropped..)
            .unwrap_or_default()
            .to_vec();
        (start, events)
    }

    pub(crate) fn send(&self, entry: ConversationEntry) -> anyhow::Result<()> {
        {
            let mut state = self.session.state();
            if state.closed {
                anyhow::bail!("agent conversation is closed");
            }
            state.queue.push_back(entry);
            if !state.active {
                self.session.set_status(AgentStatus::Running { turn: 0 });
            }
        }
        self.session.wake.notify_one();
        Ok(())
    }

    /// Cancel the current response and drop any queued follow-ups. The conversation remains available.
    pub fn cancel(&self) {
        {
            let mut state = self.session.state();
            let had_queued = !state.queue.is_empty();
            state.queue.clear();
            if state.active {
                state.cancel.cancel();
                return;
            }
            if !had_queued {
                return;
            }
            state.record(SubagentEvent::Agent(AgentEvent::Cancelled));
            state.responses += 1;
            self.session.set_status(AgentStatus::Cancelled);
            self.session.emit(&state.model, AgentEvent::Cancelled);
        }
        self.session.changed.notify_waiters();
    }

    /// Wait for the current response and any queued follow-ups, without consuming it.
    pub async fn wait(&self) -> anyhow::Result<String> {
        loop {
            let changed = self.session.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            match self.status() {
                AgentStatus::Running { .. } => changed.await,
                AgentStatus::Completed { result } => return Ok(result),
                AgentStatus::Failed { error } => anyhow::bail!("{error}"),
                AgentStatus::Cancelled => anyhow::bail!("agent cancelled"),
            }
        }
    }
}

impl Drop for AgentHandle {
    fn drop(&mut self) {
        self.session.state().closed = true;
        self.session.wake.notify_one();
    }
}

impl fmt::Debug for AgentHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentHandle")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("task", &self.task)
            .field("finished", &self.is_finished())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activity_counts_tool_calls_and_remembers_the_last_tool() {
        let mut activity = Activity::new();
        let before = activity.last_event;
        activity.saw(&AgentEvent::TextDelta("Looking.".into()));
        assert!(activity.last_event >= before);
        assert_eq!(activity.tool_calls, 0);
        for name in ["read", "exec"] {
            activity.saw(&AgentEvent::ToolStart {
                name: name.into(),
                id: "call".into(),
                humanized: String::new(),
                arguments: serde_json::Value::Null,
            });
        }
        assert_eq!(activity.tool_calls, 2);
        assert_eq!(activity.last_tool.as_deref(), Some("exec"));
    }

    #[test]
    fn a_long_transcript_drops_its_oldest_events_but_keeps_offsets_exact() {
        let mut state = SessionState::new("ollama:example".parse().unwrap(), true);
        for number in 0..(MAX_EVENTS * 3) {
            state.record(SubagentEvent::Agent(AgentEvent::Status(number.to_string())));
        }
        assert!(state.events.len() <= MAX_EVENTS);
        assert_eq!(state.dropped + state.events.len(), MAX_EVENTS * 3);
        let status = |event: &SubagentEvent| match event {
            SubagentEvent::Agent(AgentEvent::Status(text)) => text.parse::<usize>().unwrap(),
            _ => unreachable!(),
        };
        // The first event kept is the one at the offset it was recorded at.
        assert_eq!(status(&state.events[0]), state.dropped);
        assert_eq!(status(state.events.last().unwrap()), MAX_EVENTS * 3 - 1);
    }
}
