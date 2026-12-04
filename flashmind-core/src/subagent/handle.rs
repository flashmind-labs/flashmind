//! Agent handles, retained transcripts, and status tracking.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex};

use flashmind_types::{AgentEvent, Model};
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

/// An entry in a subagent's display transcript.
#[derive(Debug, Clone)]
pub enum SubagentEvent {
    User(ConversationEntry),
    Agent(AgentEvent),
}

pub(crate) struct SessionState {
    /// The display transcript, kept only when the manager retains it.
    pub events: Vec<SubagentEvent>,
    pub retain: bool,
    /// How many responses have finished, however many events are kept.
    pub responses: usize,
    pub queue: VecDeque<ConversationEntry>,
    pub active: bool,
    pub closed: bool,
    pub cancel: CancellationToken,
    pub model: Model,
    pub pending_model: Option<Model>,
}

/// A retained subagent conversation. Follow-ups use the same runtime and history.
pub struct AgentHandle {
    pub id: Uuid,
    pub name: Option<String>,
    pub persona: Option<String>,
    pub task: String,
    pub(crate) wake: Arc<Notify>,
    pub(crate) event_sender: Option<UnboundedSender<AgentEvent>>,
    pub(crate) state: Arc<Mutex<SessionState>>,
    pub(crate) status: Arc<Mutex<AgentStatus>>,
    pub(crate) changed: Arc<Notify>,
}

/// A finished response and how many responses the agent has finished.
pub struct AgentCompletion {
    pub responses: usize,
    pub status: AgentStatus,
}

impl SessionState {
    /// Keep an event for the display transcript, if it is kept at all.
    pub(crate) fn record(&mut self, event: SubagentEvent) {
        if self.retain {
            self.events.push(event);
        }
    }
}

impl AgentHandle {
    /// Return a new completion after the first `offset` responses.
    pub fn completion_since(&self, offset: usize) -> Option<AgentCompletion> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.responses <= offset {
            return None;
        }
        let status = self.status();
        status.is_finished().then(|| AgentCompletion {
            responses: state.responses,
            status,
        })
    }

    /// End the conversation if it is idle, so its agent and history are
    /// released. Returns whether it is closed.
    pub fn close_if_idle(&self) -> bool {
        let closed = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.active && state.queue.is_empty() && self.status().is_finished() {
                state.closed = true;
            }
            state.closed
        };
        if closed {
            self.wake.notify_one();
        }
        closed
    }

    /// Whether the conversation has ended and takes no more messages.
    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    /// Model used for the current response, or the most recent model request.
    pub fn model(&self) -> Model {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .model
            .clone()
    }

    pub(crate) fn set_model(&self, model: Model) -> anyhow::Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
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

    pub fn status(&self) -> AgentStatus {
        self.status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn status_ref(&self) -> &Arc<Mutex<AgentStatus>> {
        &self.status
    }

    pub fn is_finished(&self) -> bool {
        self.status().is_finished()
    }

    /// Return transcript entries after the given offset without consuming them.
    pub fn events_since(&self, offset: usize) -> Vec<SubagentEvent> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .events
            .get(offset..)
            .unwrap_or_default()
            .to_vec()
    }

    pub(crate) fn send(&self, entry: ConversationEntry) -> anyhow::Result<()> {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                anyhow::bail!("agent conversation is closed");
            }
            state.queue.push_back(entry);
            if !state.active {
                *self.status.lock().unwrap_or_else(|e| e.into_inner()) =
                    AgentStatus::Running { turn: 0 };
            }
        }
        self.wake.notify_one();
        Ok(())
    }

    /// Cancel the current response and drop any queued follow-ups. The conversation remains available.
    pub fn cancel(&self) {
        let cancelled_queued = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let had_queued = !state.queue.is_empty();
            state.queue.clear();
            if state.active {
                state.cancel.cancel();
                None
            } else if had_queued {
                state.record(SubagentEvent::Agent(AgentEvent::Cancelled));
                state.responses += 1;
                *self.status.lock().unwrap_or_else(|e| e.into_inner()) = AgentStatus::Cancelled;
                Some(state.model.clone())
            } else {
                None
            }
        };
        if let Some(model) = cancelled_queued {
            if let Some(sender) = &self.event_sender {
                let _ = sender.send(AgentEvent::SpawnedEvent {
                    id: self.id.to_string(),
                    task: self.task.as_str().into(),
                    model: Some(model),
                    event: Box::new(AgentEvent::Cancelled),
                });
            }
            self.changed.notify_waiters();
        }
    }

    /// Wait for the current response and any queued follow-ups, without consuming it.
    pub async fn wait(&self) -> anyhow::Result<String> {
        loop {
            let changed = self.changed.notified();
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
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        self.wake.notify_one();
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
