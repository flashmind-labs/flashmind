//! Spawning, retained conversations, and control of child agents.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use futures_util::{FutureExt, StreamExt};
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use flashmind_types::{AgentEvent, AgentInput, AgentLlmConfig, LlmProvider, Model, ToolGate};

use crate::agent::{Agent, CompactionOverride};
use crate::conversation::{Conversation, ConversationEntry};

use super::builder::SpawnBuilder;
use super::handle::{Activity, AgentHandle, AgentStatus, SessionState, SubagentEvent};

/// What a [`ChildTranscripts`] is told about an agent when its first
/// entries are ready.
pub struct ChildInfo<'a> {
    pub id: Uuid,
    pub name: Option<&'a str>,
    pub task: &'a str,
    pub model: &'a Model,
    pub working_dir: Option<&'a Path>,
}

/// Saves the conversation of every agent a manager spawns, so it can be
/// opened after the agent is gone.
#[async_trait]
pub trait ChildTranscripts: Send + Sync {
    /// Called once, before any entry of the agent is appended. When it
    /// fails, it is called again after the next turn.
    async fn opened(&self, child: &ChildInfo<'_>) -> anyhow::Result<()>;

    /// The agent now runs on `model`. When it fails, it is offered again
    /// at the next save point.
    async fn model_changed(&self, id: Uuid, model: &Model) -> anyhow::Result<()>;

    /// The agent ended, so whatever was held to write it can be released.
    fn closed(&self, id: Uuid);

    /// Add the entries a turn wrote, oldest first. When it fails, they are
    /// offered again after the next turn.
    async fn append(&self, id: Uuid, entries: &[ConversationEntry]) -> anyhow::Result<()>;
}

/// Orchestrates spawned agents with concurrency and depth limits.
pub struct AgentManager {
    handles: Mutex<Vec<Arc<AgentHandle>>>,
    max_concurrent: usize,
    max_depth: usize,
    current_depth: usize,
    event_sender: Option<mpsc::UnboundedSender<AgentEvent>>,
    gate: Option<Arc<dyn ToolGate>>,
    compaction_override: Option<CompactionOverride>,
    retain_transcript: AtomicBool,
    child_transcripts: OnceLock<Arc<dyn ChildTranscripts>>,
    /// Fires after any agent's status changes, so waiters re-check it.
    changed: Arc<Notify>,
}

impl AgentManager {
    pub fn new(max_concurrent: usize, max_depth: usize) -> Self {
        Self {
            handles: Mutex::new(Vec::new()),
            max_concurrent,
            max_depth,
            current_depth: 0,
            event_sender: None,
            gate: None,
            compaction_override: None,
            retain_transcript: AtomicBool::new(false),
            child_transcripts: OnceLock::new(),
            changed: Arc::new(Notify::new()),
        }
    }

    /// Keep each agent's display transcript, for a view that opens its
    /// conversation. Text and reasoning are kept as one event per run, and
    /// tool progress is not kept. Applies to agents spawned afterwards.
    pub fn retain_transcript(&self, retain: bool) {
        self.retain_transcript.store(retain, Ordering::Relaxed);
    }

    /// Whether a view can open a subagent's conversation.
    pub fn retains_transcript(&self) -> bool {
        self.retain_transcript.load(Ordering::Relaxed)
    }

    /// Save the conversation of each agent spawned afterwards, after every
    /// turn it takes. Set once; a later call changes nothing.
    pub fn set_child_transcripts(&self, saver: Arc<dyn ChildTranscripts>) {
        let _ = self.child_transcripts.set(saver);
    }

    /// Fires after the status of any agent changes. Register with
    /// `notified()` and `enable()` before reading statuses, so no change is lost.
    pub(crate) fn changed(&self) -> &Notify {
        &self.changed
    }

    /// Give every agent this manager spawns the same compaction rule.
    pub fn with_compaction_override(mut self, rule: Option<CompactionOverride>) -> Self {
        self.compaction_override = rule;
        self
    }

    /// Check the tool calls of every agent this manager spawns with `gate`,
    /// even one given its own registry. A builder's own gate replaces it.
    pub fn with_gate(mut self, gate: Arc<dyn ToolGate>) -> Self {
        self.gate = Some(gate);
        self
    }

    pub fn with_event_sender(mut self, sender: mpsc::UnboundedSender<AgentEvent>) -> Self {
        self.event_sender = Some(sender);
        self
    }

    pub fn with_depth(mut self, depth: usize) -> Self {
        self.current_depth = depth;
        self
    }

    /// All conversations in spawn order, including completed agents.
    pub fn conversations(&self) -> Vec<Arc<AgentHandle>> {
        self.handles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub async fn active_count(&self) -> usize {
        self.conversations()
            .iter()
            .filter(|h| !h.is_finished())
            .count()
    }

    pub async fn spawn(&self, builder: SpawnBuilder) -> anyhow::Result<Uuid> {
        if self.current_depth >= self.max_depth {
            anyhow::bail!(
                "maximum agent depth reached ({}/{})",
                self.current_depth,
                self.max_depth
            );
        }

        let mut tools = builder.tools.unwrap_or_default();
        let prefixes: Vec<&str> = builder.strip_prefixes.iter().map(String::as_str).collect();
        tools.strip_prefixes(&prefixes);
        if let Some(gate) = builder.gate.or_else(|| self.gate.clone()) {
            tools.set_gate(gate);
        }
        let mut llm = builder.llm;
        if let Some(model) = builder.model {
            let provider = builder.provider.provider();
            if model.provider != provider {
                anyhow::bail!("subagent model must use the current provider ({provider})");
            }
            if let Some(config) = llm.as_mut() {
                config.model = model;
            } else {
                llm = Some(AgentLlmConfig::new(model));
            }
        }
        let mut agent_builder = Agent::builder(builder.provider)
            .tools(tools)
            .compaction_override(self.compaction_override);
        if let Some(llm) = llm {
            agent_builder = agent_builder.llm(llm);
        }
        if let Some(path) = &builder.working_dir {
            agent_builder = agent_builder.working_dir(path.clone());
        }
        let agent = agent_builder.build().await;
        let mut conversation = Conversation::new();
        let mut system = builder.system_prompt.unwrap_or_else(|| {
            String::from(
                "You are a background agent running autonomously. Use your tools to complete the task, then \
                 respond with a concise summary. Work independently with the information \
                 available. The user may open your conversation and send follow-up messages.",
            )
        });
        if !builder.instructions.is_empty() {
            system.push_str("\n\n");
            system.push_str(&builder.instructions);
        }
        if let Some(path) = &builder.working_dir {
            system.push_str(&format!("\n\nWorking directory: {}", path.display()));
        }
        conversation.set_system(&system);
        let saver = self.child_transcripts.get().cloned();
        if saver.is_some() {
            conversation.track_saves();
        }

        let id = Uuid::new_v4();
        let wake = Arc::new(Notify::new());
        let state = Arc::new(Mutex::new(SessionState {
            events: Vec::new(),
            dropped: 0,
            retain: self.retains_transcript(),
            responses: 0,
            queue: VecDeque::new(),
            active: false,
            closed: false,
            cancel: CancellationToken::new(),
            model: agent.llm().model.clone(),
            pending_model: None,
            pending_provider: None,
            activity: Activity::new(),
        }));
        let status = Arc::new(Mutex::new(AgentStatus::Running { turn: 0 }));
        let changed = self.changed.clone();
        let handle = Arc::new(AgentHandle {
            id,
            name: builder.name,
            persona: builder.persona,
            task: builder.task,
            wake: wake.clone(),
            event_sender: self.event_sender.clone(),
            state: state.clone(),
            status: status.clone(),
            changed: changed.clone(),
        });
        {
            let mut handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            let active = handles.iter().filter(|h| !h.is_finished()).count();
            if active >= self.max_concurrent {
                anyhow::bail!(
                    "maximum concurrent agents reached ({}/{})",
                    active,
                    self.max_concurrent
                );
            }
            if let Some(name) = &handle.name
                && handles
                    .iter()
                    .any(|h| h.name.as_ref() == Some(name) && !h.is_finished())
            {
                anyhow::bail!("agent name already in use: {name}");
            }
            handle.send(ConversationEntry::user(&handle.task))?;
            handles.push(handle.clone());
        }

        let save = Arc::new(ChildSave {
            saver,
            id,
            name: handle.name.clone(),
            task: handle.task.clone(),
            working_dir: agent.working_dir().map(Path::to_path_buf),
            state: state.clone(),
            written: Mutex::new(None),
        });

        let state_on_panic = state.clone();
        let ctx = SpawnContext {
            id,
            task: handle.task.as_str().into(),
            save,
            event_sender: self.event_sender.clone(),
            agent,
            conversation,
            max_iterations: builder.max_iterations,
            wake,
            state,
            status: status.clone(),
            changed: changed.clone(),
        };
        tokio::spawn(async move {
            if std::panic::AssertUnwindSafe(run_agent(ctx))
                .catch_unwind()
                .await
                .is_err()
            {
                {
                    let mut state = state_on_panic.lock().unwrap_or_else(|e| e.into_inner());
                    state.active = false;
                    state.closed = true;
                    state.queue.clear();
                    *status.lock().unwrap_or_else(|e| e.into_inner()) = AgentStatus::Failed {
                        error: "agent task panicked".into(),
                    };
                }
                changed.notify_waiters();
            }
        });
        Ok(id)
    }

    /// Resolve the most recently spawned agent with a matching name or ID.
    pub async fn resolve(&self, agent: &str) -> anyhow::Result<Uuid> {
        let handles = self.conversations();
        if let Some(handle) = handles
            .iter()
            .rev()
            .find(|h| h.name.as_deref() == Some(agent) && !h.is_finished())
        {
            return Ok(handle.id);
        }
        if let Some(handle) = handles
            .iter()
            .rev()
            .find(|h| h.name.as_deref() == Some(agent))
        {
            return Ok(handle.id);
        }
        if let Ok(id) = Uuid::parse_str(agent)
            && handles.iter().any(|h| h.id == id)
        {
            return Ok(id);
        }
        if !agent.is_empty() && agent.len() <= 32 && agent.chars().all(|c| c.is_ascii_hexdigit()) {
            let mut matches = handles
                .iter()
                .filter(|h| h.id.simple().to_string().starts_with(agent));
            if let Some(handle) = matches.next() {
                if matches.next().is_some() {
                    anyhow::bail!("ambiguous agent ID prefix: {agent}");
                }
                return Ok(handle.id);
            }
        }
        anyhow::bail!("agent not found: {agent}")
    }

    pub fn conversation(&self, id: Uuid) -> anyhow::Result<Arc<AgentHandle>> {
        self.conversations()
            .into_iter()
            .find(|h| h.id == id)
            .ok_or_else(|| anyhow::anyhow!("agent not found: {id}"))
    }

    /// Queue a user message using the subagent's existing runtime and context.
    pub fn follow_up(&self, id: Uuid, entry: ConversationEntry) -> anyhow::Result<()> {
        if !entry.is_user() {
            anyhow::bail!("a follow-up must be a user message");
        }
        let handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        let handle = handles
            .iter()
            .find(|h| h.id == id)
            .ok_or_else(|| anyhow::anyhow!("agent not found: {id}"))?;
        if let Some(name) = &handle.name
            && handles.iter().any(|other| {
                other.id != id && other.name.as_ref() == Some(name) && !other.is_finished()
            })
        {
            anyhow::bail!("agent name already in use: {name}");
        }
        if handle.is_finished()
            && handles.iter().filter(|h| !h.is_finished()).count() >= self.max_concurrent
        {
            anyhow::bail!(
                "maximum concurrent agents reached ({})",
                self.max_concurrent
            );
        }
        handle.send(entry)
    }

    /// Queue a model change for the next request, without interrupting work.
    /// The model must use the subagent's existing provider.
    pub fn set_model(&self, id: Uuid, model: Model) -> anyhow::Result<()> {
        self.conversation(id)?.set_model(model)
    }

    /// Replace the provider used by retained subagents on the same provider
    /// before their next model request.
    pub fn set_provider(&self, provider: Arc<dyn LlmProvider>) {
        for handle in self.conversations() {
            handle.set_provider(provider.clone());
        }
    }

    pub async fn status(&self, id: Uuid) -> anyhow::Result<AgentStatus> {
        Ok(self.conversation(id)?.status())
    }

    pub async fn all_statuses(&self) -> Vec<(Uuid, Option<String>, String, AgentStatus)> {
        self.conversations()
            .iter()
            .map(|h| (h.id, h.name.clone(), h.task.clone(), h.status()))
            .collect()
    }

    pub async fn terminate(&self, id: Uuid) -> anyhow::Result<()> {
        self.conversation(id)?.cancel();
        Ok(())
    }

    /// Wait without removing the conversation, including if the wait is cancelled.
    pub async fn wait(&self, id: Uuid) -> anyhow::Result<String> {
        self.conversation(id)?.wait().await
    }

    pub async fn cancel_all(&self) {
        for handle in self.conversations() {
            handle.cancel();
        }
    }
}

struct SpawnContext {
    id: Uuid,
    task: Arc<str>,
    save: Arc<ChildSave>,
    event_sender: Option<mpsc::UnboundedSender<AgentEvent>>,
    agent: Agent,
    conversation: Conversation,
    max_iterations: Option<usize>,
    wake: Arc<Notify>,
    state: Arc<Mutex<SessionState>>,
    status: Arc<Mutex<AgentStatus>>,
    changed: Arc<Notify>,
}

async fn next_message(ctx: &SpawnContext) -> Option<(ConversationEntry, CancellationToken)> {
    loop {
        let notified = ctx.wake.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        {
            let mut state = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = state.queue.pop_front() {
                state.active = true;
                return Some((entry, state.cancel.clone()));
            }
            if state.closed {
                return None;
            }
        }
        notified.await;
    }
}

async fn run_agent(mut ctx: SpawnContext) {
    // Before the first request, so the saved conversation exists while it runs.
    ctx.save.open().await;
    while let Some((entry, cancel)) = next_message(&ctx).await {
        let pending_provider = {
            let mut state = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
            state.activity = Activity::new();
            state.record(SubagentEvent::User(entry.clone()));
            state.pending_provider.take()
        };
        if let Some(provider) = pending_provider {
            ctx.agent.set_provider(provider);
        }
        ctx.conversation.add(entry);
        let mut outcome = AgentStatus::Completed {
            result: String::new(),
        };
        let mut saw_cancelled = false;
        let mut turn_count = 0;
        let mut text = RunOfText::default();
        {
            let save = ctx.save.clone();
            let stream = ctx.agent.start_with_model_changes(
                &mut ctx.conversation,
                cancel.clone(),
                AgentInput::Resume,
                ctx.max_iterations,
                || {
                    let mut state = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
                    let provider = state.pending_provider.take();
                    let model = state.pending_model.take();
                    if let Some(model) = &model {
                        state.model = model.clone();
                    }
                    (provider, model)
                },
                move |conversation| {
                    let save = save.clone();
                    Box::pin(async move { save.flush(conversation).await })
                },
            );
            tokio::pin!(stream);
            while let Some(event) = stream.next().await {
                match &event {
                    AgentEvent::ToolResult { .. } => {
                        turn_count += 1;
                        *ctx.status.lock().unwrap_or_else(|e| e.into_inner()) =
                            AgentStatus::Running { turn: turn_count };
                    }
                    AgentEvent::Done(text) => {
                        outcome = AgentStatus::Completed {
                            result: text.clone(),
                        }
                    }
                    AgentEvent::Error(error) => {
                        outcome = AgentStatus::Failed {
                            error: error.clone(),
                        }
                    }
                    AgentEvent::Cancelled => {
                        saw_cancelled = true;
                        outcome = AgentStatus::Cancelled;
                    }
                    _ => {}
                }
                {
                    let mut state = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.activity.saw(&event);
                    if state.retain {
                        text.keep(&event, &mut state);
                    }
                }
                if let Some(sender) = &ctx.event_sender {
                    let _ = sender.send(AgentEvent::SpawnedEvent {
                        id: ctx.id.to_string(),
                        task: ctx.task.clone(),
                        model: Some(
                            ctx.state
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .model
                                .clone(),
                        ),
                        event: Box::new(event),
                    });
                }
            }
        }
        ctx.save.flush(&mut ctx.conversation).await;
        let emit_cancelled = {
            let mut state = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
            text.flush(&mut state);
            state.active = false;
            state.responses += 1;
            let emit = if cancel.is_cancelled() {
                outcome = AgentStatus::Cancelled;
                if !saw_cancelled {
                    state.record(SubagentEvent::Agent(AgentEvent::Cancelled));
                    Some(state.model.clone())
                } else {
                    None
                }
            } else {
                None
            };
            state.cancel = CancellationToken::new();
            *ctx.status.lock().unwrap_or_else(|e| e.into_inner()) = if state.queue.is_empty() {
                outcome
            } else {
                AgentStatus::Running { turn: 0 }
            };
            emit
        };
        if let Some(model) = emit_cancelled
            && let Some(sender) = &ctx.event_sender
        {
            let _ = sender.send(AgentEvent::SpawnedEvent {
                id: ctx.id.to_string(),
                task: ctx.task.clone(),
                model: Some(model),
                event: Box::new(AgentEvent::Cancelled),
            });
        }
        ctx.changed.notify_waiters();
    }
}

/// Where one agent's conversation is saved, and whether its header exists.
struct ChildSave {
    saver: Option<Arc<dyn ChildTranscripts>>,
    id: Uuid,
    name: Option<String>,
    task: String,
    working_dir: Option<PathBuf>,
    state: Arc<Mutex<SessionState>>,
    /// The model the saved header names, once the header exists.
    written: Mutex<Option<Model>>,
}

impl ChildSave {
    fn model(&self) -> Model {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .model
            .clone()
    }

    fn written(&self) -> Option<Model> {
        self.written
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn set_written(&self, model: Model) {
        *self.written.lock().unwrap_or_else(|e| e.into_inner()) = Some(model);
    }

    /// Create the saved conversation, unless it exists. A failure is logged
    /// and tried again by the next [`flush`](Self::flush).
    async fn open(&self) {
        let Some(saver) = self.saver.clone() else {
            return;
        };
        if self.written().is_some() {
            return;
        }
        let model = self.model();
        let info = ChildInfo {
            id: self.id,
            name: self.name.as_deref(),
            task: &self.task,
            model: &model,
            working_dir: self.working_dir.as_deref(),
        };
        match saver.opened(&info).await {
            Ok(()) => self.set_written(model),
            Err(error) => {
                tracing::warn!(id = %self.id, %error, "could not open the agent's saved conversation");
            }
        }
    }

    /// Write what the conversation has not saved yet. A failure is logged
    /// and never ends the agent; the entries wait for the next flush.
    async fn flush(&self, conversation: &mut Conversation) {
        let Some(saver) = self.saver.clone() else {
            return;
        };
        self.open().await;
        let Some(written) = self.written() else {
            return;
        };
        let model = self.model();
        if model != written {
            match saver.model_changed(self.id, &model).await {
                Ok(()) => self.set_written(model),
                Err(error) => {
                    tracing::warn!(id = %self.id, %error, "could not save the agent's model");
                }
            }
        }
        let entries = conversation.take_unsaved();
        if entries.is_empty() {
            return;
        }
        if let Err(error) = saver.append(self.id, &entries).await {
            tracing::warn!(id = %self.id, %error, "could not save the agent's conversation");
            conversation.restore_unsaved(entries);
        }
    }
}

impl Drop for ChildSave {
    fn drop(&mut self) {
        if let Some(saver) = &self.saver {
            saver.closed(self.id);
        }
    }
}

/// Text and reasoning deltas of one run, kept as a single event each. A
/// delta per token would cost more than the text itself.
#[derive(Default)]
struct RunOfText {
    reasoning: bool,
    text: String,
}

impl RunOfText {
    /// Keep `event` for the transcript.
    fn keep(&mut self, event: &AgentEvent, state: &mut SessionState) {
        match event {
            AgentEvent::TextDelta(delta) | AgentEvent::ReasoningDelta(delta) => {
                let reasoning = matches!(event, AgentEvent::ReasoningDelta(_));
                if reasoning != self.reasoning {
                    self.flush(state);
                    self.reasoning = reasoning;
                }
                self.text.push_str(delta);
            }
            AgentEvent::ToolProgress { .. } => {}
            _ => {
                self.flush(state);
                state.record(SubagentEvent::Agent(event.clone()));
            }
        }
    }

    fn flush(&mut self, state: &mut SessionState) {
        if self.text.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.text);
        state.record(SubagentEvent::Agent(if self.reasoning {
            AgentEvent::ReasoningDelta(text)
        } else {
            AgentEvent::TextDelta(text)
        }));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use async_trait::async_trait;
    use flashmind_types::tool::{Tool, ToolContext, ToolResult};
    use flashmind_types::{
        AgentLlmConfig, CompletionRequest, CompletionStream, FinishReason, LlmProvider, Model,
        ModelCapabilities, Provider, Role, StreamEvent,
    };
    use serde_json::{Value, json};

    use super::*;

    #[derive(Default)]
    struct RecordingProvider {
        requests: Mutex<Vec<CompletionRequest>>,
        gate: Option<Arc<Notify>>,
        requested: Notify,
        continue_first: bool,
        call_first: bool,
    }

    #[async_trait]
    impl LlmProvider for RecordingProvider {
        fn name(&self) -> &str {
            "mock"
        }

        fn provider(&self) -> Provider {
            Provider::Ollama
        }

        async fn capabilities(&self, model: &Model) -> ModelCapabilities {
            ModelCapabilities {
                reasoning: model.name() != "no-reasoning",
                ..Default::default()
            }
        }

        fn complete(&self, request: CompletionRequest) -> CompletionStream {
            let text = request
                .messages
                .iter()
                .rev()
                .find(|message| message.role == Role::User)
                .expect("a response has a user message")
                .content
                .clone();
            let mut requests = self.requests.lock().unwrap();
            let first = requests.is_empty();
            let gate = if first { self.gate.clone() } else { None };
            requests.push(request);
            self.requested.notify_one();
            let continue_reply = first && self.continue_first;
            let call_tool = first && self.call_first;
            Box::pin(async_stream::try_stream! {
                if let Some(gate) = gate {
                    gate.notified().await;
                }
                if call_tool {
                    yield StreamEvent::ToolCallStart { index: 0, id: "example-call".into(), name: "work".into() };
                    yield StreamEvent::ToolCallDelta { index: 0, arguments: "{}".into() };
                    yield StreamEvent::Finished(FinishReason::ToolCalls);
                } else {
                    yield StreamEvent::ContentDelta(format!("Reply: {text}"));
                    yield StreamEvent::Finished(if continue_reply { FinishReason::Length } else { FinishReason::Stop });
                }
            })
        }
    }

    #[tokio::test]
    async fn model_changes_during_a_request_preserve_context_settings_and_event_models() {
        use flashmind_types::{ProviderPreferences, ReasoningLevel, SessionId};

        let gate = Arc::new(Notify::new());
        let provider = Arc::new(RecordingProvider {
            gate: Some(gate.clone()),
            continue_first: true,
            ..Default::default()
        });
        let (sender, mut events) = mpsc::unbounded_channel();
        let manager = AgentManager::new(1, 1).with_event_sender(sender);
        let mut llm = AgentLlmConfig::new("ollama:original".parse().unwrap())
            .with_session_id(SessionId::new())
            .with_provider_preferences(ProviderPreferences {
                zdr: Some(true),
                ..Default::default()
            });
        llm.reasoning = ReasoningLevel::High;
        let id = manager
            .spawn(SpawnBuilder::new("Inspect the code.", provider.clone()).llm(llm.clone()))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), provider.requested.notified())
            .await
            .unwrap();
        let handle = manager.conversation(id).unwrap();
        assert!(!handle.is_finished());
        manager
            .set_model(id, "ollama:superseded".parse().unwrap())
            .unwrap();
        assert!(
            manager
                .set_model(id, "openrouter:example/worker".parse().unwrap())
                .is_err()
        );
        manager
            .set_model(id, "ollama:no-reasoning".parse().unwrap())
            .unwrap();
        assert_eq!(handle.model(), llm.model);
        assert_eq!(provider.requests.lock().unwrap().len(), 1);
        gate.notify_one();
        tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(handle.model().name(), "no-reasoning");
        {
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[0].model.name(), "original");
            let next = &requests[1];
            assert_eq!(next.model.name(), "no-reasoning");
            assert_eq!(next.reasoning, ReasoningLevel::Off);
            assert_eq!(next.session_id, llm.session_id);
            assert_eq!(next.sampling.temperature, llm.sampling.temperature);
            assert_eq!(next.provider_preferences.as_ref().unwrap().zdr, Some(true));
            assert!(
                next.messages
                    .iter()
                    .any(|message| message.role == Role::Assistant
                        && message.content == "Reply: Inspect the code.")
            );
        }
        let mut models = Vec::new();
        while let Ok(AgentEvent::SpawnedEvent { model, event, .. }) = events.try_recv() {
            if matches!(*event, AgentEvent::TextDelta(_)) {
                models.push(model.unwrap().name().to_string());
            }
        }
        assert_eq!(models, ["original", "no-reasoning"]);
        manager
            .set_model(id, "ollama:follow-up".parse().unwrap())
            .unwrap();
        manager
            .follow_up(id, ConversationEntry::user("Explain the result."))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            provider.requests.lock().unwrap()[2].model.name(),
            "follow-up"
        );
    }

    struct GatedTool {
        started: Arc<Notify>,
        release: Arc<Notify>,
    }

    #[async_trait]
    impl Tool for GatedTool {
        fn name(&self) -> &str {
            "work"
        }
        fn description(&self) -> &str {
            "Perform work."
        }
        fn parameters(&self) -> Value {
            json!({"type": "object"})
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
            self.started.notify_one();
            self.release.notified().await;
            Ok(ToolResult::success(ctx.tool_call_id, "Work finished."))
        }
    }

    #[tokio::test]
    async fn model_changes_wait_for_in_flight_tools_and_keep_their_results() {
        use flashmind_types::ToolRegistry;

        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(GatedTool {
            started: started.clone(),
            release: release.clone(),
        }));
        let provider = Arc::new(RecordingProvider {
            call_first: true,
            ..Default::default()
        });
        let manager = AgentManager::new(1, 1);
        let id = manager
            .spawn(
                SpawnBuilder::new("Inspect the code.", provider.clone())
                    .model("ollama:original".parse().unwrap())
                    .tools(tools),
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        manager
            .set_model(id, "ollama:replacement".parse().unwrap())
            .unwrap();
        assert_eq!(provider.requests.lock().unwrap().len(), 1);
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
            .await
            .unwrap()
            .unwrap();
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].model.name(), "replacement");
        assert!(requests[1].messages.iter().any(
            |message| message.role == Role::Tool && message.content.contains("Work finished.")
        ));
    }

    #[tokio::test]
    async fn a_running_agent_is_opened_at_spawn_and_saved_at_each_checkpoint() {
        use flashmind_types::ToolRegistry;

        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(GatedTool {
            started: started.clone(),
            release: release.clone(),
        }));
        let provider = Arc::new(RecordingProvider {
            call_first: true,
            ..Default::default()
        });
        let manager = AgentManager::new(1, 1);
        let saved = Arc::new(Saved::default());
        manager.set_child_transcripts(saved.clone());
        let id = manager
            .spawn(
                SpawnBuilder::new("Inspect the code.", provider.clone())
                    .system_prompt("Review carefully.")
                    .model("ollama:original".parse().unwrap())
                    .tools(tools),
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        // The header was written before the model was asked.
        assert_eq!(saved.opened.lock().unwrap().len(), 1);
        // The tool is still running, and the model's reply is already saved.
        assert!(!manager.conversation(id).unwrap().is_finished());
        assert_eq!(
            *saved.lines.lock().unwrap(),
            ["Review carefully.", "Inspect the code.", ""]
        );

        manager
            .set_model(id, "ollama:replacement".parse().unwrap())
            .unwrap();
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
            .await
            .unwrap()
            .unwrap();
        {
            let lines = saved.lines.lock().unwrap();
            assert_eq!(lines[3], "Work finished.");
            assert_eq!(lines.last().unwrap(), "Reply: Inspect the code.");
        }
        assert_eq!(*saved.models.lock().unwrap(), ["ollama:replacement"]);

        // Ending the agent tells the saver, so it can release its claim.
        assert!(saved.closed.lock().unwrap().is_empty());
        drop(manager);
        tokio::time::timeout(Duration::from_secs(5), async {
            while saved.closed.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(*saved.closed.lock().unwrap(), [id]);
    }

    /// Refuses every call with its name.
    struct Refuse(&'static str);

    #[async_trait]
    impl flashmind_types::ToolGate for Refuse {
        async fn check(&self, _call: &flashmind_types::ToolCall) -> flashmind_types::GateDecision {
            flashmind_types::GateDecision::Deny(format!("refused by {}", self.0))
        }
    }

    /// Spawns an agent that calls `work` once and returns what that call
    /// gave back.
    async fn gated_run(
        manager: AgentManager,
        builder: impl FnOnce(SpawnBuilder) -> SpawnBuilder,
    ) -> String {
        use flashmind_types::ToolRegistry;

        let started = Arc::new(Notify::new());
        let mut tools = ToolRegistry::new();
        tools.register(Arc::new(GatedTool {
            started: started.clone(),
            release: Arc::new(Notify::new()),
        }));
        let provider = Arc::new(RecordingProvider {
            call_first: true,
            ..Default::default()
        });
        let id = manager
            .spawn(builder(
                SpawnBuilder::new("Inspect the code.", provider.clone())
                    .model("ollama:worker".parse().unwrap())
                    .tools(tools),
            ))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
            .await
            .unwrap()
            .unwrap();
        let requests = provider.requests.lock().unwrap();
        requests[1]
            .messages
            .iter()
            .find(|message| message.role == Role::Tool)
            .expect("the call has a result")
            .content
            .clone()
    }

    #[tokio::test]
    async fn spawned_agents_keep_the_managers_gate_even_with_their_own_tools() {
        let manager = AgentManager::new(1, 1).with_gate(Arc::new(Refuse("the manager")));
        let result = gated_run(manager, |builder| builder).await;
        assert_eq!(result, "refused by the manager");
    }

    #[tokio::test]
    async fn a_builders_gate_replaces_the_managers() {
        let manager = AgentManager::new(1, 1).with_gate(Arc::new(Refuse("the manager")));
        let result = gated_run(manager, |builder| {
            builder.gate(Arc::new(Refuse("the builder")))
        })
        .await;
        assert_eq!(result, "refused by the builder");
    }

    #[tokio::test]
    async fn model_override_changes_requests_and_preserves_inherited_settings() {
        use flashmind_types::{ProviderPreferences, ReasoningLevel, SessionId};

        let manager = AgentManager::new(1, 1);
        let provider = Arc::new(RecordingProvider::default());
        let llm = AgentLlmConfig::new("ollama:parent".parse().unwrap())
            .with_session_id(SessionId::new())
            .with_provider_preferences(ProviderPreferences {
                zdr: Some(true),
                ..Default::default()
            });
        let mut llm = llm;
        llm.reasoning = ReasoningLevel::High;
        for inherited in [None, Some(llm.clone())] {
            let mut builder = SpawnBuilder::new("Inspect the code.", provider.clone())
                .model("ollama:worker".parse().unwrap());
            if let Some(config) = inherited {
                builder = builder.llm(config);
            }
            let id = manager.spawn(builder).await.unwrap();
            manager.wait(id).await.unwrap();
        }
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests.iter() {
            assert_eq!(request.model.to_string(), "ollama:worker");
        }
        assert_eq!(requests[1].session_id, llm.session_id);
        assert_eq!(requests[1].reasoning, ReasoningLevel::High);
        assert_eq!(
            requests[1].provider_preferences.as_ref().unwrap().zdr,
            Some(true)
        );
        assert_eq!(llm.model.to_string(), "ollama:parent");
    }

    #[tokio::test]
    async fn model_override_rejects_another_provider_before_sending_requests() {
        let manager = AgentManager::new(1, 1);
        let provider = Arc::new(RecordingProvider::default());
        let error = manager
            .spawn(
                SpawnBuilder::new("Inspect the code.", provider.clone())
                    .model("openrouter:example/worker".parse().unwrap()),
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("current provider (ollama)"));
        assert!(provider.requests.lock().unwrap().is_empty());
        assert!(manager.conversations().is_empty());
    }

    #[tokio::test]
    async fn transcripts_are_not_kept_unless_a_view_asks_for_them() {
        let manager = Arc::new(AgentManager::new(1, 1));
        let provider = Arc::new(RecordingProvider::default());
        let id = manager
            .spawn(SpawnBuilder::new("Inspect the code.", provider.clone()))
            .await
            .unwrap();
        manager.wait(id).await.unwrap();
        let handle = manager.conversation(id).unwrap();
        assert!(handle.events_since(0).is_empty());
        let completion = handle.completion_since(0).unwrap();
        assert_eq!(completion.responses, 1);
        assert!(handle.completion_since(1).is_none());

        // Delivering the result does not end the conversation: a follow-up
        // still reaches the agent with its history.
        let mut notifications = super::super::Notifications::new(manager.clone());
        assert!(notifications.deliver(&mut Conversation::new()));
        manager
            .follow_up(id, ConversationEntry::user("Explain the result."))
            .unwrap();
        assert_eq!(
            manager.wait(id).await.unwrap(),
            "Reply: Explain the result."
        );
        let requests = provider.requests.lock().unwrap();
        assert!(
            requests[1]
                .messages
                .iter()
                .any(|m| m.content == "Reply: Inspect the code.")
        );
    }

    #[tokio::test]
    async fn retained_transcripts_merge_deltas_and_skip_tool_progress() {
        let mut state = SessionState {
            events: Vec::new(),
            dropped: 0,
            retain: true,
            responses: 0,
            queue: VecDeque::new(),
            active: false,
            closed: false,
            cancel: CancellationToken::new(),
            model: "ollama:example".parse().unwrap(),
            pending_model: None,
            pending_provider: None,
            activity: Activity::new(),
        };
        let mut text = RunOfText::default();
        for event in [
            AgentEvent::TextDelta("Hel".into()),
            AgentEvent::TextDelta("lo".into()),
            AgentEvent::ToolProgress {
                id: "call".into(),
                line: "output".into(),
            },
            AgentEvent::Done("Hello".into()),
        ] {
            text.keep(&event, &mut state);
        }
        text.flush(&mut state);
        assert_eq!(state.events.len(), 2);
        assert!(matches!(
            &state.events[0],
            SubagentEvent::Agent(AgentEvent::TextDelta(text)) if text == "Hello"
        ));
        assert!(matches!(
            &state.events[1],
            SubagentEvent::Agent(AgentEvent::Done(_))
        ));
    }

    #[derive(Default)]
    struct Saved {
        opened: Mutex<Vec<(Uuid, Option<String>, String)>>,
        lines: Mutex<Vec<String>>,
        fail_open: AtomicBool,
        models: Mutex<Vec<String>>,
        closed: Mutex<Vec<Uuid>>,
    }

    #[async_trait]
    impl ChildTranscripts for Saved {
        async fn opened(&self, child: &ChildInfo<'_>) -> anyhow::Result<()> {
            anyhow::ensure!(!self.fail_open.swap(false, Ordering::Relaxed), "no disk");
            self.opened.lock().unwrap().push((
                child.id,
                child.name.map(str::to_owned),
                child.task.to_owned(),
            ));
            Ok(())
        }

        async fn model_changed(&self, _id: Uuid, model: &Model) -> anyhow::Result<()> {
            self.models.lock().unwrap().push(model.to_string());
            Ok(())
        }

        fn closed(&self, id: Uuid) {
            self.closed.lock().unwrap().push(id);
        }

        async fn append(&self, _id: Uuid, entries: &[ConversationEntry]) -> anyhow::Result<()> {
            let mut lines = self.lines.lock().unwrap();
            lines.extend(entries.iter().map(|e| e.content().to_owned()));
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_failed_open_is_retried_at_the_next_save_point_and_follow_ups_are_saved() {
        let manager = AgentManager::new(1, 1);
        let saved = Arc::new(Saved::default());
        saved.fail_open.store(true, Ordering::Relaxed);
        manager.set_child_transcripts(saved.clone());
        let provider = Arc::new(RecordingProvider::default());
        let id = manager
            .spawn(
                SpawnBuilder::new("Inspect the code.", provider)
                    .name("worker")
                    .system_prompt("Review carefully.")
                    .llm(AgentLlmConfig::new("ollama:example".parse().unwrap())),
            )
            .await
            .unwrap();
        manager.wait(id).await.unwrap();
        // The open at spawn failed, so it was retried before anything was appended.
        assert_eq!(saved.opened.lock().unwrap().len(), 1);
        assert_eq!(saved.lines.lock().unwrap().len(), 3);

        manager
            .follow_up(id, ConversationEntry::user("Explain the result."))
            .unwrap();
        manager.wait(id).await.unwrap();

        assert_eq!(
            *saved.opened.lock().unwrap(),
            [(id, Some("worker".into()), "Inspect the code.".into())]
        );
        assert_eq!(
            *saved.lines.lock().unwrap(),
            [
                "Review carefully.",
                "Inspect the code.",
                "Reply: Inspect the code.",
                "Explain the result.",
                "Reply: Explain the result.",
            ]
        );
    }

    #[tokio::test]
    async fn follow_up_retains_history_and_wait_keeps_the_conversation() {
        let manager = AgentManager::new(1, 1);
        manager.retain_transcript(true);
        let provider = Arc::new(RecordingProvider::default());
        let id = manager
            .spawn(
                SpawnBuilder::new("Inspect the code.", provider.clone())
                    .name("worker")
                    .system_prompt("Review carefully.")
                    .llm(AgentLlmConfig::new("ollama:example".parse().unwrap())),
            )
            .await
            .unwrap();
        assert_eq!(manager.wait(id).await.unwrap(), "Reply: Inspect the code.");
        assert_eq!(manager.active_count().await, 0);
        assert_eq!(manager.resolve("worker").await.unwrap(), id);
        assert_eq!(manager.wait(id).await.unwrap(), "Reply: Inspect the code.");
        let handle = manager.conversation(id).unwrap();
        let before = handle.events_since(0).len();
        assert!(before > 1);

        manager
            .follow_up(id, ConversationEntry::user("Explain the result."))
            .unwrap();
        assert_eq!(
            manager.wait(id).await.unwrap(),
            "Reply: Explain the result."
        );
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].model, requests[0].model);
        let messages = &requests[1].messages;
        assert!(
            messages
                .iter()
                .any(|m| m.role == Role::System && m.content == "Review carefully.")
        );
        assert!(
            messages
                .iter()
                .any(|m| m.role == Role::User && m.content == "Inspect the code.")
        );
        assert!(
            messages
                .iter()
                .any(|m| m.role == Role::Assistant && m.content == "Reply: Inspect the code.")
        );
        assert_eq!(messages.last().unwrap().content, "Explain the result.");
        let following = handle.events_since(before);
        assert!(
            matches!(&following[0], SubagentEvent::User(entry) if entry.content() == "Explain the result.")
        );
        assert!(
            following
                .iter()
                .any(|event| matches!(event, SubagentEvent::Agent(AgentEvent::Done(_))))
        );
        assert!(handle.events_since(usize::MAX).is_empty());
    }

    #[tokio::test]
    async fn queued_messages_survive_a_timed_out_wait_and_respect_the_limit() {
        let gate = Arc::new(Notify::new());
        let provider = Arc::new(RecordingProvider {
            gate: Some(gate.clone()),
            ..Default::default()
        });
        let manager = AgentManager::new(1, 1);
        let id = manager
            .spawn(SpawnBuilder::new("First.", provider.clone()))
            .await
            .unwrap();
        manager
            .follow_up(id, ConversationEntry::user("Second."))
            .unwrap();
        manager
            .follow_up(id, ConversationEntry::user("Third."))
            .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(10), manager.wait(id))
                .await
                .is_err()
        );
        assert_eq!(manager.active_count().await, 1);
        assert!(
            manager
                .spawn(SpawnBuilder::new("Other.", provider.clone()))
                .await
                .is_err()
        );
        assert_eq!(
            manager
                .resolve(&id.simple().to_string()[..8])
                .await
                .unwrap(),
            id
        );
        gate.notify_one();
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
                .await
                .unwrap()
                .unwrap(),
            "Reply: Third."
        );
        assert_eq!(provider.requests.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn cancelled_conversations_can_be_reopened_and_address_the_latest_name() {
        let provider = Arc::new(RecordingProvider {
            gate: Some(Arc::new(Notify::new())),
            ..Default::default()
        });
        let manager = AgentManager::new(1, 1);
        let first = manager
            .spawn(SpawnBuilder::new("First.", provider.clone()).name("worker"))
            .await
            .unwrap();
        // Wait until the first request is in flight before cancelling it.
        tokio::time::timeout(Duration::from_secs(5), async {
            while provider.requests.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        manager.terminate(first).await.unwrap();
        assert!(manager.wait(first).await.is_err());
        manager
            .follow_up(first, ConversationEntry::user("Try again."))
            .unwrap();
        assert_eq!(manager.wait(first).await.unwrap(), "Reply: Try again.");
        let second = manager
            .spawn(SpawnBuilder::new("Second.", provider).name("worker"))
            .await
            .unwrap();
        assert_eq!(manager.resolve("worker").await.unwrap(), second);
        assert_eq!(manager.conversations().len(), 2);
        assert_eq!(manager.wait(second).await.unwrap(), "Reply: Second.");
    }

    #[tokio::test]
    async fn terminate_drops_queued_follow_ups_and_stays_cancelled() {
        let (tx, mut events) = mpsc::unbounded_channel();
        let provider = Arc::new(RecordingProvider {
            gate: Some(Arc::new(Notify::new())),
            ..Default::default()
        });
        let manager = AgentManager::new(1, 1).with_event_sender(tx);
        let id = manager
            .spawn(SpawnBuilder::new("First.", provider.clone()).name("worker"))
            .await
            .unwrap();
        // Wait until the first request is in flight before queueing follow-ups and terminating.
        tokio::time::timeout(Duration::from_secs(5), async {
            while provider.requests.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        manager
            .follow_up(id, ConversationEntry::user("Queued one."))
            .unwrap();
        manager
            .follow_up(id, ConversationEntry::user("Queued two."))
            .unwrap();

        manager.terminate(id).await.unwrap();
        let err = tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
            .await
            .unwrap()
            .unwrap_err();
        assert!(err.to_string().contains("cancelled"));
        assert!(matches!(
            manager.status(id).await.unwrap(),
            AgentStatus::Cancelled
        ));
        assert_eq!(manager.active_count().await, 0);
        assert_eq!(provider.requests.lock().unwrap().len(), 1);

        let mut saw_cancelled = false;
        while let Ok(AgentEvent::SpawnedEvent { event, .. }) = events.try_recv() {
            assert!(!matches!(*event, AgentEvent::Done(_)));
            if matches!(*event, AgentEvent::Cancelled) {
                saw_cancelled = true;
            }
        }
        assert!(saw_cancelled);

        // A follow-up sent after terminate can still reopen the retained conversation.
        manager
            .follow_up(id, ConversationEntry::user("After cancel."))
            .unwrap();
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
                .await
                .unwrap()
                .unwrap(),
            "Reply: After cancel."
        );
        assert_eq!(provider.requests.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn cancel_all_drops_queued_follow_ups() {
        let provider = Arc::new(RecordingProvider {
            gate: Some(Arc::new(Notify::new())),
            ..Default::default()
        });
        let manager = AgentManager::new(1, 1);
        let id = manager
            .spawn(SpawnBuilder::new("First.", provider.clone()))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while provider.requests.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        manager
            .follow_up(id, ConversationEntry::user("Queued."))
            .unwrap();
        manager.cancel_all().await;

        assert!(
            tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
                .await
                .unwrap()
                .is_err()
        );
        assert!(matches!(
            manager.status(id).await.unwrap(),
            AgentStatus::Cancelled
        ));
        assert_eq!(provider.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn set_provider_updates_retained_subagents_on_matching_provider() {
        #[derive(Default)]
        struct OpenRouterRecording(Mutex<Vec<CompletionRequest>>);

        #[async_trait]
        impl LlmProvider for OpenRouterRecording {
            fn name(&self) -> &str {
                "openrouter"
            }

            fn provider(&self) -> Provider {
                Provider::OpenRouter
            }

            fn complete(&self, request: CompletionRequest) -> CompletionStream {
                self.0.lock().unwrap().push(request);
                Box::pin(futures_util::stream::iter([
                    Ok(StreamEvent::ContentDelta("Done.".into())),
                    Ok(StreamEvent::Finished(FinishReason::Stop)),
                ]))
            }
        }

        let first = Arc::new(OpenRouterRecording::default());
        let second = Arc::new(OpenRouterRecording::default());
        let unrelated = Arc::new(RecordingProvider::default());
        let manager = AgentManager::new(2, 1);
        let id = manager
            .spawn(
                SpawnBuilder::new("First task.", first.clone())
                    .llm(AgentLlmConfig::new(
                        "openrouter:vendor/example".parse().unwrap(),
                    ))
                    .name("worker"),
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.0.lock().unwrap().len(), 1);

        manager.set_provider(unrelated.clone());
        manager.set_provider(second.clone());
        manager
            .follow_up(id, ConversationEntry::user("Second task."))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), manager.wait(id))
            .await
            .unwrap()
            .unwrap();

        assert_eq!(first.0.lock().unwrap().len(), 1);
        assert_eq!(second.0.lock().unwrap().len(), 1);
        assert!(unrelated.requests.lock().unwrap().is_empty());
    }
}
