//! Agent runtime: the main loop that drives LLM calls, tool execution, and conversation management.
//!
//! The [`Agent`] struct is the core of the framework. It orchestrates:
//! - Streaming LLM responses via [`Agent::start`]
//! - Tool call execution and result injection
//! - Context window management through automatic compaction
//! - Subagent spawning and message routing
//!
//! # Building an Agent
//!
//! ```rust,ignore
//! let mut agent = Agent::builder(provider)
//!     .tools(tools)
//!     .build()
//!     .await;
//! ```
//!
//! # Agent Loop Flow
//!
//! 1. Stream LLM response → emit `AgentEvent`s
//! 2. Execute any tool calls from the response
//! 3. Compact conversation if context pressure detected
//! 4. Repeat until done or max iterations reached

use std::path::Path;
use std::path::PathBuf;
use std::sync::{Arc, Once};

use futures_util::Stream;
use futures_util::future::BoxFuture;
use rust_decimal::Decimal;
use tokio::sync::{Mutex as AsyncMutex, mpsc::UnboundedReceiver};
use tokio_util::sync::CancellationToken;

use flashmind_types::{
    AgentEvent, AgentInput, AgentLlmConfig, AgentStream, AliasedModel, CompactionReason,
    FinishReason, LlmProvider, Model, ModelCapabilities, Outcome, ReasoningLevel, SamplingParams,
    ToolRegistry, TurnResult, TurnStatus, TurnUsage,
};

use crate::conversation::{CHARS_PER_TOKEN, Conversation, ConversationEntry};
use crate::streaming::stream_llm_response;

mod compaction_override;
mod run;
mod runner;
pub use compaction_override::{CompactionOverride, ParseCompactionOverrideError};
pub use run::{AgentRun, Checkpoint, RunBoundary};
pub use runner::AgentRunner;

/// Default context window assumed when the provider doesn't report one.
pub const DEFAULT_CONTEXT_WINDOW: u32 = 128_000;

/// Default tokens kept free for the model's reply when deciding to compact.
/// Compaction triggers once prompt tokens exceed `context_window - reserve_tokens`.
pub const DEFAULT_RESERVE_TOKENS: u32 = 16_384;

/// Default recent-history budget (in tokens) preserved verbatim through compaction.
pub const DEFAULT_KEEP_RECENT_TOKENS: u32 = 20_000;

/// Guard that cancels a [`CancellationToken`] when dropped.
///
/// Held inside the stream returned by [`Agent::start`] so that dropping the
/// stream automatically cancels in-flight LLM requests and tool executions.
struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Builder for constructing an [`Agent`] with sensible defaults.
///
/// Only a provider is required. Everything else has defaults:
/// - **tools**: empty registry
/// - **llm**: provider's default model, temperature 0.7, no reasoning
pub struct AgentBuilder {
    provider: Arc<dyn LlmProvider>,
    tools: Option<ToolRegistry>,
    llm: Option<AgentLlmConfig>,
    auto_compact: bool,
    compact_threshold: f64,
    reserve_tokens: u32,
    compact_at_tokens: Option<u32>,
    compaction_override: Option<CompactionOverride>,
    keep_recent_tokens: u32,
    working_dir: Option<PathBuf>,
    allow_parallel_tool_calls: bool,
    background_events: Option<UnboundedReceiver<AgentEvent>>,
    periodic_reminder: Option<String>,
    user_update_reminder: Option<String>,
}

impl AgentBuilder {
    /// Create an [`AgentBuilder`] with the given provider.
    fn new(provider: Arc<dyn LlmProvider>) -> Self {
        Self {
            provider,
            tools: None,
            llm: None,
            auto_compact: true,
            compact_threshold: 0.8,
            reserve_tokens: DEFAULT_RESERVE_TOKENS,
            compact_at_tokens: None,
            compaction_override: None,
            keep_recent_tokens: DEFAULT_KEEP_RECENT_TOKENS,
            working_dir: None,
            allow_parallel_tool_calls: true,
            background_events: None,
            periodic_reminder: None,
            user_update_reminder: None,
        }
    }

    /// Set the tool registry for this agent.
    pub fn tools(mut self, tools: ToolRegistry) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Merge background agent events into model and tool streams.
    pub fn background_events(mut self, events: UnboundedReceiver<AgentEvent>) -> Self {
        self.background_events = Some(events);
        self
    }

    /// Refresh a developer reminder after every 10 completed tool rounds.
    /// Disabled by default; the caller supplies application-specific rules.
    pub fn periodic_reminder(mut self, content: impl Into<String>) -> Self {
        let content = content.into();
        self.periodic_reminder = (!content.trim().is_empty()).then_some(content);
        self
    }

    /// Remind the model to update the user after five minutes without reply text.
    /// Checked between model calls; disabled by default.
    pub fn user_update_reminder(mut self, content: impl Into<String>) -> Self {
        let content = content.into();
        self.user_update_reminder = (!content.trim().is_empty()).then_some(content);
        self
    }

    /// Set the LLM configuration (model, temperature, reasoning, sampling).
    pub fn llm(mut self, llm: AgentLlmConfig) -> Self {
        self.llm = Some(llm);
        self
    }

    /// Disable automatic compaction. When off, the agent yields
    /// `AgentEvent::CompactionNeeded` and ends the stream, letting the caller
    /// compact at a time of its choosing and resume with `AgentInput::Resume`.
    pub fn auto_compact(mut self, enabled: bool) -> Self {
        self.auto_compact = enabled;
        self
    }

    /// Set the compaction threshold as a fraction of the context window (0.0–1.0).
    /// When prompt tokens exceed `context_window * threshold`, compaction triggers.
    /// Default: `0.8` (80%).
    pub fn compact_threshold(mut self, threshold: f64) -> Self {
        if threshold.is_finite() && (0.0..=1.0).contains(&threshold) {
            self.compact_threshold = threshold;
        } else {
            tracing::warn!(
                threshold,
                "ignored invalid compaction threshold; expected finite value from 0.0 to 1.0"
            );
        }
        self
    }

    /// Tokens to keep free for the model's reply. Compaction triggers once
    /// prompt tokens exceed `context_window - reserve_tokens`. This is the
    /// primary control; [`compact_threshold`](Self::compact_threshold) acts as a
    /// floor so small-context models still compact. Default:
    /// [`DEFAULT_RESERVE_TOKENS`] (16,384).
    pub fn reserve_tokens(mut self, tokens: u32) -> Self {
        self.reserve_tokens = tokens;
        self
    }

    /// Compact once prompt tokens exceed this many, if that is earlier than
    /// the reserve-based trigger. `None` (the default) uses only the
    /// reserve-based trigger.
    pub fn compact_at_tokens(mut self, tokens: Option<u32>) -> Self {
        self.compact_at_tokens = tokens;
        self
    }

    /// Fix compaction regardless of [`auto_compact`](Self::auto_compact) and
    /// [`compact_at_tokens`](Self::compact_at_tokens). `None` (the default)
    /// leaves them in charge.
    pub fn compaction_override(mut self, rule: Option<CompactionOverride>) -> Self {
        self.compaction_override = rule;
        self
    }

    /// Recent-history budget (in tokens) preserved verbatim through compaction.
    /// The summarizer keeps the newest entries up to this budget, snapped to a
    /// user-turn boundary. Default: [`DEFAULT_KEEP_RECENT_TOKENS`] (20,000).
    pub fn keep_recent_tokens(mut self, tokens: u32) -> Self {
        self.keep_recent_tokens = tokens;
        self
    }

    /// Set the workspace root passed to every tool invocation.
    ///
    /// File and process tools use this directory to resolve relative paths.
    /// Set it explicitly whenever an agent is allowed to access a workspace.
    pub fn working_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.working_dir = Some(path.into());
        self
    }

    /// Run consecutive concurrent tool calls from one model reply together.
    /// Tools whose [`Tool::concurrent`](flashmind_types::Tool::concurrent) is
    /// `false` run alone, preserving their position between batches. When a call in a batch
    /// interrupts, the rest of the batch still finishes and each interrupted
    /// call yields its own [`AgentEvent::Interrupted`], in call order.
    /// Default: `false`, every call runs in order.
    pub fn allow_parallel_tool_calls(mut self, enabled: bool) -> Self {
        self.allow_parallel_tool_calls = enabled;
        self
    }

    /// Build the [`Agent`], fetching context window and capabilities from the provider.
    pub async fn build(self) -> Agent {
        let mut agent = self.build_sync();
        agent.refresh_features().await;
        agent
    }

    /// Build the [`Agent`] without fetching context window from the provider.
    ///
    /// Prefer [`build`](Self::build). This one uses [`DEFAULT_CONTEXT_WINDOW`]
    /// (128k) and default capabilities until [`Agent::refresh_features`] is
    /// called, so a model with a larger window compacts far too early.
    pub fn build_sync(self) -> Agent {
        let provider_variant = self.provider.provider();

        let llm = self.llm.unwrap_or_else(|| AgentLlmConfig {
            model: Model {
                provider: provider_variant.clone(),
                model: AliasedModel {
                    name: provider_variant.default_model().into(),
                    real_name: None,
                },
            },
            max_tokens: None,
            reasoning: ReasoningLevel::Off,
            reasoning_summary: None,
            sampling: SamplingParams {
                temperature: Some(Decimal::new(7, 1)),
                ..Default::default()
            },
            user: None,
            provider_preferences: None,
            session_id: None,
        });

        let mut agent = Agent::new(self.provider, self.tools.unwrap_or_default(), llm);
        agent.auto_compact = self.auto_compact;
        agent.compact_threshold = self.compact_threshold;
        agent.reserve_tokens = self.reserve_tokens;
        agent.compact_at_tokens = self.compact_at_tokens;
        agent.compaction_override = self.compaction_override;
        agent.keep_recent_tokens = self.keep_recent_tokens;
        agent.working_dir = self.working_dir;
        agent.allow_parallel_tool_calls = self.allow_parallel_tool_calls;
        agent.background_events = self
            .background_events
            .map(|events| Arc::new(AsyncMutex::new(events)));
        agent.periodic_reminder = self.periodic_reminder;
        agent.user_update_reminder = self.user_update_reminder;
        agent
    }
}

/// The main agent — owns provider, tool registry, and LLM config. Conversation
/// is passed in by the caller, keeping the agent stateless between turns.
///
/// Constructed via [`Agent::builder`] or [`Agent::new`], then configured with
/// builder-style helpers before calling [`start`](Self::start).
///
/// # Architecture
///
/// Each call to [`start`](Self::start) creates a stream of [`AgentEvent`] values
/// that drive the full loop: LLM completion → compaction check → next iteration.
/// The caller passes a [`CancellationToken`] for external abort.
///
/// Application concerns (system prompts, working directories, scopes, usernames)
/// live outside the agent. The caller prepends system prompts to the conversation
/// and provides context to tools directly.
///
/// # Memory management
///
/// The agent automatically handles context window pressure through progressive compaction:
/// 1. Truncate long tool outputs
/// 2. Run LLM summarization on conversation history
/// 3. Prune all tool outputs
/// 4. Strip tool message wrappers
/// 5. Last resort: truncate to only the final user exchange
///
/// # Examples
///
/// ```rust,ignore
/// let agent = Agent::builder(provider)
///     .tools(tools)
///     .build();
/// ```
pub struct Agent {
    provider: Arc<dyn LlmProvider>,
    tools: ToolRegistry,
    llm: AgentLlmConfig,
    capabilities: ModelCapabilities,
    context_window: u32,
    context_window_known: bool,
    auto_compact: bool,
    compact_threshold: f64,
    reserve_tokens: u32,
    compact_at_tokens: Option<u32>,
    compaction_override: Option<CompactionOverride>,
    keep_recent_tokens: u32,
    pub(crate) working_dir: Option<PathBuf>,
    pub(crate) allow_parallel_tool_calls: bool,
    background_events: Option<Arc<AsyncMutex<UnboundedReceiver<AgentEvent>>>>,
    periodic_reminder: Option<String>,
    user_update_reminder: Option<String>,
}

impl Agent {
    /// Configure a single run without changing this agent's defaults.
    pub fn run<'a>(
        &'a mut self,
        conversation: &'a mut Conversation,
        input: AgentInput,
    ) -> AgentRunner<'a> {
        AgentRunner::new(self, conversation, input)
    }

    fn for_run(&self) -> Self {
        Self {
            provider: self.provider.clone(),
            tools: self.tools.clone(),
            llm: self.llm.clone(),
            capabilities: self.capabilities,
            context_window: self.context_window,
            context_window_known: self.context_window_known,
            auto_compact: self.auto_compact,
            compact_threshold: self.compact_threshold,
            reserve_tokens: self.reserve_tokens,
            compact_at_tokens: self.compact_at_tokens,
            compaction_override: self.compaction_override,
            keep_recent_tokens: self.keep_recent_tokens,
            working_dir: self.working_dir.clone(),
            allow_parallel_tool_calls: self.allow_parallel_tool_calls,
            background_events: self.background_events.clone(),
            periodic_reminder: self.periodic_reminder.clone(),
            user_update_reminder: self.user_update_reminder.clone(),
        }
    }

    /// Create an [`AgentBuilder`] with the given provider.
    ///
    /// This is the recommended way to construct an agent. Only a provider is
    /// required; everything else has sensible defaults.
    pub fn builder(provider: Arc<dyn LlmProvider>) -> AgentBuilder {
        AgentBuilder::new(provider)
    }

    /// Create a new agent with explicit parameters.
    ///
    /// Prefer [`Agent::builder`] for a more ergonomic API. This constructor
    /// is kept for backwards compatibility and for cases where all parameters
    /// are already available.
    ///
    /// # Parameters
    ///
    /// - **`provider`** — primary [`LlmProvider`] for completions.
    /// - **`tools`** — [`ToolRegistry`] of tools the agent can invoke.
    /// - **`llm`** — [`AgentLlmConfig`] controlling model, temperature, etc.
    pub fn new(provider: Arc<dyn LlmProvider>, tools: ToolRegistry, llm: AgentLlmConfig) -> Self {
        Self {
            provider,
            tools,
            llm,
            capabilities: ModelCapabilities::default(),
            context_window: DEFAULT_CONTEXT_WINDOW,
            context_window_known: false,
            auto_compact: true,
            compact_threshold: 0.8,
            reserve_tokens: DEFAULT_RESERVE_TOKENS,
            compact_at_tokens: None,
            compaction_override: None,
            keep_recent_tokens: DEFAULT_KEEP_RECENT_TOKENS,
            working_dir: None,
            allow_parallel_tool_calls: true,
            background_events: None,
            periodic_reminder: None,
            user_update_reminder: None,
        }
    }

    /// The next event of a spawned agent, or never when the agent has no
    /// background channel. Dropping the future before it is ready loses no
    /// event and releases the channel, so a caller may await it between turns.
    pub async fn next_background_event(&self) -> Option<AgentEvent> {
        match &self.background_events {
            Some(events) => events.lock().await.recv().await,
            None => futures_util::future::pending().await,
        }
    }

    /// Take queued child events, including while the parent is idle.
    pub fn drain_background_events(&self) -> Vec<AgentEvent> {
        let mut ready = Vec::new();
        if let Some(events) = &self.background_events
            && let Ok(mut events) = events.try_lock()
        {
            while let Ok(event) = events.try_recv() {
                ready.push(event);
            }
        }
        ready
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// The active LLM configuration (model, temperature, reasoning level).
    pub fn llm(&self) -> &AgentLlmConfig {
        &self.llm
    }

    /// The active LLM configuration, mutable.
    pub fn llm_mut(&mut self) -> &mut AgentLlmConfig {
        &mut self.llm
    }

    /// The registered tool registry.
    pub fn tools(&self) -> &ToolRegistry {
        &self.tools
    }

    /// The registered tool registry, mutable.
    pub fn tools_mut(&mut self) -> &mut ToolRegistry {
        &mut self.tools
    }

    /// Active LLM provider.
    pub fn provider(&self) -> &dyn LlmProvider {
        &*self.provider
    }

    /// Active LLM provider as a cloneable handle.
    pub fn provider_arc(&self) -> &Arc<dyn LlmProvider> {
        &self.provider
    }

    /// Swap the active LLM provider (e.g. when switching models).
    pub fn set_provider(&mut self, provider: Arc<dyn LlmProvider>) {
        self.provider = provider;
    }

    /// Cached model capabilities fetched from the provider on startup / model switch.
    pub fn capabilities(&self) -> ModelCapabilities {
        self.capabilities
    }

    /// Context window size in tokens (fetched once and cached per model).
    pub fn context_window(&self) -> u32 {
        self.context_window
    }

    /// Current compaction threshold (0.0–1.0), used as a floor for the
    /// reserve-based trigger so small-context models still compact.
    pub fn compact_threshold(&self) -> f64 {
        self.compact_threshold
    }

    /// Tokens kept free for the model's reply; the primary compaction trigger
    /// fires once prompt tokens exceed `context_window - reserve_tokens`.
    pub fn reserve_tokens(&self) -> u32 {
        self.reserve_tokens
    }

    /// Recent-history budget (in tokens) preserved verbatim through compaction.
    pub fn keep_recent_tokens(&self) -> u32 {
        self.keep_recent_tokens
    }

    /// Workspace root supplied to tools for relative path resolution.
    pub fn working_dir(&self) -> Option<&Path> {
        self.working_dir.as_deref()
    }

    /// Set this agent's workspace without changing the process directory.
    pub fn set_working_dir(&mut self, path: PathBuf) {
        self.working_dir = Some(path);
    }

    /// Whether the agent compacts by itself when the trigger fires. When off,
    /// it yields `AgentEvent::CompactionNeeded` and leaves compaction to the
    /// caller.
    pub fn auto_compact(&self) -> bool {
        match self.compaction_override {
            Some(CompactionOverride::Off) => false,
            Some(_) => true,
            None => self.auto_compact,
        }
    }

    /// The rule that outranks [`set_auto_compact`](Self::set_auto_compact) and
    /// [`set_compact_at_tokens`](Self::set_compact_at_tokens), if any.
    pub fn compaction_override(&self) -> Option<CompactionOverride> {
        self.compaction_override
    }

    /// Turn automatic compaction on or off at runtime.
    pub fn set_auto_compact(&mut self, enabled: bool) {
        self.auto_compact = enabled;
    }

    /// Token limit set with [`set_compact_at_tokens`](Self::set_compact_at_tokens).
    pub fn compact_at_tokens(&self) -> Option<u32> {
        self.compact_at_tokens
    }

    /// Compact once prompt tokens exceed `tokens`, if that is earlier than the
    /// reserve-based trigger. `None` restores the default trigger.
    pub fn set_compact_at_tokens(&mut self, tokens: Option<u32>) {
        self.compact_at_tokens = tokens;
    }

    /// The estimated prompt size of the request after a tool round, when
    /// auto-compaction is on and that estimate passes the trigger. The
    /// estimate is the last request and its reply plus the entries the round
    /// added. Checking here compacts before a long tool loop overflows.
    pub fn compaction_due_after_tools(
        &self,
        usage: &TurnUsage,
        added: &[ConversationEntry],
    ) -> Option<u32> {
        if !self.auto_compact() {
            return None;
        }
        let added_chars = added.iter().fold(0usize, |size, entry| {
            size.saturating_add(entry.request_bytes())
        });
        let added_tokens = u32::try_from(added_chars / CHARS_PER_TOKEN).unwrap_or(u32::MAX);
        let estimate = usage
            .prompt_tokens
            .saturating_add(usage.completion_tokens)
            .saturating_add(added_tokens);
        (estimate > self.compaction_trigger_tokens()).then_some(estimate)
    }

    /// Prompt-token count above which a turn requests compaction.
    ///
    /// Leaves `reserve_tokens` free for the reply, with `compact_threshold` of
    /// the window as a floor so small-context models (where the reserve
    /// saturates to 0) still compact on context pressure instead of on every
    /// turn. A `compact_at_tokens` limit can only move the trigger earlier.
    pub fn compaction_trigger_tokens(&self) -> u32 {
        let reserve_based = self.context_window.saturating_sub(self.reserve_tokens);
        let floor = (self.context_window as f64 * self.compact_threshold) as u32;
        let default = reserve_based.max(floor);
        let limit = match self.compaction_override {
            Some(CompactionOverride::Tokens(tokens)) => Some(tokens),
            Some(CompactionOverride::Percent(percent)) => {
                self.percent_of_window(percent).or(self.compact_at_tokens)
            }
            Some(CompactionOverride::Off) | None => self.compact_at_tokens,
        };
        limit.map_or(default, |limit| limit.min(default))
    }

    /// `percent` of the context window. `None` when the provider never
    /// reported a window, which leaves the configured limit in charge.
    fn percent_of_window(&self, percent: u8) -> Option<u32> {
        static UNKNOWN_WINDOW: Once = Once::new();
        if !self.context_window_known {
            UNKNOWN_WINDOW.call_once(|| {
                tracing::warn!(
                    model = %self.llm.model,
                    percent,
                    "the context window is unknown, so the percent compaction rule is ignored"
                );
            });
            return None;
        }
        let tokens = u64::from(self.context_window) * u64::from(percent) / 100;
        Some(u32::try_from(tokens).unwrap_or(u32::MAX))
    }

    /// Update the compaction threshold at runtime (0.0–1.0).
    pub fn set_compact_threshold(&mut self, threshold: f64) {
        if threshold.is_finite() && (0.0..=1.0).contains(&threshold) {
            self.compact_threshold = threshold;
        } else {
            tracing::warn!(
                threshold,
                "ignored invalid compaction threshold; expected finite value from 0.0 to 1.0"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Features & model management
    // -----------------------------------------------------------------------

    /// Refresh `capabilities` and `context_window` from the current provider.
    ///
    /// Call this after switching models or at startup. Disables reasoning
    /// automatically if the new model doesn't support it.
    pub async fn refresh_features(&mut self) {
        let capabilities = self.provider.capabilities(&self.llm.model).await;
        let context_window = self.provider.context_window(&self.llm.model).await;
        self.apply_features(capabilities, context_window);
    }

    /// Fetch model features before switching. Dropping this future while it is
    /// waiting leaves the current provider, model and features unchanged.
    pub async fn switch_model(
        &mut self,
        provider: Arc<dyn LlmProvider>,
        model: Model,
    ) -> Option<u32> {
        let capabilities = provider.capabilities(&model).await;
        let context_window = provider.context_window(&model).await;
        self.provider = provider;
        self.llm.model = model;
        self.apply_features(capabilities, context_window);
        context_window
    }

    /// Apply features fetched for the current model without performing I/O.
    /// Disables reasoning when the model does not support it.
    pub fn apply_features(&mut self, capabilities: ModelCapabilities, context_window: Option<u32>) {
        self.capabilities = capabilities;
        self.context_window_known = context_window.is_some();
        self.context_window = match context_window {
            Some(size) => size,
            None => {
                let ctx = if self.context_window == 0 {
                    DEFAULT_CONTEXT_WINDOW
                } else {
                    self.context_window
                };
                tracing::warn!(model = %self.llm.model, ctx, "Failed to fetch context window");
                ctx
            }
        };

        if self.llm.reasoning.is_on() && !self.capabilities.reasoning {
            tracing::warn!("Disabled reasoning for {}. Not supported", self.llm.model);
            self.llm.reasoning = ReasoningLevel::Off;
        }

        tracing::debug!(
            "Refreshed features ctx={} - {:?}",
            self.context_window,
            self.capabilities,
        );
    }

    /// Returns the model and provider used for compaction (currently the active ones).
    fn compaction_model_and_provider(&self) -> (Model, Arc<dyn LlmProvider>) {
        (self.llm.model.clone(), Arc::clone(&self.provider))
    }

    // -----------------------------------------------------------------------
    // Core loop
    // -----------------------------------------------------------------------

    /// Run the full agent loop for one user input and return a stream of [`AgentEvent`]s.
    ///
    /// The caller owns the conversation and passes it in. The agent mutates it
    /// during the loop (adding entries, compacting) and returns it when the
    /// stream completes.
    ///
    /// The caller also owns the [`CancellationToken`]. To inject a new prompt
    /// mid-turn, cancel the token, wait for the stream to end, then call
    /// `start()` again with the same conversation — it already contains
    /// everything from the previous run.
    ///
    /// The returned stream yields events incrementally:
    /// - `ReasoningDelta` / `TextDelta` — live LLM output as it arrives
    /// - `ToolStart` / `ToolResult` — per-tool lifecycle
    /// - `Status` — compaction progress messages
    /// - `Done` or `Error` — terminal event
    ///
    /// Before emitting the terminal event, the conversation is cleaned up
    /// (agent progress, memories, reminders stripped).
    pub fn start<'a>(
        &'a mut self,
        conversation: &'a mut Conversation,
        cancel_token: CancellationToken,
        input: AgentInput,
        max_iterations: Option<usize>,
    ) -> impl Stream<Item = AgentEvent> + 'a {
        self.start_with_model_changes(
            conversation,
            cancel_token,
            input,
            max_iterations,
            || (None, None),
            |_| Box::pin(async {}),
        )
    }

    /// Apply queued model changes at request boundaries without dropping in-flight work.
    /// `checkpoint` runs at each point where the conversation can be saved.
    pub(crate) fn start_with_model_changes<'a>(
        &'a mut self,
        conversation: &'a mut Conversation,
        cancel_token: CancellationToken,
        input: AgentInput,
        max_iterations: Option<usize>,
        mut next_change: impl FnMut() -> (Option<Arc<dyn LlmProvider>>, Option<Model>) + 'a,
        mut checkpoint: impl for<'c> FnMut(&'c mut Conversation) -> BoxFuture<'c, ()> + Send + 'a,
    ) -> impl Stream<Item = AgentEvent> + 'a {
        let cancel_token = cancel_token.child_token();
        async_stream::stream! {
            let _guard = CancelOnDrop(cancel_token.clone());
            let mut run = AgentRun::new(conversation, input, max_iterations);
            loop {
                let boundary = {
                    let mut step = run.advance(self, conversation, &cancel_token);
                    while let Some(event) = step.next().await {
                        yield event;
                    }
                    step.take_result().unwrap_or_else(|| Err(anyhow::anyhow!("Agent step ended without a result")))
                };
                match boundary {
                    Ok(RunBoundary::BeforeModel) => {
                        let (provider, model) = next_change();
                        if let Some(provider) = provider {
                            self.set_provider(provider);
                        }
                        if let Some(model) = model {
                            self.llm.model = model;
                            self.refresh_features().await;
                            yield AgentEvent::Status(format!("Model changed to {}", self.llm.model));
                        }
                    }
                    Ok(RunBoundary::Checkpoint(_)) => checkpoint(conversation).await,
                    Ok(RunBoundary::Settling) => {}
                    Ok(RunBoundary::Tools(calls)) => {
                        let mut interrupted = false;
                        for batch in self.tool_batches(&calls) {
                            let completed = {
                                let mut execution = self.execute_tool_batch(&batch, &cancel_token);
                                while let Some(event) = execution.next().await {
                                    yield event;
                                }
                                execution.take_result().unwrap_or_default()
                            };
                            for done in completed {
                                interrupted |= done.result.is_interrupt();
                                for event in done.finish(conversation) {
                                    yield event;
                                }
                            }
                            if interrupted || cancel_token.is_cancelled() {
                                break;
                            }
                        }
                        if interrupted && !cancel_token.is_cancelled() {
                            run.finish(conversation);
                            yield AgentEvent::Done(run.content().to_owned());
                            break;
                        }
                    }
                    Ok(RunBoundary::Done(content)) => {
                        yield AgentEvent::Done(content);
                        break;
                    }
                    Err(error) => {
                        if cancel_token.is_cancelled() {
                            conversation.add(ConversationEntry::assistant("User interrupted the task"));
                        }
                        run.finish(conversation);
                        yield AgentEvent::Error(error.to_string());
                        break;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Single turn
    // -----------------------------------------------------------------------

    /// Execute one LLM round-trip: prompt → stream → result.
    ///
    /// Returns an [`AgentStream`] that yields [`AgentEvent`]s during processing
    /// and terminates with a [`TurnResult`]. The caller is responsible for:
    /// - Checking iteration limits before calling this
    /// - Executing any tool calls returned in [`TurnStatus::ToolCalls`]
    /// - Handling errors and compaction (use [`handle_llm_error`] and [`try_compact`](crate::compaction::try_compact))
    pub fn run_turn<'a>(
        &'a mut self,
        conversation: &'a mut Conversation,
        cancel_token: &'a CancellationToken,
    ) -> AgentStream<'a, AgentEvent, TurnResult> {
        let reasoning = self.llm.reasoning;
        self.run_turn_at(reasoning, conversation, cancel_token)
    }

    /// [`run_turn`](Self::run_turn) with this request's reasoning level,
    /// leaving the configured level untouched.
    pub(crate) fn run_turn_at<'a>(
        &'a mut self,
        reasoning: ReasoningLevel,
        conversation: &'a mut Conversation,
        cancel_token: &'a CancellationToken,
    ) -> AgentStream<'a, AgentEvent, TurnResult> {
        AgentStream::new(async_stream::stream! {
            let tool_definitions = self.tools.definitions();
            let request_llm = AgentLlmConfig { reasoning, ..self.llm.clone() };

            tracing::info!(
                model = %self.llm.model,
                sampling = %self.llm.sampling,
                reasoning = ?reasoning,
                "Running turn"
            );

            let mut llm = stream_llm_response(
                &*self.provider,
                &request_llm,
                cancel_token,
                conversation,
                &tool_definitions,
            );
            loop {
                tokio::select! {
                    Some(event) = self.next_background_event() => yield Outcome::Item(event),
                    event = llm.next() => match event {
                        Some(event) => yield Outcome::Item(event),
                        None => break,
                    },
                }
            }
            for event in self.drain_background_events() {
                yield Outcome::Item(event);
            }

            let resp = match llm.take_result() {
                Some(Ok(r)) => r,
                Some(Err(e)) => {
                    yield Outcome::Done(Err(e));
                    return;
                }
                None => {
                    yield Outcome::Done(Err(anyhow::anyhow!("LLM stream ended without result")));
                    return;
                }
            };

            // Ghost response: provider returned HTTP 200 but no actual content.
            // prompt_tokens=0 is the tell — a real empty response still reports prompt size.
            if resp.prompt_tokens == 0
                && resp.completion_tokens == 0
                && resp.content.is_empty()
                && resp.tool_calls.is_empty()
            {
                // A content filter with no text is a refusal, not a broken stream:
                // repeating the same request only produces the same refusal.
                let (kind, message) = if resp.finish_reason == FinishReason::ContentFilter {
                    (
                        flashmind_types::LlmErrorKind::ContentFiltered,
                        "Provider refused the request (finish_reason=content_filter)",
                    )
                } else {
                    (
                        flashmind_types::LlmErrorKind::StreamError,
                        "Ghost response from provider (0 prompt tokens, 0 completion tokens, no content)",
                    )
                };
                yield Outcome::Done(Err(flashmind_types::LlmError::new(kind, message).into()));
                return;
            }

            let usage = TurnUsage {
                prompt_tokens: resp.prompt_tokens,
                completion_tokens: resp.completion_tokens,
                cache_read_tokens: resp.cache_read_tokens,
                cache_creation_tokens: resp.cache_creation_tokens,
            };

            let incoming_reasoning = resp.reasoning.is_some() || !resp.reasoning_details.is_empty();
            let continuation = continued_reply(conversation, incoming_reasoning);

            if resp.finish_reason == FinishReason::Length && !resp.tool_calls.is_empty() {
                conversation.add(ConversationEntry::assistant_with_tool_calls(
                    &resp.content,
                    resp.tool_calls.clone(),
                    resp.reasoning,
                ).with_reasoning_details(resp.reasoning_details, self.llm.model.clone()).with_reasoning_prefix(resp.reasoning_prefix));
                for call in &resp.tool_calls {
                    conversation.add(ConversationEntry::tool(
                        &call.id,
                        "Tool call was not executed because the response was cut off at the output limit.",
                    ));
                }
                conversation.add(ConversationEntry::reminder(
                    "Your tool calls were cut off at the output limit and were not executed. Send complete replacement tool calls with all required arguments. Do not continue partial JSON.",
                ));
                yield Outcome::Done(Ok(TurnStatus::Continue { content: resp.content, usage }));
                return;
            }

            if !resp.tool_calls.is_empty() {
                conversation.add(ConversationEntry::assistant_with_tool_calls(
                    &resp.content,
                    resp.tool_calls.clone(),
                    resp.reasoning.clone(),
                ).with_reasoning_details(resp.reasoning_details, self.llm.model.clone()).with_reasoning_prefix(resp.reasoning_prefix));
                yield Outcome::Done(Ok(TurnStatus::ToolCalls {
                    content: resp.content,
                    tool_calls: resp.tool_calls,
                    usage,
                }));
                return;
            }

            // Join display text while preserving reasoning response boundaries.
            let content = match continuation {
                Some((previous, index)) => {
                    let joined = format!("{}{}", previous, resp.content);
                    let previous = conversation.entries()[index].to_message();
                    let has_reasoning = previous.reasoning.is_some() || !previous.reasoning_details.is_empty()
                        || resp.reasoning.is_some() || !resp.reasoning_details.is_empty();
                    if has_reasoning {
                        conversation.add(ConversationEntry::assistant_with_reasoning(
                            &resp.content, resp.reasoning,
                        ).with_reasoning_details(resp.reasoning_details, self.llm.model.clone()).with_reasoning_prefix(resp.reasoning_prefix));
                    } else {
                        // The first part may be saved already, so the joined
                        // reply replaces it as a new entry.
                        let mut merged = conversation.entries()[index].clone();
                        merged.set_content(format!("{}{}", merged.content(), resp.content));
                        conversation.truncate(index);
                        conversation.add(merged);
                    }
                    joined
                }
                None => {
                    conversation.add(ConversationEntry::assistant_with_reasoning(
                        &resp.content,
                        resp.reasoning,
                    ).with_reasoning_details(resp.reasoning_details, self.llm.model.clone()).with_reasoning_prefix(resp.reasoning_prefix));
                    resp.content
                }
            };

            // The model stopped at the output limit, its own or `max_tokens`:
            // ask it to carry the reply on rather than end the turn on half of it.
            if resp.finish_reason == FinishReason::Length {
                conversation.add(ConversationEntry::reminder(CONTINUE_NOTE));
                yield Outcome::Done(Ok(TurnStatus::Continue { content, usage }));
                return;
            }

            // Compact proactively while there's still room for the model's reply.
            if resp.prompt_tokens > self.compaction_trigger_tokens() {
                yield Outcome::Done(Ok(TurnStatus::CompactionNeeded {
                    content: content.clone(),
                    usage,
                    reason: CompactionReason::ContextThreshold(resp.prompt_tokens),
                }));
                return;
            }

            yield Outcome::Done(Ok(TurnStatus::Done {
                content: content.clone(),
                usage,
            }));
        })
    }
}

/// How many times one turn carries on a reply that hit the output limit.
pub const MAX_CONTINUATIONS: u8 = 2;

/// Sent after a reply that stopped at the output limit.
const CONTINUE_NOTE: &str = "Your last reply was cut off at the output limit. Continue it \
    exactly where it stopped, mid-word or mid-row if need be, without repeating anything \
    or adding a preamble. If nothing was written yet, write the reply now. Keep thinking \
    short.";

/// Join display text while retaining the input that signed continuations saw.
fn continued_reply(
    conversation: &mut Conversation,
    incoming_reasoning: bool,
) -> Option<(String, usize)> {
    let entries = conversation.entries_mut();
    let n = entries.len();
    if n < 2
        || !entries[n - 1].is_reminder()
        || entries[n - 1].content() != CONTINUE_NOTE
        || !entries[n - 2].is_assistant()
    {
        return None;
    }
    let previous = entries[n - 2].to_message();
    if !incoming_reasoning && previous.reasoning.is_none() && previous.reasoning_details.is_empty()
    {
        entries.pop();
    }
    let mut start = n - 2;
    while start > 0
        && (entries[start - 1].is_assistant()
            || (entries[start - 1].is_reminder() && entries[start - 1].content() == CONTINUE_NOTE))
    {
        start -= 1;
    }
    let content = entries[start..n - 1]
        .iter()
        .filter(|entry| entry.is_assistant())
        .map(ConversationEntry::content)
        .collect();
    Some((content, n - 2))
}

// ---------------------------------------------------------------------------
// Free functions — shared turn helpers
// ---------------------------------------------------------------------------

/// Enforce `max_iterations` (abort) and `warn_iterations` (inject warning).
///
/// Call this *before* [`Agent::run_turn`] in the outer loop.
pub fn check_iteration_limits(
    conversation: &mut Conversation,
    max_iterations: Option<usize>,
    warn_iterations: Option<usize>,
    iteration: usize,
) -> anyhow::Result<()> {
    if let Some(max_iters) = max_iterations
        && iteration > max_iters
    {
        tracing::warn!("Agent hit hard iteration cap: {iteration}/{max_iters}");
        anyhow::bail!("Reached maximum iteration limit ({max_iters}). Stopping.");
    }

    if let Some(warn_iters) = warn_iterations
        && iteration == warn_iters
    {
        tracing::warn!("Agent approaching warn threshold: {iteration}/{warn_iters}");
        conversation.add(ConversationEntry::user(format!(
            "Warning: you have used {iteration}/{warn_iters} tool iterations. \
                 Consider wrapping up or asking the user for guidance."
        )));
    }

    Ok(())
}

/// Perform one compaction attempt for error recovery.
/// A second attempt summarizes recent history too, without discarding it on failure.
pub fn handle_llm_error<'a>(
    conversation: &'a mut Conversation,
    compact_provider: &'a dyn LlmProvider,
    compact_model: &'a Model,
    _cancel_token: &'a CancellationToken,
    attempt: u8,
) -> AgentStream<'a, AgentEvent, ()> {
    AgentStream::new(async_stream::stream! {
        let keep_recent_tokens = if attempt == 1 { DEFAULT_KEEP_RECENT_TOKENS } else { 0 };
        yield Outcome::Item(AgentEvent::Status("Context limit reached; summarizing conversation...".into()));
        match conversation
            .compact_with_llm_keeping_tokens(compact_provider, compact_model, keep_recent_tokens)
            .await
        {
            Ok(Some(result)) => yield Outcome::Item(AgentEvent::Compacted(result.summary)),
            Ok(None) => yield Outcome::Item(AgentEvent::Error(
                "Context recovery produced no summary. Conversation unchanged.".into(),
            )),
            Err(error) => yield Outcome::Item(AgentEvent::Error(format!(
                "Context recovery failed: {error}. Conversation unchanged."
            ))),
        }
        yield Outcome::Done(());
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_stream::stream;
    use async_trait::async_trait;
    use flashmind_types::{
        AliasedModel, CompletionRequest, CompletionStream, FinishReason, Message, Model, Provider,
        ReasoningLevel, SamplingParams, SessionId, StreamEvent, TokenUsage, ToolDefinition,
    };
    use futures_util::StreamExt;
    use rust_decimal_macros::dec;
    use std::any::Any;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use crate::conversation::EntryKind;
    use flashmind_types::Tool;
    use flashmind_types::tool::{InterruptPayload, ToolContext, ToolResult};

    struct FeatureProvider {
        stalled: bool,
    }

    #[async_trait]
    impl LlmProvider for FeatureProvider {
        fn name(&self) -> &str {
            "features"
        }
        fn provider(&self) -> Provider {
            Provider::Ollama
        }
        async fn capabilities(&self, _: &Model) -> ModelCapabilities {
            ModelCapabilities {
                images: true,
                ..Default::default()
            }
        }
        async fn context_window(&self, _: &Model) -> Option<u32> {
            if self.stalled {
                std::future::pending().await
            } else {
                Some(64_000)
            }
        }
        fn complete(&self, _: CompletionRequest) -> CompletionStream {
            Box::pin(futures_util::stream::pending())
        }
    }

    #[tokio::test]
    async fn interrupted_model_switch_preserves_provider_model_and_features() {
        use std::future::Future;
        use std::task::{Context, Waker};

        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![]));
        let mut agent = test_agent(provider.clone());
        let model = agent.llm.model.clone();
        let capabilities = agent.capabilities;
        let context_window = agent.context_window;
        agent.llm.reasoning = ReasoningLevel::High;
        {
            let switch = agent.switch_model(
                Arc::new(FeatureProvider { stalled: true }),
                "ollama:replacement".parse().unwrap(),
            );
            tokio::pin!(switch);
            assert!(
                switch
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
        }
        assert!(Arc::ptr_eq(agent.provider_arc(), &provider));
        assert_eq!(agent.llm.model, model);
        assert_eq!(agent.capabilities.images, capabilities.images);
        assert_eq!(agent.context_window, context_window);
        assert_eq!(agent.llm.reasoning, ReasoningLevel::High);
    }

    #[tokio::test]
    async fn successful_model_switch_updates_features_and_disables_unsupported_reasoning() {
        let mut agent = test_agent(Arc::new(MockProvider::new(vec![])));
        agent.llm.reasoning = ReasoningLevel::High;
        let provider: Arc<dyn LlmProvider> = Arc::new(FeatureProvider { stalled: false });
        let model = "ollama:replacement".parse::<Model>().unwrap();
        assert_eq!(
            agent.switch_model(provider.clone(), model.clone()).await,
            Some(64_000)
        );
        assert!(Arc::ptr_eq(agent.provider_arc(), &provider));
        assert_eq!(agent.llm.model, model);
        assert!(agent.capabilities.images);
        assert_eq!(agent.context_window, 64_000);
        assert_eq!(agent.llm.reasoning, ReasoningLevel::Off);
    }

    struct MockProvider {
        responses: std::sync::Mutex<Vec<Vec<StreamEvent>>>,
        sessions: Mutex<Vec<Option<SessionId>>>,
        requests: Mutex<Vec<Vec<Message>>>,
        tools: Mutex<Vec<Vec<flashmind_types::ToolDefinition>>>,
        response_delay: Duration,
    }

    impl MockProvider {
        fn new(responses: Vec<Vec<StreamEvent>>) -> Self {
            Self {
                responses: std::sync::Mutex::new(responses),
                sessions: Mutex::new(Vec::new()),
                requests: Mutex::new(Vec::new()),
                tools: Mutex::new(Vec::new()),
                response_delay: Duration::ZERO,
            }
        }
    }

    #[async_trait]
    impl LlmProvider for MockProvider {
        fn complete(&self, request: CompletionRequest) -> CompletionStream {
            self.sessions.lock().unwrap().push(request.session_id);
            self.requests.lock().unwrap().push(request.messages);
            self.tools.lock().unwrap().push(request.tools);
            let mut responses = self.responses.lock().unwrap();
            let events = if responses.is_empty() {
                vec![
                    StreamEvent::ContentDelta("No more responses".into()),
                    StreamEvent::Finished(FinishReason::Stop),
                ]
            } else {
                responses.remove(0)
            };
            let delay = self.response_delay;
            Box::pin(stream! {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                for event in events {
                    yield Ok(event);
                }
            })
        }

        fn name(&self) -> &str {
            "mock"
        }

        fn provider(&self) -> Provider {
            Provider::Ollama
        }
    }

    fn test_agent(provider: Arc<dyn LlmProvider>) -> Agent {
        let model = Model {
            provider: Provider::Ollama,
            model: AliasedModel {
                name: "test".into(),
                real_name: None,
            },
        };
        let llm = AgentLlmConfig {
            model,
            max_tokens: None,
            reasoning: ReasoningLevel::Off,
            reasoning_summary: None,
            sampling: SamplingParams {
                temperature: Some(dec!(0.7)),
                ..Default::default()
            },
            user: None,
            provider_preferences: None,
            session_id: None,
        };
        Agent::new(provider, ToolRegistry::new(), llm)
    }

    /// Counts how many tools run at once.
    #[derive(Default)]
    struct Overlap {
        active: AtomicUsize,
        most: AtomicUsize,
        ran: Mutex<Vec<String>>,
    }

    #[derive(Debug)]
    struct Ask;

    impl InterruptPayload for Ask {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn display_output(&self) -> String {
            "asked".into()
        }
    }

    struct Slow {
        name: &'static str,
        concurrent: bool,
        asks: bool,
        overlap: Arc<Overlap>,
    }

    #[async_trait]
    impl Tool for Slow {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            "test tool"
        }

        fn parameters(&self) -> serde_json::Value {
            serde_json::json!({"type": "object"})
        }

        async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
            if self.asks {
                return Ok(ToolResult::interrupt(ctx.tool_call_id, Arc::new(Ask)));
            }
            let now = self.overlap.active.fetch_add(1, Ordering::SeqCst) + 1;
            if !self.concurrent {
                assert_eq!(now, 1, "A serial tool must run alone.");
            }
            self.overlap.most.fetch_max(now, Ordering::SeqCst);
            ctx.progress(self.name);
            tokio::time::sleep(Duration::from_millis(50)).await;
            self.overlap.active.fetch_sub(1, Ordering::SeqCst);
            self.overlap.ran.lock().unwrap().push(self.name.into());
            Ok(ToolResult::success(ctx.tool_call_id, self.name))
        }

        fn concurrent(&self) -> bool {
            self.concurrent
        }
    }

    #[tokio::test]
    async fn background_control_reaches_the_running_tool_through_its_alias() {
        use flashmind_types::ToolCall;
        use serde_json::Value;
        struct Backgroundable;
        #[async_trait]
        impl Tool for Backgroundable {
            fn name(&self) -> &str {
                "backgroundable"
            }
            fn description(&self) -> &str {
                "test background control"
            }
            fn parameters(&self) -> Value {
                serde_json::json!({"type": "object"})
            }
            fn supports_background(&self) -> bool {
                true
            }
            async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
                ctx.background_request()
                    .expect("The runtime supplies the background control.")
                    .requested()
                    .await;
                Ok(ToolResult::success(
                    ctx.tool_call_id,
                    "background requested",
                ))
            }
        }
        let mut agent = test_agent(Arc::new(MockProvider::new(Vec::new())));
        agent.tools_mut().register(Arc::new(Backgroundable));
        agent.tools_mut().alias("command", "backgroundable");
        let calls = vec![ToolCall {
            id: "test-command".into(),
            name: "command".into(),
            arguments: serde_json::json!({}),
        }];
        let batches = agent.tool_batches(&calls);
        let cancel = CancellationToken::new();
        let mut execution = agent.execute_tool_batch(&batches[0], &cancel);
        let mut ready = false;
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(event) = execution.next().await {
                if let AgentEvent::ToolBackgroundReady {
                    id,
                    request: Some(request),
                } = event
                {
                    assert_eq!(id, "test-command");
                    request.request();
                    ready = true;
                }
            }
        })
        .await
        .unwrap();
        assert!(ready);
        assert!(!cancel.is_cancelled());
        let completed = execution.take_result().unwrap();
        assert_eq!(completed.len(), 1);
        assert_eq!(completed[0].result.output(), "background requested");
    }

    /// Runs one turn whose reply calls `tools` in order, then says "done".
    async fn run_batch(tools: Vec<Slow>, parallel: bool) -> (Vec<AgentEvent>, Conversation) {
        let mut reply: Vec<StreamEvent> = Vec::new();
        for (index, tool) in tools.iter().enumerate() {
            reply.push(StreamEvent::ToolCallStart {
                index,
                id: tool.name.into(),
                name: tool.name.into(),
            });
            reply.push(StreamEvent::ToolCallDelta {
                index,
                arguments: "{}".into(),
            });
        }
        reply.push(StreamEvent::Finished(FinishReason::ToolCalls));
        let provider = Arc::new(MockProvider::new(vec![
            reply,
            vec![
                StreamEvent::ContentDelta("done".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
        ]));
        let mut agent = test_agent(provider);
        agent.allow_parallel_tool_calls = parallel;
        for tool in tools {
            agent.tools_mut().register(Arc::new(tool));
        }
        let mut conversation = Conversation::new();
        let events = agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::User {
                    content: "go".into(),
                    context: None,
                    parts: None,
                },
                None,
            )
            .collect::<Vec<_>>()
            .await;
        (events, conversation)
    }

    fn slow(name: &'static str, concurrent: bool, overlap: &Arc<Overlap>) -> Slow {
        Slow {
            name,
            concurrent,
            asks: false,
            overlap: overlap.clone(),
        }
    }

    fn answered(conversation: &Conversation) -> Vec<String> {
        conversation
            .entries()
            .iter()
            .filter_map(|entry| match &entry.kind {
                EntryKind::Tool { output, .. } => Some(output.clone()),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn parallel_calls_overlap_and_serial_ones_run_alone() {
        let overlap = Arc::new(Overlap::default());
        let tools = vec![
            slow("a", true, &overlap),
            slow("b", true, &overlap),
            slow("phone", false, &overlap),
            slow("c", true, &overlap),
            slow("d", true, &overlap),
        ];
        let (events, conversation) = run_batch(tools, true).await;

        assert_eq!(overlap.most.load(Ordering::SeqCst), 2);
        assert_eq!(overlap.ran.lock().unwrap()[2], "phone");
        assert_eq!(answered(&conversation), ["a", "b", "phone", "c", "d"]);
        let progress: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolProgress { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(progress.len(), 5);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, AgentEvent::Done(text) if text == "done"))
        );
    }

    #[tokio::test]
    async fn calls_run_in_order_without_the_setting() {
        let overlap = Arc::new(Overlap::default());
        let tools = vec![slow("a", true, &overlap), slow("b", true, &overlap)];
        let (_, conversation) = run_batch(tools, false).await;

        assert_eq!(overlap.most.load(Ordering::SeqCst), 1);
        assert_eq!(answered(&conversation), ["a", "b"]);
    }

    #[test]
    fn tool_batches_parallelize_distinct_keys_and_serialize_conflicts() {
        struct KeyedTool {
            name: &'static str,
            write: bool,
        }
        #[async_trait]
        impl Tool for KeyedTool {
            fn name(&self) -> &str {
                self.name
            }
            fn description(&self) -> &str {
                self.name
            }
            fn parameters(&self) -> serde_json::Value {
                serde_json::json!({"type": "object"})
            }
            fn concurrency(
                &self,
                args: &serde_json::Value,
                _working_dir: Option<&PathBuf>,
            ) -> flashmind_types::tool::ToolConcurrency {
                let key = args["path"].as_str().unwrap_or("").to_owned();
                if self.write {
                    flashmind_types::tool::ToolConcurrency::WriteKeys(vec![key])
                } else {
                    flashmind_types::tool::ToolConcurrency::ReadKeys(vec![key])
                }
            }
            async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
                Ok(ToolResult::success(ctx.tool_call_id, "ok"))
            }
        }
        let mut agent = test_agent(Arc::new(MockProvider::new(Vec::new())));
        agent.tools_mut().register(Arc::new(KeyedTool {
            name: "r",
            write: false,
        }));
        agent.tools_mut().register(Arc::new(KeyedTool {
            name: "w",
            write: true,
        }));
        let call = |id: &str, name: &str, path: &str| flashmind_types::ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: serde_json::json!({"path": path}),
        };
        // Two reads of same file + write of a different file -> 1 batch;
        // then write of `a` conflicts with earlier read of `a` -> batch 2;
        // then second write of `a` conflicts with batch 2 -> batch 3.
        let calls = vec![
            call("1", "r", "a"),
            call("2", "r", "a"),
            call("3", "w", "b"),
            call("4", "w", "a"),
            call("5", "w", "a"),
        ];
        let batches = agent.tool_batches(&calls);
        assert_eq!(batches.len(), 3);
    }

    #[tokio::test]
    async fn an_interrupt_lets_the_batch_finish_and_skips_serial_calls() {
        let overlap = Arc::new(Overlap::default());
        let ask = |name| Slow {
            name,
            concurrent: true,
            asks: true,
            overlap: overlap.clone(),
        };
        let tools = vec![
            ask("send"),
            slow("a", true, &overlap),
            ask("delete"),
            slow("phone", false, &overlap),
        ];
        let (events, conversation) = run_batch(tools, true).await;

        assert_eq!(answered(&conversation), ["a"]);
        assert_eq!(*overlap.ran.lock().unwrap(), ["a"]);
        let interrupted: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::Interrupted { tool_name, .. } => Some(tool_name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(interrupted, ["send", "delete"]);
    }

    /// Runs one turn over `replies`.
    async fn run_capped(replies: Vec<Vec<StreamEvent>>) -> (Vec<AgentEvent>, Conversation) {
        let provider = Arc::new(MockProvider::new(replies));
        let mut agent = test_agent(provider);
        let mut conversation = Conversation::new();
        let events = agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::User {
                    content: "go".into(),
                    context: None,
                    parts: None,
                },
                None,
            )
            .collect::<Vec<_>>()
            .await;
        (events, conversation)
    }

    fn assistant_texts(conversation: &Conversation) -> Vec<&str> {
        conversation
            .entries()
            .iter()
            .filter(|entry| entry.is_assistant())
            .map(|entry| entry.content())
            .collect()
    }

    fn cut_usage() -> StreamEvent {
        StreamEvent::Usage(TokenUsage {
            prompt_tokens: 10,
            completion_tokens: 100,
            total_tokens: 110,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            billed_usd: None,
            response_model: None,
            provider: None,
            reasoning_tokens: 0,
        })
    }

    #[tokio::test(start_paused = true)]
    async fn periodic_reminders_are_appended_without_editing_history() {
        for delay_secs in [0, 60] {
            for enabled in [false, true] {
                let mut replies = Vec::new();
                for round in 0..21 {
                    replies.push(vec![
                        StreamEvent::ToolCallStart {
                            index: 0,
                            id: format!("call-{round}"),
                            name: "unknown-tool".into(),
                        },
                        StreamEvent::ToolCallDelta {
                            index: 0,
                            arguments: "{}".into(),
                        },
                        StreamEvent::Finished(FinishReason::ToolCalls),
                    ]);
                }
                replies.push(vec![
                    StreamEvent::ContentDelta("done".into()),
                    StreamEvent::Finished(FinishReason::Stop),
                ]);
                let mut mock = MockProvider::new(replies);
                mock.response_delay = Duration::from_secs(delay_secs);
                let provider = Arc::new(mock);
                let mut builder = Agent::builder(provider.clone());
                if enabled {
                    builder = builder.periodic_reminder("Keep live output visible.");
                }
                let mut agent = builder.build_sync();
                let mut conversation = Conversation::new();
                let events = agent
                    .start(
                        &mut conversation,
                        CancellationToken::new(),
                        AgentInput::User {
                            content: "go".into(),
                            context: None,
                            parts: None,
                        },
                        Some(30),
                    )
                    .collect::<Vec<_>>()
                    .await;
                assert!(
                    events
                        .iter()
                        .any(|event| matches!(event, AgentEvent::Done(text) if text == "done"))
                );
                let requests = provider.requests.lock().unwrap();
                assert_eq!(requests.len(), 22);
                let due_rounds: &[usize] = if enabled { &[10, 20] } else { &[] };
                for (round, messages) in requests.iter().enumerate() {
                    let due: Vec<_> = due_rounds.iter().filter(|due| **due <= round).collect();
                    assert_reminders_at(messages, "Keep live output visible.", &due);
                }
                assert_requests_extend_each_other(&requests);
                assert_eq!(
                    conversation
                        .entries()
                        .iter()
                        .filter(|entry| entry.is_reminder())
                        .count(),
                    due_rounds.len()
                );
            }
        }
    }

    /// `content` appears once after each of `due` tool results, in order.
    fn assert_reminders_at(messages: &[Message], content: &str, due: &[&usize]) {
        let positions: Vec<_> = messages
            .iter()
            .enumerate()
            .filter(|(_, message)| message.content == content)
            .map(|(position, _)| position)
            .collect();
        assert_eq!(positions.len(), due.len());
        for (position, due) in positions.into_iter().zip(due) {
            assert_eq!(messages[position].role, flashmind_types::Role::Developer);
            let tools = messages[..position]
                .iter()
                .filter(|message| message.role == flashmind_types::Role::Tool)
                .count();
            assert_eq!(tools, **due);
        }
    }

    /// Each request repeats the previous one as its prefix, so the provider
    /// can serve it from its cache.
    fn assert_requests_extend_each_other(requests: &[Vec<Message>]) {
        for pair in requests.windows(2) {
            let [previous, next] = pair else {
                unreachable!("windows(2) yields pairs")
            };
            assert!(next.len() > previous.len());
            // The local timestamp is set per request and never sent.
            let wire = |message: &Message| {
                let mut value = serde_json::to_value(message).unwrap();
                value.as_object_mut().unwrap().remove("timestamp");
                value
            };
            for (before, after) in previous.iter().zip(next) {
                assert_eq!(wire(before), wire(after));
            }
        }
    }

    #[tokio::test]
    async fn consecutive_requests_share_their_prefix_across_turns() {
        let call = |id: &str, name: &str| {
            vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: id.into(),
                    name: name.into(),
                },
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{}".into(),
                },
                StreamEvent::Finished(FinishReason::ToolCalls),
            ]
        };
        let answer = |text: &str| {
            vec![
                StreamEvent::ContentDelta(text.into()),
                StreamEvent::Finished(FinishReason::Stop),
            ]
        };
        let provider = Arc::new(MockProvider::new(vec![
            call("call-1", "zeta"),
            answer("first"),
            call("call-2", "alpha"),
            answer("second"),
        ]));
        let mut tools = ToolRegistry::new();
        for name in ["zeta", "alpha", "mid"] {
            tools.register(Arc::new(Slow {
                name,
                concurrent: true,
                asks: false,
                overlap: Arc::default(),
            }));
        }
        let mut agent = Agent::builder(provider.clone())
            .tools(tools)
            .periodic_reminder("Keep live output visible.")
            .build_sync();
        let mut conversation = Conversation::new();
        conversation.add(ConversationEntry::system("You are a test agent."));
        for task in ["first task", "second task"] {
            agent
                .start(
                    &mut conversation,
                    CancellationToken::new(),
                    AgentInput::user(task),
                    Some(5),
                )
                .collect::<Vec<_>>()
                .await;
        }

        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 4);
        assert_requests_extend_each_other(&requests);
        let tools = provider.tools.lock().unwrap();
        let names: Vec<_> = tools[0].iter().map(|tool| tool.name.as_str()).collect();
        assert_eq!(names, ["alpha", "mid", "zeta"]);
        let wire = |tools| serde_json::to_string(tools).unwrap();
        assert!(tools.iter().all(|request| wire(request) == wire(&tools[0])));
    }

    #[tokio::test(start_paused = true)]
    async fn user_update_reminders_follow_visible_text_and_keep_history() {
        for give_updates in [false, true] {
            let mut replies = Vec::new();
            for round in 0..9 {
                let mut reply = vec![StreamEvent::ContentDelta(" \n".into())];
                if round == 0 || (give_updates && round == 3) {
                    reply.push(StreamEvent::ContentDelta("Checking the result.".into()));
                }
                reply.extend([
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: format!("call-{round}"),
                        name: "unknown-tool".into(),
                    },
                    StreamEvent::ToolCallDelta {
                        index: 0,
                        arguments: "{}".into(),
                    },
                    StreamEvent::Finished(FinishReason::ToolCalls),
                ]);
                replies.push(reply);
            }
            replies.push(vec![
                StreamEvent::ContentDelta("done".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ]);
            let mut mock = MockProvider::new(replies);
            mock.response_delay = Duration::from_secs(120);
            let provider = Arc::new(mock);
            let mut agent = Agent::builder(provider.clone())
                .user_update_reminder("Give a progress update.")
                .build_sync();
            let mut conversation = Conversation::new();
            let events = agent
                .start(
                    &mut conversation,
                    CancellationToken::new(),
                    AgentInput::user("go"),
                    Some(15),
                )
                .collect::<Vec<_>>()
                .await;
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, AgentEvent::Done(text) if text == "done"))
            );
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 10);
            let due_rounds: &[usize] = if give_updates { &[7] } else { &[4, 7] };
            for (round, messages) in requests.iter().enumerate() {
                let due: Vec<_> = due_rounds.iter().filter(|due| **due <= round).collect();
                assert_reminders_at(messages, "Give a progress update.", &due);
            }
            assert_requests_extend_each_other(&requests);
        }
    }

    #[tokio::test]
    async fn reasoning_and_tool_ids_are_replayed_on_the_next_model_call() {
        let details = serde_json::json!([
            {"type":"reasoning.text","index":0,"text":"Check facts","signature":"signature"},
            {"type":"reasoning.encrypted","index":1,"data":"opaque"}
        ]);
        let provider = Arc::new(MockProvider::new(vec![
            vec![
                StreamEvent::ReasoningDelta("Check facts".into()),
                StreamEvent::ReasoningDetailsDelta(
                    serde_json::from_value(details.clone()).unwrap(),
                ),
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call_provider".into(),
                    name: "example".into(),
                },
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{}".into(),
                },
                StreamEvent::Finished(FinishReason::ToolCalls),
            ],
            vec![
                StreamEvent::ContentDelta("answer".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
        ]));
        let mut agent = test_agent(provider.clone());
        let mut conversation = Conversation::new();
        conversation.add(ConversationEntry::user("question"));
        let cancel = CancellationToken::new();
        {
            let mut turn = agent.run_turn(&mut conversation, &cancel);
            while turn.next().await.is_some() {}
            assert!(
                matches!(turn.take_result().unwrap().unwrap(), TurnStatus::ToolCalls { tool_calls, .. } if tool_calls[0].id == "call_provider")
            );
        }
        conversation.add(ConversationEntry::tool("call_provider", "evidence"));
        {
            let mut turn = agent.run_turn(&mut conversation, &cancel);
            while turn.next().await.is_some() {}
            turn.take_result().unwrap().unwrap();
        }
        let requests = provider.requests.lock().unwrap();
        let message = &requests[1][1];
        assert_eq!(
            serde_json::to_value(&message.reasoning_details).unwrap(),
            details
        );
        assert_eq!(message.tool_calls.as_ref().unwrap()[0].id, "call_provider");
        assert_eq!(
            requests[1][2].tool_call_id.as_deref(),
            Some("call_provider")
        );
    }

    #[tokio::test]
    async fn changing_the_system_prompt_drops_bound_thinking() {
        let provider = Arc::new(MockProvider::new(vec![
            vec![
                StreamEvent::ReasoningDetailsDelta(flashmind_types::ReasoningDetails::native(
                    flashmind_types::NativeReasoningFormat::Anthropic,
                    vec![
                        serde_json::json!({"type":"thinking","thinking":"plan","signature":"signed"}),
                    ],
                )),
                StreamEvent::ContentDelta("first answer".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
            vec![
                StreamEvent::ContentDelta("next answer".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
        ]));
        let mut agent = test_agent(provider.clone());
        let mut conversation = Conversation::with_system("original instructions");
        conversation.add(ConversationEntry::user("question"));
        let cancel = CancellationToken::new();
        {
            let mut turn = agent.run_turn(&mut conversation, &cancel);
            while turn.next().await.is_some() {}
            turn.take_result().unwrap().unwrap();
        }
        assert!(
            !conversation.to_messages_for_model(&agent.llm.model)[2]
                .reasoning_details
                .is_empty()
        );
        let mut restored: Conversation =
            serde_json::from_str(&serde_json::to_string(&conversation).unwrap()).unwrap();
        restored.set_compaction_context(&agent.llm, agent.tools.definitions());
        assert!(
            !restored.to_messages_for_model(&agent.llm.model)[2]
                .reasoning_details
                .is_empty()
        );
        restored.entries_mut()[1].set_content("edited question".into());
        assert!(
            restored.to_messages_for_model(&agent.llm.model)[2]
                .reasoning_details
                .is_empty()
        );
        let mut changed_tools = conversation.clone();
        changed_tools.set_compaction_context(
            &agent.llm,
            vec![ToolDefinition {
                name: "changed".into(),
                description: "New tool".into(),
                parameters: serde_json::json!({}),
                deferred: false,
            }],
        );
        assert!(
            changed_tools.to_messages_for_model(&agent.llm.model)[2]
                .reasoning_details
                .is_empty()
        );
        let mut changed_response = conversation.clone();
        if let EntryKind::Assistant { content, .. } = &mut changed_response.entries_mut()[2].kind {
            *content = "edited answer".into();
        }
        assert!(
            changed_response.to_messages_for_model(&agent.llm.model)[2]
                .reasoning_details
                .is_empty()
        );
        conversation.set_system("changed instructions");
        conversation.add(ConversationEntry::user("continue"));
        {
            let mut turn = agent.run_turn(&mut conversation, &cancel);
            while turn.next().await.is_some() {}
            turn.take_result().unwrap().unwrap();
        }
        assert!(
            provider.requests.lock().unwrap()[1][2]
                .reasoning_details
                .is_empty()
        );
    }

    #[tokio::test]
    async fn signed_continuations_keep_each_block_and_the_full_display_reply() {
        let responses = ["a", "b", "c"].into_iter().enumerate().map(|(index, text)| vec![
            StreamEvent::ReasoningDetailsDelta(serde_json::from_value(serde_json::json!([
                {"type":"reasoning.text","index":0,"text":text,"signature":format!("sig-{text}")}
            ])).unwrap()),
            StreamEvent::ContentDelta(text.into()),
            StreamEvent::Finished(if index < 2 { FinishReason::Length } else { FinishReason::Stop }),
            cut_usage(),
        ]).collect();
        let (events, conversation) = run_capped(responses).await;
        assert_eq!(assistant_texts(&conversation), ["a", "b", "c"]);
        for entry in conversation
            .entries()
            .iter()
            .filter(|entry| entry.is_assistant())
        {
            let details = serde_json::to_value(&entry.to_message().reasoning_details).unwrap();
            assert_eq!(details[0]["text"], entry.content());
            assert_eq!(details[0]["signature"], format!("sig-{}", entry.content()));
        }
        let model = test_agent(Arc::new(MockProvider::new(vec![]))).llm.model;
        let replay = conversation.to_messages_for_model(&model);
        assert_eq!(
            replay
                .iter()
                .filter(|message| !message.reasoning_details.is_empty())
                .count(),
            3
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, AgentEvent::Done(text) if text == "abc"))
        );
    }

    #[tokio::test]
    async fn signed_tool_continuations_keep_the_consumed_instructions() {
        for finish in [FinishReason::ToolCalls, FinishReason::Length] {
            let signed = |text: &str| {
                StreamEvent::ReasoningDetailsDelta(serde_json::from_value(serde_json::json!([
                {"type":"reasoning.text","index":0,"text":text,"signature":format!("sig-{text}")}
            ])).unwrap())
            };
            let (_, conversation) = run_capped(vec![
                vec![
                    signed("a"),
                    StreamEvent::ContentDelta("a".into()),
                    StreamEvent::Finished(FinishReason::Length),
                    cut_usage(),
                ],
                vec![
                    signed("b"),
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_example".into(),
                        name: "example".into(),
                    },
                    StreamEvent::ToolCallDelta {
                        index: 0,
                        arguments: "{}".into(),
                    },
                    StreamEvent::Finished(finish),
                    cut_usage(),
                ],
                vec![
                    signed("c"),
                    StreamEvent::ContentDelta("c".into()),
                    StreamEvent::Finished(FinishReason::Stop),
                ],
            ])
            .await;
            let model = test_agent(Arc::new(MockProvider::new(vec![]))).llm.model;
            let replay = conversation.to_messages_for_model(&model);
            assert_eq!(
                replay
                    .iter()
                    .filter(|message| !message.reasoning_details.is_empty())
                    .count(),
                3,
                "{finish:?}"
            );
        }
    }

    #[tokio::test]
    async fn continuations_with_and_without_reasoning_do_not_duplicate_text() {
        let (events, conversation) = run_capped(vec![
            vec![
                StreamEvent::ReasoningDelta("thinking".into()),
                StreamEvent::ContentDelta("a".into()),
                StreamEvent::Finished(FinishReason::Length),
                cut_usage(),
            ],
            vec![
                StreamEvent::ContentDelta("b".into()),
                StreamEvent::Finished(FinishReason::Length),
                cut_usage(),
            ],
            vec![
                StreamEvent::ContentDelta("c".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
        ])
        .await;
        assert_eq!(assistant_texts(&conversation), ["a", "bc"]);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, AgentEvent::Done(text) if text == "abc"))
        );
        assert_eq!(
            conversation
                .to_messages()
                .iter()
                .filter_map(|message| message.reasoning.as_deref())
                .collect::<Vec<_>>(),
            ["thinking"]
        );
    }

    #[tokio::test]
    async fn a_reply_cut_at_the_cap_is_continued_into_one_message() {
        let (events, conversation) = run_capped(vec![
            vec![
                StreamEvent::ContentDelta("| a | 1 |\n| b | ".into()),
                StreamEvent::Finished(FinishReason::Length),
                cut_usage(),
            ],
            vec![
                StreamEvent::ContentDelta("2 |".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
        ])
        .await;

        assert_eq!(assistant_texts(&conversation), ["| a | 1 |\n| b | 2 |"]);
        assert!(
            !conversation
                .entries()
                .iter()
                .any(|entry| entry.is_reminder())
        );
        assert!(events.iter().any(
            |event| matches!(event, AgentEvent::Done(text) if text == "| a | 1 |\n| b | 2 |")
        ));
    }

    #[tokio::test]
    async fn a_continued_reply_is_queued_whole_after_its_first_part_was_saved() {
        let provider = Arc::new(MockProvider::new(vec![vec![
            StreamEvent::ContentDelta("lo".into()),
            StreamEvent::Finished(FinishReason::Stop),
        ]]));
        let mut agent = test_agent(provider);
        let mut conversation = Conversation::new();
        conversation.track_saves();
        conversation.add(ConversationEntry::user("go"));
        conversation.add(ConversationEntry::assistant("Hel"));
        conversation.add(ConversationEntry::reminder(CONTINUE_NOTE));
        conversation.mark_saved();

        agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::Resume,
                None,
            )
            .collect::<Vec<_>>()
            .await;

        assert_eq!(assistant_texts(&conversation), ["Hello"]);
        let queued = conversation.take_unsaved();
        assert_eq!(queued[0].rewound(), Some(1));
        assert_eq!(queued[1].content(), "Hello");
    }

    #[tokio::test]
    async fn a_reply_the_cap_left_empty_is_written_on_the_next_call() {
        let (events, conversation) = run_capped(vec![
            vec![StreamEvent::Finished(FinishReason::Length), cut_usage()],
            vec![
                StreamEvent::ContentDelta("answer".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
        ])
        .await;

        assert_eq!(assistant_texts(&conversation), ["answer"]);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, AgentEvent::Done(text) if text == "answer"))
        );
    }

    #[tokio::test]
    async fn continuing_stops_after_the_limit() {
        let cut = |text: &str| {
            vec![
                StreamEvent::ContentDelta(text.into()),
                StreamEvent::Finished(FinishReason::Length),
                cut_usage(),
            ]
        };
        let (_, conversation) = run_capped(vec![cut("a"), cut("b"), cut("c"), cut("d")]).await;

        assert_eq!(assistant_texts(&conversation), ["abc"]);
    }

    #[tokio::test]
    async fn session_id_follows_turns_and_session_changes() {
        let provider = Arc::new(MockProvider::new(Vec::new()));
        let mut agent = test_agent(provider.clone());
        let mut conversation = Conversation::new();
        for session_id in ["example-session", "example-session", "another-session"] {
            agent.llm_mut().session_id = Some(session_id.parse().unwrap());
            agent
                .start(
                    &mut conversation,
                    CancellationToken::new(),
                    AgentInput::User {
                        content: "hello".into(),
                        context: None,
                        parts: None,
                    },
                    None,
                )
                .collect::<Vec<_>>()
                .await;
        }
        assert_eq!(
            *provider.sessions.lock().unwrap(),
            [
                Some("example-session".parse().unwrap()),
                Some("example-session".parse().unwrap()),
                Some("another-session".parse().unwrap())
            ],
        );
    }

    #[tokio::test]
    async fn test_simple_response() {
        use futures_util::StreamExt;

        let provider = Arc::new(MockProvider::new(vec![vec![
            StreamEvent::ContentDelta("Hello ".into()),
            StreamEvent::ContentDelta("world!".into()),
            StreamEvent::Finished(FinishReason::Stop),
        ]]));

        let mut agent = test_agent(provider);
        let mut conversation = Conversation::new();
        conversation.set_system("You are helpful");

        let mut deltas = String::new();
        let mut done_text = String::new();

        let s = agent.start(
            &mut conversation,
            CancellationToken::new(),
            AgentInput::User {
                content: "Hi".into(),
                context: None,
                parts: None,
            },
            None,
        );
        tokio::pin!(s);
        while let Some(ev) = s.next().await {
            match ev {
                AgentEvent::TextDelta(d) => deltas.push_str(&d),
                AgentEvent::Done(t) => done_text = t,
                _ => {}
            }
        }

        assert_eq!(deltas, "Hello world!");
        assert_eq!(done_text, "Hello world!");
    }

    #[tokio::test]
    async fn model_turn_forwards_background_usage_and_keeps_parent_context_separate() {
        use flashmind_types::TokenUsage;
        use tokio::sync::mpsc;

        let (sender, receiver) = mpsc::unbounded_channel();
        sender
            .send(AgentEvent::SpawnedEvent {
                id: "worker".into(),
                task: "Example task".into(),
                model: None,
                event: Box::new(AgentEvent::Usage(TokenUsage {
                    prompt_tokens: 500,
                    completion_tokens: 10,
                    total_tokens: 510,
                    cache_read_tokens: 400,
                    ..Default::default()
                })),
            })
            .unwrap();
        drop(sender);
        let provider = Arc::new(MockProvider::new(vec![vec![
            StreamEvent::ContentDelta("Done.".into()),
            StreamEvent::Usage(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 1,
                total_tokens: 11,
                ..Default::default()
            }),
            StreamEvent::Finished(FinishReason::Stop),
        ]]));
        let mut agent = Agent::builder(provider)
            .background_events(receiver)
            .build_sync();
        let mut conversation = Conversation::new();
        let cancel = CancellationToken::new();
        let mut turn = agent.run_turn(&mut conversation, &cancel);
        let mut background_count = 0;
        while let Some(event) = turn.next().await {
            if let AgentEvent::SpawnedEvent { event, .. } = event {
                assert!(
                    matches!(*event, AgentEvent::Usage(usage) if usage.cache_read_tokens == 400)
                );
                background_count += 1;
            }
        }
        let result = turn.take_result().unwrap().unwrap();
        assert_eq!(background_count, 1);
        assert_eq!(result.content_and_usage().1.prompt_tokens, 10);
    }

    #[tokio::test]
    async fn start_emits_usage_once_per_request_including_empty_reply_retry() {
        use flashmind_types::TokenUsage;

        let response = |text: &str| {
            vec![
                StreamEvent::ContentDelta(text.into()),
                StreamEvent::Usage(TokenUsage {
                    prompt_tokens: 10,
                    completion_tokens: 1,
                    total_tokens: 11,
                    ..Default::default()
                }),
                StreamEvent::Finished(FinishReason::Stop),
            ]
        };
        let provider = Arc::new(MockProvider::new(vec![response(""), response("Done.")]));
        let mut agent = test_agent(provider);
        let mut conversation = Conversation::new();
        let events = agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::user("Example"),
                None,
            )
            .collect::<Vec<_>>()
            .await;
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::Usage(_)))
                .count(),
            2
        );
        assert!(matches!(events.last(), Some(AgentEvent::Done(text)) if text == "Done."));
    }

    #[tokio::test(start_paused = true)]
    async fn repeated_midstream_disconnects_preserve_completed_tools() {
        use std::io::{Error as IoError, ErrorKind};

        use flashmind_types::{LlmError, LlmErrorKind, Message, Role};

        #[derive(Default)]
        struct DisconnectingProvider {
            requests: Mutex<Vec<Vec<Message>>>,
        }

        #[async_trait]
        impl LlmProvider for DisconnectingProvider {
            fn name(&self) -> &str {
                "mock"
            }

            fn provider(&self) -> Provider {
                Provider::Ollama
            }

            fn complete(&self, request: CompletionRequest) -> CompletionStream {
                let mut requests = self.requests.lock().unwrap();
                let attempt = requests.len();
                requests.push(request.messages);
                let tool_call = || {
                    vec![
                        Ok(StreamEvent::ToolCallStart {
                            index: 0,
                            id: "call-example".into(),
                            name: "record".into(),
                        }),
                        Ok(StreamEvent::ToolCallDelta {
                            index: 0,
                            arguments: "{}".into(),
                        }),
                    ]
                };
                let events = match attempt {
                    0 => {
                        let mut events = tool_call();
                        events.push(Ok(StreamEvent::Finished(FinishReason::ToolCalls)));
                        events
                    }
                    1 => vec![Err(LlmError::new(
                        LlmErrorKind::StreamError,
                        "example error: Request failed: connection closed",
                    )
                    .into())],
                    2 => {
                        let mut events = vec![
                            Ok(StreamEvent::ReasoningDelta("unfinished thought".into())),
                            Ok(StreamEvent::ContentDelta("unfinished reply".into())),
                        ];
                        events.extend(tool_call());
                        events.push(Err(IoError::new(
                            ErrorKind::ConnectionReset,
                            "connection reset",
                        )
                        .into()));
                        events
                    }
                    3 => vec![Ok(StreamEvent::ContentDelta(
                        "another partial reply".into(),
                    ))],
                    4 => vec![
                        Ok(StreamEvent::ContentDelta(
                            "partial reply before timeout".into(),
                        )),
                        Err(IoError::new(ErrorKind::TimedOut, "connection timed out").into()),
                    ],
                    5 => vec![
                        Ok(StreamEvent::ContentDelta("Recovered.".into())),
                        Ok(StreamEvent::Finished(FinishReason::Stop)),
                    ],
                    _ => panic!("Unexpected request after recovery"),
                };
                Box::pin(futures_util::stream::iter(events))
            }
        }

        let provider = Arc::new(DisconnectingProvider::default());
        let mut agent = test_agent(provider.clone());
        let overlap = Arc::new(Overlap::default());
        agent.tools_mut().register(Arc::new(Slow {
            name: "record",
            concurrent: false,
            asks: false,
            overlap: overlap.clone(),
        }));
        let mut conversation = Conversation::new();
        let events = agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::user("Example"),
                None,
            )
            .collect::<Vec<_>>()
            .await;

        assert!(matches!(events.last(), Some(AgentEvent::Done(text)) if text == "Recovered."));
        assert_eq!(overlap.ran.lock().unwrap().as_slice(), ["record"]);
        assert_eq!(assistant_texts(&conversation), ["", "Recovered."]);
        let statuses: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::Status(status) => Some(status),
                _ => None,
            })
            .collect();
        assert_eq!(statuses.len(), 4);
        for (status, delay) in statuses.iter().zip([2, 4, 8, 16]) {
            assert!(status.contains(&format!("Retrying in {delay}s")));
        }
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 6);
        let retries: Vec<_> = requests[1..]
            .iter()
            .map(|messages| {
                messages
                    .iter()
                    .map(|message| {
                        let mut message = serde_json::to_value(message).unwrap();
                        message.as_object_mut().unwrap().remove("timestamp");
                        message
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        assert!(retries.windows(2).all(|pair| pair[0] == pair[1]));
        assert!(requests[1].iter().any(|message| message.role == Role::Tool));
    }

    #[tokio::test(start_paused = true)]
    async fn successful_response_resets_stream_retries() {
        let mut responses = vec![vec![]; 8];
        responses.push(vec![
            StreamEvent::ContentDelta("First part. ".into()),
            StreamEvent::Finished(FinishReason::Length),
        ]);
        responses.extend(vec![vec![]; 8]);
        responses.push(vec![
            StreamEvent::ContentDelta("Done.".into()),
            StreamEvent::Finished(FinishReason::Stop),
        ]);
        let provider = Arc::new(MockProvider::new(responses));
        let mut agent = test_agent(provider.clone());
        let mut conversation = Conversation::new();
        let events = agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::user("Example"),
                None,
            )
            .collect::<Vec<_>>()
            .await;

        assert!(
            matches!(events.last(), Some(AgentEvent::Done(text)) if text == "First part. Done.")
        );
        assert_eq!(provider.sessions.lock().unwrap().len(), 18);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::Status(_)))
                .count(),
            16
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::Error(_)))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_content_filtered_empty_reply_is_reported_once_and_not_retried() {
        let provider = Arc::new(MockProvider::new(vec![vec![StreamEvent::Finished(
            FinishReason::ContentFilter,
        )]]));
        let mut agent = test_agent(provider.clone());
        let mut conversation = Conversation::new();
        let events = agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::user("Example"),
                None,
            )
            .collect::<Vec<_>>()
            .await;

        assert_eq!(provider.sessions.lock().unwrap().len(), 1);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::Status(_)))
        );
        assert!(matches!(
            events.last(),
            Some(AgentEvent::Error(message)) if message.contains("content_filter")
        ));
    }

    /// Drive one turn with a mock provider reporting `prompt_tokens` and return
    /// whether the proactive (reserve-based) trigger fired `CompactionNeeded`.
    async fn ran_compaction_at(
        context_window: u32,
        reserve_tokens: u32,
        prompt_tokens: u32,
    ) -> bool {
        ran_compaction_with_limit(context_window, reserve_tokens, None, prompt_tokens).await
    }

    async fn ran_compaction_with_limit(
        context_window: u32,
        reserve_tokens: u32,
        compact_at_tokens: Option<u32>,
        prompt_tokens: u32,
    ) -> bool {
        use flashmind_types::TokenUsage;
        use futures_util::StreamExt;

        let provider = Arc::new(MockProvider::new(vec![vec![
            StreamEvent::ContentDelta("ok".into()),
            StreamEvent::Usage(TokenUsage {
                prompt_tokens,
                completion_tokens: 1,
                total_tokens: prompt_tokens + 1,
                ..Default::default()
            }),
            StreamEvent::Finished(FinishReason::Stop),
        ]]));

        let mut agent = test_agent(provider);
        agent.auto_compact = false; // yield CompactionNeeded instead of compacting
        agent.context_window = context_window;
        agent.reserve_tokens = reserve_tokens;
        agent.compact_at_tokens = compact_at_tokens;

        let mut conversation = Conversation::new();
        conversation.set_system("sys");

        let s = agent.start(
            &mut conversation,
            CancellationToken::new(),
            AgentInput::User {
                content: "hi".into(),
                context: None,
                parts: None,
            },
            None,
        );
        tokio::pin!(s);
        let mut compaction_needed = false;
        while let Some(ev) = s.next().await {
            if matches!(ev, AgentEvent::CompactionNeeded { .. }) {
                compaction_needed = true;
            }
        }
        compaction_needed
    }

    #[test]
    fn tool_results_count_toward_compaction_after_a_tool_round() {
        let mut agent = test_agent(Arc::new(MockProvider::new(vec![])));
        agent.context_window = 100_000;
        agent.reserve_tokens = 20_000;
        agent.compact_at_tokens = None;
        let usage = TurnUsage {
            prompt_tokens: 70_000,
            completion_tokens: 1_000,
            ..Default::default()
        };
        let small = [ConversationEntry::tool("c1", "ok")];
        // 20k tokens of output at 2 chars per token.
        let large = [ConversationEntry::tool("c1", "x".repeat(40_000))];

        assert_eq!(agent.compaction_due_after_tools(&usage, &small), None);
        assert_eq!(
            agent.compaction_due_after_tools(&usage, &large),
            Some(91_000)
        );
        agent.auto_compact = false;
        assert_eq!(agent.compaction_due_after_tools(&usage, &large), None);
    }

    #[test]
    fn override_beats_the_configured_limit_for_the_trigger() {
        let mut agent = test_agent(Arc::new(MockProvider::new(vec![])));
        agent.context_window = 200_000;
        agent.context_window_known = true;
        agent.reserve_tokens = 10_000;
        agent.compact_at_tokens = Some(50_000);
        assert_eq!(agent.compaction_trigger_tokens(), 50_000);

        agent.compaction_override = Some(CompactionOverride::Tokens(120_000));
        assert_eq!(agent.compaction_trigger_tokens(), 120_000);
        agent.compaction_override = Some(CompactionOverride::Percent(70));
        assert_eq!(agent.compaction_trigger_tokens(), 140_000);
        // Never later than the model's own trigger.
        agent.compaction_override = Some(CompactionOverride::Percent(100));
        assert_eq!(agent.compaction_trigger_tokens(), 190_000);
        agent.compaction_override = Some(CompactionOverride::Tokens(900_000));
        assert_eq!(agent.compaction_trigger_tokens(), 190_000);
    }

    #[test]
    fn percent_with_an_unknown_window_keeps_the_existing_trigger() {
        let mut agent = test_agent(Arc::new(MockProvider::new(vec![])));
        agent.compact_at_tokens = Some(50_000);
        agent.compaction_override = Some(CompactionOverride::Percent(10));
        assert!(!agent.context_window_known);
        assert_eq!(agent.compaction_trigger_tokens(), 50_000);
        agent.apply_features(ModelCapabilities::default(), Some(1_000_000));
        assert_eq!(agent.compaction_trigger_tokens(), 100_000);
    }

    #[test]
    fn override_decides_whether_the_agent_compacts() {
        let mut agent = test_agent(Arc::new(MockProvider::new(vec![])));
        agent.auto_compact = false;
        assert!(!agent.auto_compact());
        agent.compaction_override = Some(CompactionOverride::Tokens(1_000));
        assert!(agent.auto_compact());
        agent.auto_compact = true;
        agent.compaction_override = Some(CompactionOverride::Off);
        assert!(!agent.auto_compact());
        let usage = TurnUsage {
            prompt_tokens: u32::MAX / 2,
            ..Default::default()
        };
        assert_eq!(agent.compaction_due_after_tools(&usage, &[]), None);
    }

    #[tokio::test]
    async fn reserve_tokens_is_primary_trigger() {
        // window 128k, reserve 16k → threshold = max(111_616, floor 102_400) = 111_616.
        assert!(ran_compaction_at(128_000, 16_384, 112_000).await);
        // Between the floor and the reserve-based threshold: no trigger.
        assert!(!ran_compaction_at(128_000, 16_384, 111_000).await);
    }

    #[tokio::test]
    async fn compact_threshold_is_floor_for_small_windows() {
        // window 8k, reserve 16k → reserve_based saturates to 0; floor 0.8*8k=6_400 wins.
        assert!(ran_compaction_at(8_000, 16_384, 6_500).await);
        assert!(!ran_compaction_at(8_000, 16_384, 6_000).await);
    }

    #[tokio::test]
    async fn token_limit_moves_the_trigger_earlier_but_never_later() {
        assert!(ran_compaction_with_limit(128_000, 16_384, Some(50_000), 60_000).await);
        assert!(!ran_compaction_with_limit(128_000, 16_384, Some(50_000), 40_000).await);
        // A limit past the reserve-based trigger cannot overflow the window.
        assert!(ran_compaction_with_limit(128_000, 16_384, Some(500_000), 112_000).await);
    }

    #[tokio::test]
    async fn test_cancel_on_drop() {
        use futures_util::StreamExt;

        let provider = Arc::new(MockProvider::new(vec![vec![
            StreamEvent::ContentDelta("Hello".into()),
            StreamEvent::Finished(FinishReason::Stop),
        ]]));

        let mut agent = test_agent(provider);
        let mut conversation = Conversation::new();

        let cancel_token = CancellationToken::new();
        {
            let s = agent.start(
                &mut conversation,
                cancel_token.clone(),
                AgentInput::User {
                    content: "Hi".into(),
                    context: None,
                    parts: None,
                },
                None,
            );
            tokio::pin!(s);
            // Poll once to enter the stream body (creates CancelOnDrop guard),
            // then drop without consuming.
            let _ = s.next().await;
        }
        // Dropping the stream cancels the agent's child token, not the parent.
        // The parent should remain alive for reuse.
        assert!(!cancel_token.is_cancelled());
    }

    #[tokio::test]
    async fn test_conversation_persists_across_turns() {
        use futures_util::StreamExt;

        let provider = Arc::new(MockProvider::new(vec![
            vec![
                StreamEvent::ContentDelta("First".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
            vec![
                StreamEvent::ContentDelta("Second".into()),
                StreamEvent::Finished(FinishReason::Stop),
            ],
        ]));

        let mut agent = test_agent(provider);
        let mut conversation = Conversation::new();

        {
            let s = agent.start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::User {
                    content: "Turn 1".into(),
                    context: None,
                    parts: None,
                },
                None,
            );
            tokio::pin!(s);
            while s.next().await.is_some() {}
        }

        let entries_after_first = conversation.entries().len();
        assert!(entries_after_first >= 2);

        {
            let s = agent.start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::User {
                    content: "Turn 2".into(),
                    context: None,
                    parts: None,
                },
                None,
            );
            tokio::pin!(s);
            while s.next().await.is_some() {}
        }

        assert!(conversation.entries().len() > entries_after_first);
    }

    #[test]
    fn builder_minimal() {
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![]));
        let _agent = Agent::builder(provider).build_sync();
    }

    #[test]
    fn builder_with_tools() {
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![]));
        let tools = ToolRegistry::new();
        let agent = Agent::builder(provider).tools(tools).build_sync();
        assert!(agent.tools().list().is_empty());
    }

    #[test]
    fn builder_with_custom_llm() {
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![]));
        let llm = AgentLlmConfig {
            model: "anthropic:claude-sonnet-4-20250514".parse().unwrap(),
            max_tokens: Some(4096),
            reasoning: ReasoningLevel::Medium,
            reasoning_summary: None,
            sampling: SamplingParams {
                temperature: Some(dec!(0.3)),
                ..Default::default()
            },
            user: None,
            provider_preferences: None,
            session_id: None,
        };
        let agent = Agent::builder(provider).llm(llm).build_sync();
        assert_eq!(agent.llm().sampling.temperature, Some(dec!(0.3)));
        assert_eq!(agent.llm().max_tokens, Some(4096));
    }

    #[test]
    fn builder_default_llm_uses_provider() {
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![]));
        let agent = Agent::builder(provider).build_sync();
        assert_eq!(agent.llm().model.provider, Provider::Ollama);
    }

    #[test]
    fn builder_keeps_workspace_root() {
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![]));
        let agent = Agent::builder(provider)
            .working_dir("workspace")
            .build_sync();
        assert_eq!(agent.working_dir(), Some(Path::new("workspace")));
    }

    #[tokio::test]
    async fn builder_agent_runs() {
        use futures_util::StreamExt;

        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![vec![
            StreamEvent::ContentDelta("Built!".into()),
            StreamEvent::Finished(FinishReason::Stop),
        ]]));

        let mut agent = Agent::builder(provider).build_sync();
        let mut conversation = Conversation::new();

        let mut done_text = String::new();
        let s = agent.start(
            &mut conversation,
            CancellationToken::new(),
            AgentInput::user("Hi"),
            None,
        );
        tokio::pin!(s);
        while let Some(ev) = s.next().await {
            if let AgentEvent::Done(t) = ev {
                done_text = t;
            }
        }
        assert_eq!(done_text, "Built!");
    }

    #[test]
    fn check_iteration_limits_allows_normal() {
        let mut conversation = Conversation::new();
        let result = check_iteration_limits(&mut conversation, Some(100), Some(90), 1);
        assert!(result.is_ok());
    }

    #[test]
    fn check_iteration_limits_warns_at_threshold() {
        let mut conversation = Conversation::new();
        let result = check_iteration_limits(&mut conversation, Some(100), Some(90), 90);
        assert!(result.is_ok());
        let has_warning = conversation.entries().iter().any(|e| e.is_user());
        assert!(has_warning);
    }

    #[test]
    fn check_iteration_limits_aborts_at_max() {
        let mut conversation = Conversation::new();
        let result = check_iteration_limits(&mut conversation, Some(100), Some(90), 101);
        assert!(result.is_err());
    }

    #[test]
    fn check_iteration_limits_no_limit() {
        let mut conversation = Conversation::new();
        let result = check_iteration_limits(&mut conversation, None, None, 9999);
        assert!(result.is_ok());
    }
    #[tokio::test]
    async fn workspace_switch_applies_before_the_next_call_without_changing_other_agents() {
        struct WorkspaceTool;
        #[async_trait]
        impl Tool for WorkspaceTool {
            fn name(&self) -> &str {
                "workspace"
            }
            fn description(&self) -> &str {
                "Test workspace switching"
            }
            fn parameters(&self) -> serde_json::Value {
                serde_json::json!({"type":"object"})
            }
            fn concurrent(&self) -> bool {
                false
            }
            async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
                let result = ToolResult::success(
                    ctx.tool_call_id,
                    ctx.working_dir.unwrap().display().to_string(),
                );
                Ok(match ctx.args["path"].as_str() {
                    Some(path) => result.with_working_dir(PathBuf::from(path)),
                    None => result,
                })
            }
        }
        let root = PathBuf::from("/srv/project");
        let target = root.join(".worktrees/task");
        let mut reply = Vec::new();
        for (index, (id, args)) in [
            ("switch", serde_json::json!({"path":target})),
            ("read", serde_json::json!({})),
        ]
        .into_iter()
        .enumerate()
        {
            reply.push(StreamEvent::ToolCallStart {
                index,
                id: id.into(),
                name: "workspace".into(),
            });
            reply.push(StreamEvent::ToolCallDelta {
                index,
                arguments: args.to_string(),
            });
        }
        reply.push(StreamEvent::Finished(FinishReason::ToolCalls));
        let provider = Arc::new(MockProvider::new(vec![reply]));
        let mut agent = test_agent(provider.clone());
        agent.set_working_dir(root.clone());
        agent.allow_parallel_tool_calls = true;
        agent.tools_mut().register(Arc::new(WorkspaceTool));
        let mut other = test_agent(provider);
        other.set_working_dir(root.clone());
        let mut conversation = Conversation::new();
        let events = agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::user("Switch and read"),
                None,
            )
            .collect::<Vec<_>>()
            .await;
        assert_eq!(agent.working_dir(), Some(target.as_path()));
        assert_eq!(other.working_dir(), Some(root.as_path()));
        let outputs: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolResult { name, output, .. } if name == "workspace" => {
                    Some(output.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(outputs, [root.to_str().unwrap(), target.to_str().unwrap()]);
        let workspace_note = conversation
            .entries()
            .iter()
            .position(|entry| {
                entry.is_developer() && entry.content().contains(target.to_str().unwrap())
            })
            .unwrap();
        let last_tool = conversation
            .entries()
            .iter()
            .rposition(|entry| matches!(entry.kind, EntryKind::Tool { .. }))
            .unwrap();
        assert!(
            workspace_note > last_tool,
            "Workspace context must follow all tool responses"
        );
    }
}
