//! Tool trait, registry, context, and result types for agent function calling.
//!
//! # Key types
//!
//! | Type | Role |
//! |------|------|
//! | [`Tool`] | Trait for tools callable by the agent (name, description, params, execute) |
//! | [`ToolRegistry`] | Registry of available tools with aliases |
//! | [`ToolContext`] | Per-invocation context passed to `execute()` |
//! | [`ToolResult`] | Result of a tool execution returned to the LLM |
//! | [`FileDiff`] | A file diff produced by a tool |
//! | [`ForbiddenCmd`] | Command restriction pattern (regex-based) |
//! | [`ToolGate`] | Host check every call passes before it runs |

use async_trait::async_trait;
use futures_util::future::BoxFuture;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tempfile::TempDir;
use tokio::fs::OpenOptions;
use tokio::io::AsyncWriteExt;
use tokio::sync::OnceCell;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::llm::{ToolDefinition, ToolNamespace};
use crate::{AgentLlmConfig, ContentPart, LlmProvider};

// ---------------------------------------------------------------------------
// ForbiddenCmd
// ---------------------------------------------------------------------------

/// A forbidden command configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForbiddenCmd {
    /// Regex pattern to match against the full command line (command + args).
    pub command: String,
    /// Reason shown to user when blocked.
    pub reason: String,
    /// If true, inject a warning message and let the LLM reconsider instead of rejecting.
    /// Like tool-aware RAG, this will retry the turn with additional context.
    #[serde(default)]
    pub reconsider: bool,
}

impl ForbiddenCmd {
    /// Validate the forbidden command config.
    pub fn validate(&self) -> std::result::Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if self.command.is_empty() {
            errors.push("forbidden command name cannot be empty".to_string());
        }
        if regex::Regex::new(&self.command).is_err() {
            errors.push(format!("invalid regex for name: '{}'", self.command));
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

// ---------------------------------------------------------------------------
// Command allow-list
// ---------------------------------------------------------------------------

/// Trait for checking whether a command is allowed to execute.
///
/// Implementations live in the app layer; tools receive this as
/// `Arc<dyn CommandAllowList>`. When no allow-list is set (e.g. in tests
/// or desktop), all commands execute freely.
pub trait CommandAllowList: Send + Sync {
    /// Check whether a command is pre-approved (permanent config or session).
    fn is_allowed(&self, command: &str) -> bool;

    /// Record a session-level approval pattern (glob-style).
    ///
    /// The `pattern` argument expects a glob-style string (e.g. `"git commit -m '*'"`,
    /// `"cargo build"`). Patterns are matched against the full command line at execution time.
    fn add_session_pattern(&self, pattern: &str);
}

// ---------------------------------------------------------------------------
// ToolGate
// ---------------------------------------------------------------------------

/// A host's check on every tool call, made where the registry executes it.
///
/// A registry with a gate asks it before each call. Sub-agents get the
/// gate of the registry they are given, or their manager's, so the same
/// rules hold for every agent the host runs.
#[async_trait]
pub trait ToolGate: Send + Sync {
    /// Decide about `call` before it runs.
    async fn check(&self, call: &crate::ToolCall) -> GateDecision;
}

/// What a [`ToolGate`] decides about one call.
pub enum GateDecision {
    /// Run it.
    Allow,
    /// Do not run it; the reason is the call's result.
    Deny(String),
    /// Ask someone and wait for the answer. Only this call waits.
    Ask(GateAsk),
}

/// A question a gate asked, and how long the call waits for its answer.
pub struct GateAsk {
    /// Resolves to the answer, such as a oneshot the host completes.
    pub answer: BoxFuture<'static, GateAnswer>,
    /// A call left unanswered this long is refused.
    pub timeout: Duration,
}

/// The answer to a [`GateAsk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateAnswer {
    Allow,
    /// Refused; the reason is the call's result.
    Deny(String),
}

impl std::fmt::Debug for GateDecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Allow => f.write_str("Allow"),
            Self::Deny(reason) => f.debug_tuple("Deny").field(reason).finish(),
            Self::Ask(ask) => f
                .debug_struct("Ask")
                .field("timeout", &ask.timeout)
                .finish(),
        }
    }
}

// ---------------------------------------------------------------------------
// InterruptPayload
// ---------------------------------------------------------------------------

/// Typed payload for [`ToolResult::Interrupt`].
///
/// Tools define concrete structs implementing this trait. The CLI/UI layer
/// downcasts via [`as_any`](Self::as_any) to handle each type specifically.
pub trait InterruptPayload: Send + Sync + std::fmt::Debug {
    /// Downcast support — return `self` as `&dyn Any`.
    fn as_any(&self) -> &dyn Any;

    /// Human-readable description of the interrupt, used as the tool result
    /// string in the conversation so the LLM knows what happened.
    fn display_output(&self) -> String;
}

// ---------------------------------------------------------------------------
// FileDiff
// ---------------------------------------------------------------------------

/// A web source attached to a tool result (e.g. search result link).
///
/// Used by search tools to provide attribution URLs alongside results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Source {
    /// URL of the source page.
    pub url: String,
    /// Optional human-readable title of the source.
    pub title: Option<String>,
}

/// A single line in a unified diff output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DiffLine {
    /// A line that was added to the file.
    Added { line: u64, content: String },
    /// A line that was removed from the file.
    Removed { line: u64, content: String },
    /// An unchanged context line surrounding the actual changes.
    /// Provides locality so a reviewer can see *where* the edit landed.
    Context { line: u64, content: String },
}

/// A file diff produced by a tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileDiff {
    /// Absolute or relative path to the modified file.
    pub path: String,
    /// List of added/removed lines that make up this diff.
    pub diff: Vec<DiffLine>,
}

// ---------------------------------------------------------------------------
// ToolResult (tool execution result — distinct from message::ToolResult)
// ---------------------------------------------------------------------------

/// Result of a tool execution, returned by [`Tool::execute`] and fed back to
/// the LLM as a `"role": "tool"` message.
///
/// Three variants cover the full lifecycle of a tool call:
///
/// - **`Success`** — The tool ran without error. The `output` field contains
///   the text payload sent back to the model. Optional `sources` (URLs the
///   agent can cite) and `diffs` (unified diffs for file-mutating tools) may
///   be attached.
/// - **`Failure`** — The tool encountered an error (invalid arguments, I/O
///   failure, etc.). The `output` field carries a human- and LLM-readable
///   error description. Unlike `Success`, no sources or diffs are included.
/// - **`Interrupt`** — The tool needs user interaction before continuing
///   (e.g. plan approval, choice picker). The agent loop should halt and
///   surface the `output` (structured as JSON) to the caller for handling.
///
/// # Construction helpers
///
/// Prefer the associated constructors on the `impl` block rather than building
/// variants directly:
///
/// ```ignore
/// use flashmind_types::tool::ToolResult;
///
/// // Basic success
/// ToolResult::success(call_id, "file written")
///
/// // Failure with error message
/// ToolResult::failure(call_id, "permission denied")
///
/// // Success with file diffs attached
/// ToolResult::success_with_diffs(call_id, "replaced", vec![diff])
///
/// // Interrupt for interactive prompt
/// ToolResult::interrupt(call_id, Arc::new(MyPayload { ... }))
///
/// // Chain .with_sources() onto any Success
/// ToolResult::success(call_id, results).with_sources(srcs)
/// ```
///
/// # Relation to [`message::ToolResult`](crate::message::ToolResult)
///
/// This type lives in the *tool* module and represents the raw outcome of
/// executing a tool. It is converted into a [`Message`](crate::message::Message)
/// with `role: "tool"` (via [`AgentEvent::ToolResult`](crate::event::AgentEvent::ToolResult))
/// before being appended to the conversation history sent to the LLM.
#[derive(Clone)]
pub enum ToolResult {
    /// Tool executed successfully.
    Success {
        tool_call_id: String,
        content: Vec<ContentPart>,
        sources: Vec<Source>,
        diffs: Vec<FileDiff>,
        /// New agent working directory after a successful workspace switch.
        working_dir: Option<PathBuf>,
        /// Local files the result shows, such as an image it read or made.
        files: Vec<PathBuf>,
        /// The complete output this result's text was cut from.
        full_output: Option<Arc<str>>,
    },
    /// Tool execution failed.
    Failure {
        tool_call_id: String,
        content: Vec<ContentPart>,
        /// The complete output this result's text was cut from.
        full_output: Option<Arc<str>>,
    },
    /// The agent loop should stop and return this result to the caller for
    /// interactive handling. The typed payload is downcast by the caller to
    /// determine the interrupt kind.
    Interrupt {
        tool_call_id: String,
        payload: Arc<dyn InterruptPayload>,
    },
}

impl std::fmt::Debug for ToolResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Success { tool_call_id, .. } => f
                .debug_struct("Success")
                .field("tool_call_id", tool_call_id)
                .field("output", &self.output())
                .finish(),
            Self::Failure { tool_call_id, .. } => f
                .debug_struct("Failure")
                .field("tool_call_id", tool_call_id)
                .field("output", &self.output())
                .finish(),
            Self::Interrupt {
                tool_call_id,
                payload,
            } => f
                .debug_struct("Interrupt")
                .field("tool_call_id", tool_call_id)
                .field("output", &payload.display_output())
                .finish(),
        }
    }
}

impl ToolResult {
    /// Create a basic success result with no sources or diffs.
    pub fn success(tool_call_id: &str, output: impl Into<String>) -> Self {
        Self::success_with_content(
            tool_call_id,
            vec![ContentPart::Text {
                text: output.into(),
            }],
        )
    }

    /// Create a successful result containing ordered text and media parts.
    pub fn success_with_content(tool_call_id: &str, content: Vec<ContentPart>) -> Self {
        Self::Success {
            tool_call_id: tool_call_id.into(),
            content,
            sources: Vec::new(),
            diffs: Vec::new(),
            working_dir: None,
            files: Vec::new(),
            full_output: None,
        }
    }

    /// Append content to a successful result, preserving its order.
    pub fn with_parts(mut self, parts: Vec<ContentPart>) -> Self {
        if let Self::Success { content, .. } = &mut self {
            content.extend(parts);
        }
        self
    }

    /// Return the ordered content of a completed tool call.
    pub fn content(&self) -> &[ContentPart] {
        match self {
            Self::Success { content, .. } | Self::Failure { content, .. } => content,
            Self::Interrupt { .. } => &[],
        }
    }

    /// Append text to a completed result.
    pub fn append_text(&mut self, text: &str) {
        match self {
            Self::Success { content, .. } | Self::Failure { content, .. } => {
                match content.last_mut() {
                    Some(ContentPart::Text { text: last }) => last.push_str(text),
                    _ => content.push(ContentPart::Text {
                        text: text.to_owned(),
                    }),
                }
            }
            Self::Interrupt { .. } => {}
        }
    }

    /// Insert text before the content of a completed result.
    pub fn prepend_text(&mut self, text: &str) {
        match self {
            Self::Success { content, .. } | Self::Failure { content, .. } => {
                match content.first_mut() {
                    Some(ContentPart::Text { text: first }) => first.insert_str(0, text),
                    _ => content.insert(
                        0,
                        ContentPart::Text {
                            text: text.to_owned(),
                        },
                    ),
                }
            }
            Self::Interrupt { .. } => {}
        }
    }

    /// Create a failure result with an error message.
    pub fn failure(tool_call_id: &str, output: impl Into<String>) -> Self {
        Self::failure_with_content(
            tool_call_id,
            vec![ContentPart::Text {
                text: output.into(),
            }],
        )
    }

    /// Create a failed result containing ordered text and media parts.
    pub fn failure_with_content(tool_call_id: &str, content: Vec<ContentPart>) -> Self {
        Self::Failure {
            tool_call_id: tool_call_id.into(),
            content,
            full_output: None,
        }
    }

    /// Create a success result that includes file diffs for tools that
    /// mutate content (file write, text replace, etc.).
    pub fn success_with_diffs(
        tool_call_id: &str,
        output: impl Into<String>,
        diffs: Vec<FileDiff>,
    ) -> Self {
        let mut result = Self::success(tool_call_id, output);
        if let Self::Success { diffs: slot, .. } = &mut result {
            *slot = diffs;
        }
        result
    }

    /// Create an interrupt result that pauses the agent loop for interactive
    /// user handling (command approval, OAuth, etc.).
    ///
    /// NOTE: the agent turn ends without a tool result in the conversation,
    /// leaving a dangling tool call. Callers must add a `ConversationEntry::tool`
    /// with the same `tool_call_id` after handling the interrupt.
    pub fn interrupt(tool_call_id: &str, payload: Arc<dyn InterruptPayload>) -> Self {
        Self::Interrupt {
            tool_call_id: tool_call_id.into(),
            payload,
        }
    }

    /// Attach source URLs to a `Success` result. Returns `self` unchanged if
    /// the variant is not `Success`.
    ///
    /// This is designed for method chaining:
    /// ```ignore
    /// ToolResult::success(id, "results").with_sources(srcs)
    /// ```
    pub fn with_sources(mut self, sources: Vec<Source>) -> Self {
        if let Self::Success {
            sources: ref mut s, ..
        } = self
        {
            *s = sources;
        }
        self
    }

    /// Change this agent's working directory after the call succeeds.
    /// Tools returning this effect must set `concurrent()` to false.
    pub fn with_working_dir(mut self, path: PathBuf) -> Self {
        if let Self::Success { working_dir, .. } = &mut self {
            *working_dir = Some(path);
        }
        self
    }

    /// Name the local files a `Success` result shows, such as an image the
    /// tool read or generated, so a client can display them.
    pub fn with_files(mut self, paths: Vec<PathBuf>) -> Self {
        if let Self::Success { files, .. } = &mut self {
            files.extend(paths);
        }
        self
    }

    /// Keep `output` as the complete output this result's text was cut
    /// from. The registry saves it to a file and ends the result with that
    /// file's path, as it does for output over the tool's limits.
    pub fn with_full_output(mut self, output: String) -> Self {
        if let Self::Success { full_output, .. } | Self::Failure { full_output, .. } = &mut self {
            *full_output = Some(output.into());
        }
        self
    }

    /// Remove and return the complete output kept by [`Self::with_full_output`].
    fn take_full_output(&mut self) -> Option<Arc<str>> {
        match self {
            Self::Success { full_output, .. } | Self::Failure { full_output, .. } => {
                full_output.take()
            }
            Self::Interrupt { .. } => None,
        }
    }

    /// The local files a successful result shows.
    pub fn files(&self) -> &[PathBuf] {
        match self {
            Self::Success { files, .. } => files,
            _ => &[],
        }
    }

    /// Working directory selected by a successful tool call.
    pub fn working_dir(&self) -> Option<&Path> {
        match self {
            Self::Success { working_dir, .. } => working_dir.as_deref(),
            _ => None,
        }
    }

    /// Return the tool call ID echoed from the original invocation.
    pub fn tool_call_id(&self) -> &str {
        match self {
            Self::Success { tool_call_id, .. }
            | Self::Failure { tool_call_id, .. }
            | Self::Interrupt { tool_call_id, .. } => tool_call_id,
        }
    }

    /// Return the text output payload (success result, error message, or
    /// interrupt display string).
    pub fn output(&self) -> String {
        match self {
            Self::Success { content, .. } | Self::Failure { content, .. } => content
                .iter()
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect(),
            Self::Interrupt { payload, .. } => payload.display_output(),
        }
    }

    /// Return the typed interrupt payload, if this is an Interrupt variant.
    pub fn payload(&self) -> Option<&Arc<dyn InterruptPayload>> {
        match self {
            Self::Interrupt { payload, .. } => Some(payload),
            _ => None,
        }
    }

    /// Check whether this result represents a successful execution.
    pub fn is_success(&self) -> bool {
        matches!(self, Self::Success { .. })
    }

    /// Check whether this result is an interrupt requiring user interaction.
    pub fn is_interrupt(&self) -> bool {
        matches!(self, Self::Interrupt { .. })
    }

    /// Return the attached source references, or an empty slice for
    /// non-success variants.
    pub fn sources(&self) -> &[Source] {
        match self {
            Self::Success { sources, .. } => sources,
            _ => &[],
        }
    }

    /// Return the attached file diffs, or an empty slice for non-success
    /// variants.
    pub fn diffs(&self) -> &[FileDiff] {
        match self {
            Self::Success { diffs, .. } => diffs,
            _ => &[],
        }
    }

    /// Cut the output to a byte and a line limit. Half of each limit goes to
    /// the start and half to the end, since a command ends with its errors. A
    /// marker between them, on top of the limits, says how much is left out.
    pub fn truncate_output(&mut self, max_bytes: usize, max_lines: usize) {
        let output = self.output();
        let content = match self {
            Self::Success { content, .. } | Self::Failure { content, .. } => content,
            Self::Interrupt { .. } => return,
        };
        let mut head = output.len();
        let mut tail = 0;
        if output.len() > max_bytes {
            head = output.floor_char_boundary(max_bytes.div_ceil(2));
            tail = output.ceil_char_boundary(output.len() - max_bytes / 2);
        }
        if output.lines().count() > max_lines {
            let end_of_line = |lines: usize| match lines.checked_sub(1) {
                Some(last) => output
                    .match_indices('\n')
                    .nth(last)
                    .map_or(output.len(), |(index, _)| index + 1),
                None => 0,
            };
            head = head.min(end_of_line(max_lines.div_ceil(2)));
            tail = tail.max(end_of_line(output.lines().count() - max_lines / 2));
        }
        if tail <= head {
            return;
        }
        let newline = if output[..head].ends_with('\n') {
            ""
        } else {
            "\n"
        };
        let marker = format!("{newline}[truncated: {} bytes left out]\n", tail - head);
        let mut start = 0;
        let mut marked = false;
        for part in content {
            let ContentPart::Text { text } = part else {
                continue;
            };
            let end = start + text.len();
            let kept_head = head.clamp(start, end) - start;
            let kept_tail = tail.clamp(start, end) - start;
            if kept_head < kept_tail {
                let marker = if marked { "" } else { marker.as_str() };
                text.replace_range(kept_head..kept_tail, marker);
                marked = true;
            }
            start = end;
        }
    }
}

// ---------------------------------------------------------------------------
// parse_args
// ---------------------------------------------------------------------------

/// Deserialize tool arguments from a serde_json::Value into a typed struct.
/// Returns a typed error mentioning which tool failed to parse.
pub fn parse_args<T: DeserializeOwned>(tool_name: &str, args: Value) -> anyhow::Result<T> {
    serde_json::from_value(args)
        .map_err(|e| anyhow::anyhow!("Tool '{}': Invalid arguments: {}", tool_name, e))
}

// ---------------------------------------------------------------------------
// Tool trait
// ---------------------------------------------------------------------------

/// Concurrency declaration for a single tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolConcurrency {
    /// Runs freely in parallel with any other concurrent call.
    Parallel,
    /// Reads the named resource keys; runs in parallel with other reads and
    /// unrelated writes, and serializes against writes to the same key.
    ReadKeys(Vec<String>),
    /// Writes the named resource keys; runs in parallel with calls touching
    /// distinct keys, and serializes against reads or writes to the same key.
    WriteKeys(Vec<String>),
    /// Runs alone in its own batch.
    Serial,
}

impl ToolConcurrency {
    /// Group consecutive items whose concurrency modes do not conflict into
    /// parallel batches, preserving relative order across conflicts.
    pub fn partition_batches<T>(
        items: impl IntoIterator<Item = T>,
        mut classify: impl FnMut(&T) -> Self,
    ) -> Vec<Vec<T>> {
        let mut batches = Vec::new();
        let mut current = Vec::new();
        let mut reads = HashSet::new();
        let mut writes = HashSet::new();
        for item in items {
            let mode = classify(&item);
            let conflicts = match &mode {
                Self::Parallel => false,
                Self::ReadKeys(keys) => keys.iter().any(|k| writes.contains(k)),
                Self::WriteKeys(keys) => {
                    keys.iter().any(|k| writes.contains(k) || reads.contains(k))
                }
                Self::Serial => true,
            };
            if conflicts && !current.is_empty() {
                batches.push(std::mem::take(&mut current));
                reads.clear();
                writes.clear();
            }
            match mode {
                Self::Parallel => {}
                Self::ReadKeys(keys) => reads.extend(keys),
                Self::WriteKeys(keys) => writes.extend(keys),
                Self::Serial => {
                    batches.push(vec![item]);
                    continue;
                }
            }
            current.push(item);
        }
        if !current.is_empty() {
            batches.push(current);
        }
        batches
    }
}

/// Trait for tools that can be invoked by the agent.
///
/// Implementations define a name, description, JSON schema parameters, and async execution
/// logic. Tools are registered in a [`ToolRegistry`] and become available to the LLM during
/// conversation turns via function calling.
///
/// # Required methods
///
/// - [`name`](Self::name) — unique identifier used by the LLM to invoke the tool
/// - [`description`](Self::description) — shown to the LLM to decide when to call the tool
/// - [`parameters`](Self::parameters) — JSON Schema object describing expected arguments
/// - [`execute`](Self::execute) — async logic that runs when the tool is called
///
/// # Optional overrides
///
/// - [`humanize`](Self::humanize) — display-friendly summary (default: comma-separated arg keys)
/// - [`timeout_secs`](Self::timeout_secs) — per-tool timeout (default: uses global default)
/// - [`max_output_bytes`](Self::max_output_bytes) — output size limit (default: 256 KiB)
/// - [`max_output_lines`](Self::max_output_lines) — output line count limit (default: 10,000)
#[async_trait]
pub trait Tool: Send + Sync {
    /// Return a fresh instance if the tool holds conversation state.
    /// A child agent supplies its restricted registry for nested calls.
    fn for_new_session(&self, _child_tools: Option<&ToolRegistry>) -> Option<Arc<dyn Tool>> {
        None
    }

    /// Unique tool name (used for invocation). Must match the name the LLM sees in its function definitions.
    fn name(&self) -> &str;
    /// Human-readable description for the LLM. Used to help the model decide when to invoke this tool.
    fn description(&self) -> &str;
    /// JSON Schema object describing the tool's parameters.
    fn parameters(&self) -> Value;
    /// Execute the tool with given arguments. Returns a [`ToolResult`] on success.
    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult>;
    /// Optional per-tool timeout in seconds. Returns `None` to use the global default.
    fn timeout_secs(&self) -> Option<u64> {
        None
    }

    /// Maximum allowed output size in bytes. Tools that produce large payloads
    /// (e.g. base64-encoded images, arbitrary MCP responses) should return
    /// `usize::MAX` to bypass the limit.
    fn max_output_bytes(&self) -> usize {
        256 * 1024
    }

    /// Maximum allowed output line count. Tools that produce large payloads
    /// should return `usize::MAX` to bypass the limit.
    fn max_output_lines(&self) -> usize {
        10_000
    }

    /// Whether this tool may run at the same time as other tools from the
    /// same model reply, when the agent allows parallel tool calls. Return
    /// `false` for tools that share state or act on one device, so they run
    /// alone between concurrent batches.
    fn concurrent(&self) -> bool {
        true
    }

    /// Per-call concurrency classification, allowing tools like file readers
    /// and writers to run in parallel across distinct resources while
    /// serializing conflicting accesses to the same resource.
    fn concurrency(&self, _args: &Value, _working_dir: Option<&PathBuf>) -> ToolConcurrency {
        if self.concurrent() {
            ToolConcurrency::Parallel
        } else {
            ToolConcurrency::Serial
        }
    }

    /// Whether the model sees only this tool's name until it loads the
    /// schema with a tool search. Suits large or rarely used tool sets, such
    /// as MCP servers.
    fn deferred(&self) -> bool {
        false
    }

    /// The group a deferred tool loads with. See [`ToolDefinition::namespace`].
    fn namespace(&self) -> Option<&ToolNamespace> {
        None
    }

    /// Whether a running call can continue as a managed background task.
    fn supports_background(&self) -> bool {
        false
    }

    /// Generate a human-readable description of what this tool call does,
    /// suitable for display in a TUI or chat card (e.g. "Reading file Cargo.toml").
    fn humanize(&self, args: &Value) -> String {
        let Some(obj) = args.as_object() else {
            return self.name().to_string();
        };
        let keys: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
        if keys.is_empty() {
            return self.name().to_string();
        }
        let summary = keys.join(", ");
        if summary.len() > 80 {
            let truncated: String = summary.chars().take(77).collect();
            format!("{truncated}…")
        } else {
            summary
        }
    }
}

// ---------------------------------------------------------------------------
// ToolContext
// ---------------------------------------------------------------------------

/// A request to move a running tool call into the background.
#[derive(Clone, Debug, Default)]
pub struct BackgroundRequest {
    requested: CancellationToken,
}

impl BackgroundRequest {
    pub fn request(&self) {
        self.requested.cancel();
    }

    pub async fn requested(&self) {
        self.requested.cancelled().await;
    }
}

/// Per-invocation context passed to [`Tool::execute`] methods.
///
/// Carries everything a tool needs: the call ID for building results, raw JSON arguments,
/// cancellation support, and the working directory for path resolution.
///
/// # Key fields
///
/// | Field | Purpose |
/// |-------|---------|
/// | [`tool_call_id`](Self::tool_call_id) | Echo into [`ToolResult::tool_call_id`] so results match calls |
/// | [`args`](Self::args) | Raw JSON arguments sent by the LLM — parse with [`parse_args`](Self::parse_args) |
/// | [`working_dir`](Self::working_dir) | Chat workspace root; relative paths resolve against this |
pub struct ToolContext<'a> {
    /// The unique ID for this tool call. Echo into [`ToolResult::tool_call_id`] when returning.
    pub tool_call_id: &'a str,
    /// Raw JSON arguments from the LLM. Use [`parse_args`](Self::parse_args) to deserialize.
    pub args: Value,
    /// Current parent configuration, including its cache routing identity.
    pub llm: Option<&'a AgentLlmConfig>,
    /// Current provider for tools that delegate model requests.
    pub provider: Option<Arc<dyn LlmProvider>>,
    /// Working directory for the current agent (typically chat workspace). Relative paths resolve here.
    pub working_dir: Option<&'a PathBuf>,
    /// Cancellation token for cooperative cancellation. Access via [`cancel_token`](Self::cancel_token) or [`child_token`](Self::child_token).
    cancel_token: &'a CancellationToken,
    /// Optional channel for streaming incremental output during execution.
    progress_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    background_request: Option<&'a BackgroundRequest>,
    max_output_bytes: Option<usize>,
    conversation: Option<u64>,
}

impl<'a> ToolContext<'a> {
    /// Create a new tool execution context.
    pub fn new(
        tool_call_id: &'a str,
        args: Value,
        working_dir: Option<&'a PathBuf>,
        cancel_token: &'a CancellationToken,
    ) -> Self {
        Self {
            tool_call_id,
            args,
            llm: None,
            provider: None,
            working_dir,
            cancel_token,
            progress_tx: None,
            background_request: None,
            max_output_bytes: None,
            conversation: None,
        }
    }

    /// Keep the conversation of the call that made this nested call.
    pub fn with_conversation(mut self, conversation: u64) -> Self {
        self.conversation = Some(conversation);
        self
    }

    /// Identifies the conversation making the call. Each
    /// [`ToolRegistry::start_session`] gets a new one. Tools use it to keep
    /// apart what different conversations have already been told.
    pub fn conversation(&self) -> u64 {
        self.conversation.unwrap_or_default()
    }

    /// Pass the current agent configuration to the tool.
    pub fn with_llm(mut self, llm: &'a AgentLlmConfig) -> Self {
        self.llm = Some(llm);
        self
    }

    /// Pass the current provider to tools that delegate model requests.
    pub fn with_provider(mut self, provider: Arc<dyn LlmProvider>) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Attach a progress channel for streaming incremental output.
    pub fn with_progress(mut self, tx: tokio::sync::mpsc::UnboundedSender<String>) -> Self {
        self.progress_tx = Some(tx);
        self
    }

    /// Attach the user's control for backgrounding this running call.
    pub fn with_background_request(mut self, request: &'a BackgroundRequest) -> Self {
        self.background_request = Some(request);
        self
    }

    pub fn background_request(&self) -> Option<&BackgroundRequest> {
        self.background_request
    }

    /// The registry's own limit on a result, set with
    /// [`ToolRegistry::set_max_output_bytes`]. A tool that can continue in a
    /// later call can stop there, before its result is cut.
    pub fn max_output_bytes(&self) -> Option<usize> {
        self.max_output_bytes
    }

    /// Clone the live output destination when execution moves to an owned task.
    pub fn progress_sender(&self) -> Option<tokio::sync::mpsc::UnboundedSender<String>> {
        self.progress_tx.clone()
    }

    /// Send a progress line through the channel (no-op if no channel is set).
    pub fn progress(&self, line: &str) {
        if let Some(ref tx) = self.progress_tx {
            let _ = tx.send(line.to_string());
        }
    }

    /// Parse the raw JSON arguments into a typed value without consuming them.
    ///
    /// The tool name is included in errors, along with the deserialization error.
    /// This does not validate the tool's JSON schema, so keep the schema in sync
    /// with the argument type.
    ///
    /// ```
    /// use std::path::PathBuf;
    ///
    /// use flashmind_types::tool::ToolContext;
    /// use serde::Deserialize;
    /// use serde_json::json;
    /// use tokio_util::sync::CancellationToken;
    ///
    /// #[derive(Deserialize)]
    /// struct ReadArgs {
    ///     path: PathBuf,
    /// }
    ///
    /// let cancel = CancellationToken::new();
    /// let context = ToolContext::new("call", json!({"path": "src/main.rs"}), None, &cancel);
    /// let args: ReadArgs = context.parse_args("read")?;
    /// assert_eq!(args.path, PathBuf::from("src/main.rs"));
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn parse_args<T: DeserializeOwned>(&self, tool_name: &str) -> anyhow::Result<T> {
        T::deserialize(&self.args)
            .map_err(|e| anyhow::anyhow!("Tool '{}': Invalid arguments: {}", tool_name, e))
    }

    /// Access the cancellation token for cooperative cancellation checks.
    ///
    /// For long-running operations, prefer [`child_token`](Self::child_token) to get
    /// a derived token that can be passed to async sub-operations.
    pub fn cancel_token(&self) -> &CancellationToken {
        self.cancel_token
    }

    /// Create a child cancellation token. Cancels when the parent turn is cancelled.
    /// Use this for spawned tasks so they're automatically cancelled when the user aborts.
    pub fn child_token(&self) -> CancellationToken {
        self.cancel_token.child_token()
    }
}

// ---------------------------------------------------------------------------
// ToolRegistry
// ---------------------------------------------------------------------------

/// Registry of tools available to an agent.
///
/// Stores tools in a HashMap for O(1) lookup by name and supports aliases
/// (e.g., `"bash_exec"` → `"exec"`) that are resolved transparently but not
/// exposed in `definitions()` or `list()`.
#[derive(Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
    aliases: HashMap<String, String>,
    truncate_on_overflow: bool,
    output_dir: Arc<OutputDir>,
    gate: Option<Arc<dyn ToolGate>>,
    max_output_bytes: Option<usize>,
    conversation: u64,
}

/// The next conversation [`ToolRegistry::start_session`] hands out.
static NEXT_CONVERSATION: AtomicU64 = AtomicU64::new(1);

/// Temp directory for oversized tool output, created on first use and
/// deleted with its contents when the last registry clone sharing it drops.
#[derive(Default)]
struct OutputDir(OnceCell<TempDir>);

impl OutputDir {
    async fn path(&self) -> std::io::Result<&Path> {
        let dir = self
            .0
            .get_or_try_init(|| async {
                tempfile::Builder::new()
                    .prefix("flashmind-output-")
                    .tempdir()
            })
            .await?;
        Ok(dir.path())
    }
}

impl ToolRegistry {
    /// Create an empty tool registry.
    pub fn new() -> Self {
        Self {
            tools: HashMap::new(),
            aliases: HashMap::new(),
            truncate_on_overflow: false,
            output_dir: Arc::default(),
            gate: None,
            max_output_bytes: None,
            conversation: 0,
        }
    }

    /// Check every call with `gate` before it runs. Clones of the registry
    /// keep it.
    pub fn set_gate(&mut self, gate: Arc<dyn ToolGate>) {
        self.gate = Some(gate);
    }

    /// The gate calls pass, if any.
    pub fn gate(&self) -> Option<&Arc<dyn ToolGate>> {
        self.gate.as_ref()
    }

    /// When `true`, oversized output is truncated and dropped. Default:
    /// `false` (the full output is saved to a temp file and the agent gets a
    /// truncated preview with the file's path). Those files are deleted when
    /// the registry and all its clones are dropped.
    pub fn set_truncate_on_overflow(&mut self, enabled: bool) {
        self.truncate_on_overflow = enabled;
    }

    /// Limit every result to `limit` bytes, on top of each tool's own
    /// [`max_output_bytes`](Tool::max_output_bytes). Clones of the registry
    /// keep it. Default: `None`.
    pub fn set_max_output_bytes(&mut self, limit: Option<usize>) {
        self.max_output_bytes = limit;
    }

    /// Start a new conversation without inheriting tool state.
    pub fn start_session(&mut self) {
        self.conversation = NEXT_CONVERSATION.fetch_add(1, Ordering::Relaxed);
        for tool in self.tools.values_mut() {
            if let Some(fresh) = tool.for_new_session(None) {
                *tool = fresh;
            }
        }
    }

    /// Register a tool (replaces existing tool with same name).
    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        tracing::debug!(tool = tool.name(), "registered tool");
        self.tools.insert(tool.name().to_string(), tool);
    }

    /// Remove a tool by name. Returns true if the tool was present.
    pub fn remove(&mut self, name: &str) -> bool {
        let removed = self.tools.remove(name).is_some();
        if removed {
            let tools = &self.tools;
            self.aliases.retain(|_, target| tools.contains_key(target));
        }
        removed
    }

    /// Remove every tool whose name starts with one of `prefixes`. Aliases
    /// pointing at removed tools are also dropped.
    pub fn strip_prefixes(&mut self, prefixes: &[&str]) {
        self.retain(|name| !prefixes.iter().any(|p| name.starts_with(p)));
    }

    /// Register an alias so that lookups for `alias` resolve to `target`.
    /// Aliases are not exposed in `definitions()` or `list()`.
    pub fn alias(&mut self, alias: &str, target: &str) {
        tracing::debug!(alias, target, "registered tool alias");
        self.aliases.insert(alias.to_string(), target.to_string());
    }

    /// Look up a tool by name (checks aliases if direct lookup fails).
    /// Always resolves any registered tool, even if not in the active set.
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        let result = self.resolve(name);
        if let Some(target) = self.aliases.get(name)
            && !self.tools.contains_key(name)
        {
            tracing::debug!(
                alias = name,
                target = target.as_str(),
                "resolved tool alias"
            );
        }
        if result.is_none() {
            tracing::warn!(tool = name, "tool not found in registry");
        }
        result
    }

    /// Returns true if a tool with the given name is registered (without logging).
    pub fn contains(&self, name: &str) -> bool {
        self.resolve(name).is_some()
    }

    /// Look up a tool directly or through an alias, without logging.
    fn resolve(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name).or_else(|| {
            self.aliases
                .get(name)
                .and_then(|target| self.tools.get(target))
        })
    }

    /// Keep only tools whose name satisfies the predicate.
    pub fn retain(&mut self, mut f: impl FnMut(&str) -> bool) {
        self.tools.retain(|name, _| f(name));
        let tools = &self.tools;
        self.aliases.retain(|_, target| tools.contains_key(target));
    }

    /// List all registered tool names (sorted).
    pub fn list(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tools.keys().map(|s| s.as_str()).collect();
        names.sort();
        names
    }

    /// List all registered tools with their names and descriptions (sorted by name).
    pub fn list_with_descriptions(&self) -> Vec<(&str, &str)> {
        let mut items: Vec<(&str, &str)> = self
            .tools
            .values()
            .map(|t| (t.name(), t.description()))
            .collect();
        items.sort_by_key(|(name, _)| *name);
        items
    }

    /// Execute a tool call from the LLM.
    ///
    /// Looks up the tool by name, builds a [`ToolContext`], and runs it. Returns
    /// a [`ToolResult::Failure`] if the tool is not found or if execution errors.
    /// If the tool defines [`timeout_secs`](Tool::timeout_secs), the call is
    /// wrapped in a timeout. Tools without a timeout are cancelled immediately
    /// when `cancel_token` fires.
    pub async fn execute(
        &self,
        call: &crate::ToolCall,
        working_dir: Option<&PathBuf>,
        cancel_token: &CancellationToken,
    ) -> ToolResult {
        let ctx = ToolContext::new(&call.id, call.arguments.clone(), working_dir, cancel_token);
        self.execute_in_context(call, ctx).await
    }

    /// Like [`Self::execute`] but attaches a progress channel so tools can stream
    /// incremental output (e.g. stdout lines from bash).
    pub async fn execute_with_progress(
        &self,
        call: &crate::ToolCall,
        working_dir: Option<&PathBuf>,
        cancel_token: &CancellationToken,
        progress_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> ToolResult {
        let ctx = ToolContext::new(&call.id, call.arguments.clone(), working_dir, cancel_token)
            .with_progress(progress_tx);
        self.execute_in_context(call, ctx).await
    }

    /// Execute with parent configuration and optional progress reporting.
    pub async fn execute_in_context(
        &self,
        call: &crate::ToolCall,
        ctx: ToolContext<'_>,
    ) -> ToolResult {
        let Some(tool) = self.get(&call.name) else {
            return ToolResult::failure(
                &call.id,
                format!(
                    "Unknown tool: {}. Available tools: {}",
                    call.name,
                    self.list().join(", ")
                ),
            );
        };
        if let Some(gate) = &self.gate
            && let Some(refused) = pass_gate(gate.as_ref(), call, ctx.cancel_token).await
        {
            return refused;
        }
        let cancel_token = ctx.cancel_token;
        let child_token = cancel_token.child_token();
        let ctx = ToolContext {
            cancel_token: &child_token,
            max_output_bytes: self.max_output_bytes,
            conversation: ctx.conversation.or(Some(self.conversation)),
            ..ctx
        };
        let fut = tool.execute(ctx);

        // Always race against cancel_token so user-initiated cancellation
        // works regardless of whether the tool defined a hard timeout.
        let timeout_secs = tool.timeout_secs();
        let run = async {
            match timeout_secs {
                Some(secs) => tokio::time::timeout(std::time::Duration::from_secs(secs), fut)
                    .await
                    .map_err(|_| secs),
                None => Ok(fut.await),
            }
        };
        let outcome = tokio::select! {
            biased;
            _ = cancel_token.cancelled() => {
                child_token.cancel();
                return ToolResult::failure(
                    &call.id,
                    format!("Tool '{}' cancelled", call.name),
                );
            }
            r = run => match r {
                Ok(result) => result,
                Err(secs) => {
                    child_token.cancel();
                    return ToolResult::failure(
                        &call.id,
                        format!("Tool '{}' timed out after {secs}s", call.name),
                    );
                }
            },
        };

        let result = match outcome {
            Ok(result) => result,
            Err(e) => ToolResult::failure(&call.id, format!("Tool error: {e:#}")),
        };

        self.enforce_output_limits(
            &call.id,
            result,
            tool.max_output_bytes()
                .min(self.max_output_bytes.unwrap_or(usize::MAX)),
            tool.max_output_lines(),
        )
        .await
    }

    /// Whether `call` may run alongside other calls. Unknown tools fail at
    /// once, so they count as concurrent.
    pub fn is_concurrent(&self, call: &crate::ToolCall) -> bool {
        self.resolve(&call.name)
            .is_none_or(|tool| tool.concurrent())
    }

    /// Per-call concurrency classification for `call`. Unknown tools fail at
    /// once, so they count as parallel.
    pub fn concurrency(
        &self,
        call: &crate::ToolCall,
        working_dir: Option<&PathBuf>,
    ) -> ToolConcurrency {
        self.resolve(&call.name)
            .map_or(ToolConcurrency::Parallel, |tool| {
                tool.concurrency(&call.arguments, working_dir)
            })
    }

    pub fn supports_background(&self, call: &crate::ToolCall) -> bool {
        self.resolve(&call.name)
            .is_some_and(|tool| tool.supports_background())
    }

    /// Human-readable summary of a tool call's arguments.
    pub fn humanize(&self, call: &crate::ToolCall) -> String {
        self.get(&call.name)
            .map(|t| t.humanize(&call.arguments))
            .unwrap_or_else(|| call.name.clone())
    }

    /// Generate LLM tool definitions for all registered tools.
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        let mut defs: Vec<ToolDefinition> = self
            .tools
            .values()
            .map(|t| ToolDefinition {
                name: t.name().to_string(),
                description: t.description().to_string(),
                parameters: t.parameters(),
                deferred: t.deferred(),
                namespace: t.namespace().cloned(),
            })
            .collect();

        defs.sort_by(|a, b| a.name.cmp(&b.name));

        tracing::debug!(count = defs.len(), "generated tool definitions");

        defs
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Asks `gate` about `call`, waiting for an answer when it asks someone.
/// `None` lets the call run; otherwise the refusal is its result.
async fn pass_gate(
    gate: &dyn ToolGate,
    call: &crate::ToolCall,
    cancel: &CancellationToken,
) -> Option<ToolResult> {
    let ask = match gate.check(call).await {
        GateDecision::Allow => return None,
        GateDecision::Deny(reason) => return Some(ToolResult::failure(&call.id, reason)),
        GateDecision::Ask(ask) => ask,
    };
    let answer = tokio::select! {
        _ = cancel.cancelled() => {
            return Some(ToolResult::failure(&call.id, format!("Tool '{}' cancelled", call.name)));
        }
        answer = tokio::time::timeout(ask.timeout, ask.answer) => answer,
    };
    match answer {
        Ok(GateAnswer::Allow) => None,
        Ok(GateAnswer::Deny(reason)) => Some(ToolResult::failure(&call.id, reason)),
        Err(_) => Some(ToolResult::failure(
            &call.id,
            format!(
                "Not done: nobody answered in time to allow '{}'.",
                call.name
            ),
        )),
    }
}

impl ToolRegistry {
    /// Enforce output size limits on a tool result.
    ///
    /// Oversized output is cut to the limits, keeping its start and its end. Unless the registry opts into
    /// [`set_truncate_on_overflow`](ToolRegistry::set_truncate_on_overflow), the
    /// full output is first saved to a new file in the registry's temp directory,
    /// whose path ends the preview,
    /// so the agent can read or search it. If that file cannot be written, a
    /// successful result becomes a failure asking for narrower arguments. A
    /// failure keeps its start (such as an exit code) and its end either way.
    ///
    /// A result that kept its complete output with
    /// [`ToolResult::with_full_output`] has that output saved the same way,
    /// even when its own text is within the limits.
    async fn enforce_output_limits(
        &self,
        tool_call_id: &str,
        mut result: ToolResult,
        max_bytes: usize,
        max_lines: usize,
    ) -> ToolResult {
        if result.is_interrupt() {
            return result;
        }
        let full = result.take_full_output();
        let output = result.output();
        let over_bytes = output.len() > max_bytes;
        let over_lines = output.lines().count() > max_lines;

        if self.truncate_on_overflow {
            if over_bytes || over_lines {
                result.truncate_output(max_bytes, max_lines);
            }
            return result;
        }
        if !over_bytes && !over_lines && full.is_none() {
            return result;
        }
        let output = full.as_deref().unwrap_or(&output);
        let bytes = output.len();
        let lines = output.lines().count();

        match self.save_full_output(output).await {
            Ok(path) => {
                if over_bytes || over_lines {
                    result.truncate_output(max_bytes, max_lines);
                }
                result.append_text(&format!(
                    "\n[full output ({bytes} bytes, {lines} lines) saved to {}]",
                    path.display()
                ));
                result
            }
            Err(e) => {
                tracing::warn!(error = %e, "could not save oversized tool output");
                if !over_bytes && !over_lines {
                    return result;
                }
                if !result.is_success() {
                    result.truncate_output(max_bytes, max_lines);
                    return result;
                }
                if over_bytes {
                    ToolResult::failure(
                        tool_call_id,
                        format!(
                            "Output too large ({bytes} bytes, limit {max_bytes}). \
                             Use more specific arguments to reduce output size."
                        ),
                    )
                } else {
                    ToolResult::failure(
                        tool_call_id,
                        format!(
                            "Output too many lines ({lines}, limit {max_lines}). \
                             Use more specific arguments to reduce output size."
                        ),
                    )
                }
            }
        }
    }

    /// Write `output` to a new, randomly named file in the registry's temp
    /// directory, readable only by the current user.
    async fn save_full_output(&self, output: &str) -> std::io::Result<PathBuf> {
        let path = self
            .output_dir
            .path()
            .await?
            .join(format!("{}.txt", Uuid::new_v4()));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(&path).await?;
        file.write_all(output.as_bytes()).await?;
        file.flush().await?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the path named in the `saved to` note at the end of `output`.
    fn saved_path(output: &str) -> PathBuf {
        let start = output
            .rfind("saved to ")
            .expect("output names a saved file")
            + 9;
        PathBuf::from(output[start..].trim_end_matches(']'))
    }

    #[tokio::test]
    async fn failed_output_is_truncated_not_passed_through() {
        let output = "x\n".repeat(100);
        let mut registry = ToolRegistry::new();
        registry.set_truncate_on_overflow(true);
        let result = registry
            .enforce_output_limits(
                "call",
                ToolResult::failure("call", output.clone()),
                50,
                usize::MAX,
            )
            .await;
        assert!(!result.is_success());
        let output = result.output();
        assert!(output.len() < 90, "{output}");
        assert!(
            output.contains("[truncated: 150 bytes left out]"),
            "{output}"
        );
    }

    #[tokio::test]
    async fn oversized_output_is_saved_to_temp_file() {
        let registry = ToolRegistry::new();
        let full = "line\n".repeat(100);
        let mut paths = Vec::new();
        for result in [
            ToolResult::success("call", full.clone()),
            ToolResult::failure("call", full.clone()),
        ] {
            let was_success = result.is_success();
            let result = registry
                .enforce_output_limits("call", result, usize::MAX, 10)
                .await;
            assert_eq!(result.is_success(), was_success);

            let output = result.output();
            assert_eq!(output.matches("line\n").count(), 10, "{output}");
            assert!(output.contains("[truncated: "), "{output}");
            assert!(output.contains("(500 bytes, 100 lines)"), "{output}");

            let path = saved_path(&output);
            let saved = std::fs::read_to_string(&path).expect("saved file is readable");
            assert_eq!(saved, full);
            paths.push(path);
        }

        // A clone shares the directory, so only the last drop removes it.
        let clone = registry.clone();
        drop(registry);
        assert!(paths.iter().all(|p| p.exists()));
        drop(clone);
        assert!(paths.iter().all(|p| !p.exists()));
    }

    #[test]
    fn mixed_result_projects_text_and_keeps_ordered_content() {
        let mut result = ToolResult::success_with_content(
            "call",
            vec![
                ContentPart::Text {
                    text: "before ".into(),
                },
                ContentPart::Image {
                    media_type: "image/png".into(),
                    data: "encoded".into(),
                },
                ContentPart::Text {
                    text: "after".into(),
                },
            ],
        );
        assert_eq!(result.output(), "before after");
        assert!(
            matches!(&result.content()[1], ContentPart::Image { data, .. } if data == "encoded")
        );
        result.append_text("!");
        assert_eq!(result.output(), "before after!");
        result.prepend_text("> ");
        assert_eq!(result.output(), "> before after!");
        assert!(!format!("{result:?}").contains("encoded"));
    }

    #[tokio::test]
    async fn limits_apply_to_combined_text_and_leave_images_untouched() {
        let registry = ToolRegistry::new();
        let result = ToolResult::success_with_content(
            "call",
            vec![
                ContentPart::Text { text: "ab".into() },
                ContentPart::Image {
                    media_type: "image/png".into(),
                    data: "encoded".into(),
                },
                ContentPart::Text {
                    text: "éxyz".into(),
                },
            ],
        );
        let result = registry
            .enforce_output_limits("call", result, 3, usize::MAX)
            .await;
        assert!(result.is_success());
        assert!(
            result
                .output()
                .starts_with("ab\n[truncated: 4 bytes left out]\nz\n[full output"),
            "{}",
            result.output()
        );
        assert!(
            matches!(&result.content()[1], ContentPart::Image { data, .. } if data == "encoded")
        );
        assert_eq!(
            std::fs::read_to_string(saved_path(&result.output())).unwrap(),
            "abéxyz"
        );
    }

    #[test]
    fn failure_content_preserves_media_and_text_projection() {
        let mut result = ToolResult::failure_with_content(
            "call",
            vec![
                ContentPart::Text {
                    text: "failed".into(),
                },
                ContentPart::Image {
                    media_type: "image/png".into(),
                    data: "encoded".into(),
                },
            ],
        );
        result.append_text(" details");
        assert!(!result.is_success());
        assert_eq!(result.output(), "failed details");
        assert_eq!(result.content().len(), 3);
    }

    #[test]
    fn a_cut_keeps_the_start_and_the_end_on_character_boundaries() {
        let cut = |text: &str, bytes, lines| {
            let mut result = ToolResult::failure("call", text);
            result.truncate_output(bytes, lines);
            result.output()
        };
        assert_eq!(
            cut("first ééééé last", 14, usize::MAX),
            "first \n[truncated: 8 bytes left out]\né last"
        );
        assert_eq!(
            cut("1\n2\n3\n4\n5\n6\n", usize::MAX, 3),
            "1\n2\n[truncated: 6 bytes left out]\n6\n"
        );
        assert_eq!(cut("1\n2\n3\n", usize::MAX, 3), "1\n2\n3\n");
        assert_eq!(
            cut("abc", 0, usize::MAX),
            "\n[truncated: 3 bytes left out]\n"
        );
        assert_eq!(
            cut("a\nb", usize::MAX, 0),
            "\n[truncated: 3 bytes left out]\n"
        );
    }

    #[tokio::test]
    async fn output_within_limits_is_unchanged() {
        let result = ToolRegistry::new()
            .enforce_output_limits("call", ToolResult::success("call", "ok"), 10, 10)
            .await;
        assert_eq!(result.output(), "ok");
    }

    #[tokio::test]
    async fn kept_full_output_is_saved_even_within_limits() {
        let registry = ToolRegistry::new();
        let full = "one\ntwo\nthree\n".to_owned();
        let result = registry
            .enforce_output_limits(
                "call",
                ToolResult::failure("call", "one\n[1 line omitted]\nthree")
                    .with_full_output(full.clone()),
                1000,
                1000,
            )
            .await;
        assert!(!result.is_success());
        let output = result.output();
        assert!(
            output.starts_with(
                "one\n[1 line omitted]\nthree\n[full output (14 bytes, 3 lines) saved to "
            ),
            "{output}"
        );
        assert_eq!(std::fs::read_to_string(saved_path(&output)).unwrap(), full);

        let mut registry = ToolRegistry::new();
        registry.set_truncate_on_overflow(true);
        let result = registry
            .enforce_output_limits(
                "call",
                ToolResult::success("call", "short").with_full_output(full),
                1000,
                1000,
            )
            .await;
        assert_eq!(result.output(), "short");
    }

    struct DummyTool(&'static str);

    #[async_trait]
    impl Tool for DummyTool {
        fn name(&self) -> &str {
            self.0
        }
        fn description(&self) -> &str {
            "dummy"
        }
        fn parameters(&self) -> Value {
            serde_json::json!({})
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
            Ok(ToolResult::success(ctx.tool_call_id, "ok"))
        }
    }

    #[test]
    fn test_registry_empty() {
        let registry = ToolRegistry::new();
        assert_eq!(registry.list().len(), 0);
    }

    #[test]
    fn test_registry_definitions_empty() {
        let registry = ToolRegistry::new();
        assert!(registry.definitions().is_empty());
    }

    #[test]
    fn test_registry_lookup() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(DummyTool("exec")));
        registry.register(Arc::new(DummyTool("slack_react")));
        registry.register(Arc::new(DummyTool("browser")));

        assert_eq!(registry.definitions().len(), 3);

        // get() resolves tools by name
        assert!(registry.get("slack_react").is_some());
    }

    #[test]
    fn test_registry_alias_contains_and_remove_cleanup() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(DummyTool("exec")));
        registry.alias("bash_exec", "exec");

        assert!(registry.contains("exec"));
        assert!(registry.contains("bash_exec"));
        assert!(registry.get("bash_exec").is_some());

        assert!(registry.remove("exec"));
        assert!(!registry.contains("exec"));
        assert!(!registry.contains("bash_exec"));
        assert!(registry.get("bash_exec").is_none());
    }

    #[tokio::test]
    async fn unknown_tool_error_lists_the_available_tools() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(DummyTool("read")));
        registry.register(Arc::new(DummyTool("exec")));
        registry.alias("bash_exec", "exec");
        let call = crate::ToolCall {
            id: "call".into(),
            name: "shell".into(),
            arguments: serde_json::json!({}),
        };
        let result = registry
            .execute(&call, None, &CancellationToken::new())
            .await;
        assert!(!result.is_success());
        assert_eq!(
            result.output(),
            "Unknown tool: shell. Available tools: exec, read"
        );
    }

    /// Tool that sleeps forever (until cancelled). Declares a long
    /// timeout_secs so it takes the "timeout" branch of ToolRegistry::execute.
    struct SlowTimeoutTool;

    #[async_trait]
    impl Tool for SlowTimeoutTool {
        fn name(&self) -> &str {
            "slow"
        }
        fn description(&self) -> &str {
            "sleeps forever"
        }
        fn parameters(&self) -> Value {
            serde_json::json!({})
        }
        fn timeout_secs(&self) -> Option<u64> {
            Some(600)
        }
        async fn execute(&self, _ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
            // Sleep beyond the test budget; cancellation must short-circuit.
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
            Ok(ToolResult::success("unused", "should not return"))
        }
    }

    #[tokio::test]
    async fn registry_cancel_short_circuits_tool_with_timeout_secs() {
        // Regression: a tool that sets timeout_secs() used to bypass the
        // cancel-token race entirely. Cancelling now must still abort it.
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(SlowTimeoutTool));

        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();

        let call = crate::ToolCall {
            id: "c1".into(),
            name: "slow".into(),
            arguments: serde_json::json!({}),
        };

        let registry = Arc::new(registry);
        let registry2 = registry.clone();
        let exec = tokio::spawn(async move { registry2.execute(&call, None, &cancel).await });

        // Let the tool start, then cancel.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        cancel_clone.cancel();

        // Must return within 2s of cancellation, NOT after 600s timeout.
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), exec)
            .await
            .expect("registry did not return within 2s of cancellation")
            .unwrap();

        assert!(!result.is_success(), "expected failure on cancel");
        assert!(
            result.output().contains("cancelled"),
            "expected 'cancelled' in output, got: {}",
            result.output()
        );
    }

    /// Counts its runs.
    struct CountedTool(Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Tool for CountedTool {
        fn name(&self) -> &str {
            "act"
        }
        fn description(&self) -> &str {
            "acts"
        }
        fn parameters(&self) -> Value {
            serde_json::json!({})
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(ToolResult::success(ctx.tool_call_id, "acted"))
        }
    }

    /// Hands out one prepared decision per call.
    struct ScriptedGate(std::sync::Mutex<Vec<GateDecision>>);

    #[async_trait]
    impl ToolGate for ScriptedGate {
        async fn check(&self, _call: &crate::ToolCall) -> GateDecision {
            self.0
                .lock()
                .expect("the test does not panic while holding it")
                .pop()
                .unwrap_or(GateDecision::Allow)
        }
    }

    fn gated(decision: GateDecision) -> (ToolRegistry, Arc<std::sync::atomic::AtomicUsize>) {
        let runs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(CountedTool(runs.clone())));
        registry.set_gate(Arc::new(ScriptedGate(std::sync::Mutex::new(vec![
            decision,
        ]))));
        (registry, runs)
    }

    fn act_call() -> crate::ToolCall {
        crate::ToolCall {
            id: "c1".into(),
            name: "act".into(),
            arguments: serde_json::json!({}),
        }
    }

    fn ask(
        timeout: std::time::Duration,
    ) -> (GateDecision, tokio::sync::oneshot::Sender<GateAnswer>) {
        let (answer, asked) = tokio::sync::oneshot::channel();
        let decision = GateDecision::Ask(GateAsk {
            answer: Box::pin(async move {
                asked
                    .await
                    .unwrap_or(GateAnswer::Deny("nobody answered".into()))
            }),
            timeout,
        });
        (decision, answer)
    }

    #[tokio::test]
    async fn a_denied_call_does_not_run_and_returns_the_reason() {
        let (registry, runs) = gated(GateDecision::Deny("not allowed here".into()));
        let result = registry
            .execute(&act_call(), None, &CancellationToken::new())
            .await;
        assert!(!result.is_success());
        assert_eq!(result.output(), "not allowed here");
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn an_asked_call_waits_for_the_answer_then_runs() {
        let (decision, answer) = ask(std::time::Duration::from_secs(30));
        let (registry, runs) = gated(decision);
        let registry = Arc::new(registry);
        let running = registry.clone();
        let call = tokio::spawn(async move {
            running
                .execute(&act_call(), None, &CancellationToken::new())
                .await
        });
        tokio::task::yield_now().await;
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 0);
        answer
            .send(GateAnswer::Allow)
            .expect("the call is still waiting");
        let result = call.await.expect("the call does not panic");
        assert!(result.is_success());
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn an_asked_call_refused_by_the_answer_does_not_run() {
        let (decision, answer) = ask(std::time::Duration::from_secs(30));
        let (registry, runs) = gated(decision);
        answer
            .send(GateAnswer::Deny("the user said no".into()))
            .expect("the receiver is held by the gate's question");
        let result = registry
            .execute(&act_call(), None, &CancellationToken::new())
            .await;
        assert_eq!(result.output(), "the user said no");
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn an_unanswered_call_is_refused_when_its_time_runs_out() {
        let (decision, _answer) = ask(std::time::Duration::from_millis(20));
        let (registry, runs) = gated(decision);
        let result = registry
            .execute(&act_call(), None, &CancellationToken::new())
            .await;
        assert!(!result.is_success());
        assert!(result.output().contains("nobody answered in time"));
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn clones_keep_the_gate() {
        let (registry, runs) = gated(GateDecision::Deny("no".into()));
        let copy = registry.clone();
        assert!(copy.gate().is_some());
        let result = copy
            .execute(&act_call(), None, &CancellationToken::new())
            .await;
        assert!(!result.is_success());
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 0);
    }
}
