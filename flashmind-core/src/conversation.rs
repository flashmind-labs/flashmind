//! Ordered conversation history with a semantic intermediate representation.
//!
//! [`Conversation`] stores [`ConversationEntry`] values — a richer type than
//! the LLM wire-format [`Message`]. Each entry carries an [`EntryKind`] tag
//! that distinguishes system prompts, reminders, injected memories, summaries,
//! and the usual user/assistant/tool turns.
//!
//! The conversion to LLM wire format happens via [`Conversation::to_messages`],
//! which maps each entry kind to the appropriate role and content shape.
//!
//! # Entry lifecycle
//!
//! 1. **System prompt** is prepended at session start
//! 2. **User/Assistant turns** are appended as exchanges flow
//! 3. **Tool results** are inserted after tool calls resolve
//! 4. **Memories** can be injected from RAG lookups
//! 5. **Compaction** replaces everything older than the kept tail with a summary checkpoint. Only the system prompt, interaction mode and the checkpoint onward stay in memory; the transcript on disk keeps the rest

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::time::Duration;

use chrono::{DateTime, Utc};
use futures_util::StreamExt;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::blobs::without_blobs;
use flashmind_types::{
    AgentLlmConfig, CompletionRequest, ContentPart, InteractionMode, LlmProvider, Message, Model,
    NativeReasoningFormat, ReasoningDetails, ReasoningLevel, Role, SamplingParams, StreamEvent,
    TokenUsage, ToolCall, ToolDefinition,
};

use crate::compaction_defaults::{
    COMPACTION_PROMPT, COMPACTION_PROMPT_ITERATIVE, DEFAULT_KEEP_RECENT_TOKENS,
    NATIVE_COMPACTION_PROMPT,
};

const NATIVE_COMPACTION_TAG: &str = "native_compaction";

/// Tag of the transcript line that records a rewind.
const REWIND_TAG: &str = "rewind";

/// Metadata field of a rewind line: how many entries it undoes.
const DROPPED_FIELD: &str = "dropped";

/// Metadata field of a checkpoint: how many entries before it stay active.
const KEPT_FIELD: &str = "kept";
/// The user messages a summary replaced, in its metadata.
const USER_MESSAGES_FIELD: &str = "user_messages";
/// Starts the part of a summary that repeats user messages.
const USER_MESSAGES_HEADER: &str =
    "\n\n## User Messages\nWhat the user wrote in the summarized part, verbatim, oldest first:";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NativeCheckpoint {
    model: Model,
    source_digest: String,
    context: ReasoningDetails,
}

#[derive(Debug, Clone)]
struct CompactionContext {
    llm: AgentLlmConfig,
    tools: Vec<ToolDefinition>,
}

/// Incrementally fingerprints API-relevant input, excluding display timestamps.
#[derive(Clone)]
pub(crate) struct RequestPrefix(Sha256);

impl RequestPrefix {
    fn new(tools: &[ToolDefinition]) -> Option<Self> {
        let mut prefix = Self(Sha256::new());
        prefix.update(&tools)?;
        Some(prefix)
    }

    fn update(&mut self, value: &impl Serialize) -> Option<()> {
        let bytes = serde_json::to_vec(value).ok()?;
        self.0
            .update(u64::try_from(bytes.len()).ok()?.to_le_bytes());
        self.0.update(bytes);
        Some(())
    }

    pub(crate) fn push(&mut self, message: &Message) -> Option<()> {
        self.update(&(
            &message.role,
            &message.content,
            &message.reasoning,
            &message.reasoning_details,
            &message.tool_calls,
            &message.tool_call_id,
            &message.parts,
        ))
    }

    pub(crate) fn digest(&self) -> String {
        self.0
            .clone()
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    pub(crate) fn from_request(request: &CompletionRequest) -> Option<Self> {
        let mut prefix = Self::new(&request.tools)?;
        for message in &request.messages {
            prefix.push(message)?;
        }
        Some(prefix)
    }
}

// ---------------------------------------------------------------------------
// CompactionResult
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct CompactionResult {
    pub summary: String,
    pub usage: TokenUsage,
}

// ---------------------------------------------------------------------------
// EntryKind
// ---------------------------------------------------------------------------

/// Semantic tag for a conversation entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum EntryKind {
    /// Primary system prompt (always position 0, mapped to `Role::System`).
    SystemPrompt(String),
    /// Developer-role message. Covers system messages, reminders, memories,
    /// agent progress, and compaction summaries. Differentiated by `tag`.
    Developer {
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        tag: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        metadata: Option<serde_json::Value>,
    },
    /// User turn, optionally with multimodal parts.
    User {
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        parts: Option<Vec<ContentPart>>,
    },
    /// Assistant turn, optionally requesting tool calls.
    Assistant {
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_calls: Option<Vec<ToolCall>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        #[serde(default, skip_serializing_if = "ReasoningDetails::is_empty")]
        reasoning_details: ReasoningDetails,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_model: Option<Model>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_prefix: Option<String>,
    },
    /// Result returned from a tool execution.
    Tool {
        call_id: String,
        output: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        parts: Vec<ContentPart>,
    },
}

// ---------------------------------------------------------------------------
// ConversationEntry
// ---------------------------------------------------------------------------

/// What the model is told after the user stops a turn.
pub const INTERRUPTED_TURN: &str = "The user interrupted the previous turn. A command that was stopped may have partly run. Background processes may still be running. Check the current state before you repeat work.";

/// A single entry in the conversation history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationEntry {
    pub kind: EntryKind,
    pub timestamp: DateTime<Utc>,
}

impl ConversationEntry {
    fn new(kind: EntryKind) -> Self {
        Self {
            kind,
            timestamp: Utc::now(),
        }
    }

    fn developer(
        content: impl Into<String>,
        tag: Option<&str>,
        metadata: Option<serde_json::Value>,
    ) -> Self {
        Self::new(EntryKind::Developer {
            content: content.into(),
            tag: tag.map(str::to_owned),
            metadata,
        })
    }

    // -- Convenience constructors ------------------------------------------

    /// Create a system prompt entry (`Role::System` in wire format).
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(EntryKind::SystemPrompt(content.into()))
    }

    /// Create a developer/system-message entry. Maps to `Role::Developer` in wire format.
    pub fn system_message(content: impl Into<String>) -> Self {
        Self::developer(content, None, None)
    }

    /// Create a reminder entry that prepends context to the next user turn.
    pub fn reminder(content: impl Into<String>) -> Self {
        Self::developer(content, Some("reminder"), None)
    }

    /// Create the reminder that asks the model to carry on after compaction
    /// summarized away the request it was working on. Keeps the request in
    /// metadata so a second compaction in the same turn can repeat it.
    fn continuation(request: Option<String>) -> Self {
        let mut content = CONTINUATION_NOTE.to_string();
        if let Some(request) = &request {
            content.push_str("\n\nThe user's request, verbatim:\n\n");
            content.push_str(request);
        }
        let metadata = request.map(|request| serde_json::json!({ "continues": request }));
        Self::developer(content, Some("reminder"), metadata)
    }

    /// The request a continuation note repeats, if this entry is one.
    fn continued_request(&self) -> Option<&str> {
        self.tagged("reminder")?["continues"].as_str()
    }

    /// Create a plain-text user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::user_with_parts(content, Vec::new())
    }

    /// Create a user message with multimodal attachments (images, documents, etc.).
    pub fn user_with_parts(content: impl Into<String>, parts: Vec<ContentPart>) -> Self {
        Self::new(EntryKind::User {
            content: content.into(),
            parts: (!parts.is_empty()).then_some(parts),
        })
    }

    /// Create a plain assistant response.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::assistant_with_tool_calls(content, Vec::new(), None)
    }

    /// Create an assistant response with optional reasoning trace.
    pub fn assistant_with_reasoning(content: impl Into<String>, reasoning: Option<String>) -> Self {
        Self::assistant_with_tool_calls(content, Vec::new(), reasoning)
    }

    /// Create an assistant response that includes tool call requests.
    pub fn assistant_with_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<ToolCall>,
        reasoning: Option<String>,
    ) -> Self {
        Self::new(EntryKind::Assistant {
            content: content.into(),
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            reasoning: reasoning.filter(|r| !r.is_empty()),
            reasoning_details: ReasoningDetails::default(),
            reasoning_model: None,
            reasoning_prefix: None,
        })
    }

    /// Attach complete reasoning state and its source model for safe replay.
    pub fn with_reasoning_details(mut self, details: ReasoningDetails, model: Model) -> Self {
        if let EntryKind::Assistant {
            reasoning_details,
            reasoning_model,
            ..
        } = &mut self.kind
        {
            *reasoning_details = details;
            *reasoning_model = Some(model);
        }
        self
    }

    pub(crate) fn with_reasoning_prefix(mut self, prefix: Option<String>) -> Self {
        if let EntryKind::Assistant {
            reasoning_prefix, ..
        } = &mut self.kind
        {
            *reasoning_prefix = prefix;
        }
        self
    }

    /// Estimated request bytes, including tool arguments and reasoning state.
    pub(crate) fn request_bytes(&self) -> usize {
        let mut bytes = self.content().len();
        if let EntryKind::Assistant {
            reasoning,
            reasoning_details,
            tool_calls,
            ..
        } = &self.kind
        {
            bytes = bytes.saturating_add(if reasoning_details.is_empty() {
                reasoning.as_ref().map_or(0, String::len)
            } else {
                reasoning_details.estimated_bytes()
            });
            for call in tool_calls.iter().flatten() {
                bytes = bytes
                    .saturating_add(call.arguments.to_string().len())
                    .saturating_add(call.id.len())
                    .saturating_add(call.name.len());
            }
        }
        bytes
    }

    fn summary_content(&self) -> String {
        let mut content = self.summary_text().to_owned();
        if let EntryKind::Assistant {
            tool_calls: Some(calls),
            ..
        } = &self.kind
        {
            let names: Vec<&str> = calls.iter().map(|call| call.name.as_str()).collect();
            content.push_str(&format!("\n[tool calls: {}]", names.join(", ")));
            for call in calls {
                content.push_str(&format!(
                    "\n{} arguments: {}",
                    call.name,
                    without_blobs(&call.arguments.to_string())
                ));
            }
        }
        content
    }

    /// Create a tool execution result, linked to its originating call by `call_id`.
    /// File data printed in `output` is left out.
    pub fn tool(call_id: impl Into<String>, output: impl Into<String>) -> Self {
        Self::tool_with_parts(call_id, output, Vec::new())
    }

    /// Create a tool result with multimodal content.
    pub fn tool_with_parts(
        call_id: impl Into<String>,
        output: impl Into<String>,
        parts: Vec<ContentPart>,
    ) -> Self {
        let output = output.into();
        let output = match without_blobs(&output) {
            Cow::Borrowed(_) => output,
            Cow::Owned(kept) => kept,
        };
        Self::new(EntryKind::Tool {
            call_id: call_id.into(),
            output,
            parts,
        })
    }

    /// Create a memory injection entry with search score metadata.
    pub fn memory(content: impl Into<String>, id: impl Into<String>, score: f64) -> Self {
        let metadata = serde_json::json!({"id": id.into(), "score": score});
        Self::developer(content, Some("memory"), Some(metadata))
    }

    /// Create an agent progress entry for subagent status updates.
    pub fn agent_progress(id: impl Into<String>, content: impl Into<String>) -> Self {
        let metadata = serde_json::json!({"id": id.into()});
        Self::developer(content, Some("agent_progress"), Some(metadata))
    }

    /// Create a compaction summary checkpoint for earlier history.
    pub fn summary(content: impl Into<String>) -> Self {
        Self::summary_keeping(content, 0)
    }

    /// Create a summary checkpoint that keeps the `kept` entries before it
    /// in the transcript as the start of the active context.
    fn summary_keeping(content: impl Into<String>, kept: usize) -> Self {
        let metadata = serde_json::json!({ KEPT_FIELD: kept });
        Self::developer(content, Some("summary"), Some(metadata))
    }

    /// Keep `messages` for the next compaction, and repeat them after the
    /// summary, except one that the continuation note repeats already.
    fn with_user_messages(mut self, messages: &[String], continued: Option<&str>) -> Self {
        if let EntryKind::Developer {
            content,
            metadata: Some(metadata),
            ..
        } = &mut self.kind
            && !messages.is_empty()
        {
            metadata[USER_MESSAGES_FIELD] = serde_json::json!(messages);
            let mut shown = messages;
            if let Some((last, rest)) = messages.split_last()
                && Some(last.as_str()) == continued
            {
                shown = rest;
            }
            if !shown.is_empty() {
                content.push_str(USER_MESSAGES_HEADER);
                for message in shown {
                    content.push_str(&format!("\n\n<user_message>\n{message}\n</user_message>"));
                }
            }
        }
        self
    }

    /// The user messages this summary carries.
    fn carried_user_messages(&self) -> Vec<String> {
        match &self.kind {
            EntryKind::Developer {
                metadata: Some(metadata),
                ..
            } if self.is_summary() || self.is_native_checkpoint() => metadata
                .get(USER_MESSAGES_FIELD)
                .and_then(|messages| serde_json::from_value(messages.clone()).ok())
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// The content of a compaction summary without the user messages it
    /// repeats for the model, which a transcript shows already.
    pub fn summary_text(&self) -> &str {
        let content = self.content();
        if self.carried_user_messages().is_empty() {
            return content;
        }
        content
            .split_once(USER_MESSAGES_HEADER)
            .map_or(content, |(summary, _)| summary)
    }

    /// The number of transcript entries just before this checkpoint that stay
    /// in the active context, for a checkpoint that records it.
    pub fn kept(&self) -> Option<usize> {
        let metadata = self
            .tagged("summary")
            .or_else(|| self.tagged(NATIVE_COMPACTION_TAG))?;
        usize::try_from(metadata.get(KEPT_FIELD)?.as_u64()?).ok()
    }

    /// A transcript line that undoes the last `dropped` entries. It is never
    /// part of the conversation.
    fn rewind(dropped: usize) -> Self {
        let metadata = serde_json::json!({ DROPPED_FIELD: dropped });
        Self::developer("", Some(REWIND_TAG), Some(metadata))
    }

    /// How many entries a rewind line undoes, if this entry is one.
    pub fn rewound(&self) -> Option<usize> {
        let metadata = self.tagged(REWIND_TAG)?;
        usize::try_from(metadata.get(DROPPED_FIELD)?.as_u64()?).ok()
    }

    /// Whether this entry is a native compaction checkpoint.
    pub fn is_native_checkpoint(&self) -> bool {
        self.has_tag(NATIVE_COMPACTION_TAG)
    }

    /// Whether this entry belongs in the saved transcript. Memories,
    /// reminders and subagent progress are rebuilt for each turn.
    pub fn persists(&self) -> bool {
        !self.is_memory() && !self.is_reminder() && !self.is_agent_progress()
    }

    // -- Accessors ---------------------------------------------------------

    /// Get the effective role string of this entry for wire-format serialization.
    pub fn role(&self) -> &'static str {
        match &self.kind {
            EntryKind::SystemPrompt(_) => "system",
            EntryKind::Developer { .. } => "developer",
            EntryKind::User { .. } => "user",
            EntryKind::Assistant { .. } => "assistant",
            EntryKind::Tool { .. } => "tool",
        }
    }

    /// Convert this entry to a wire-format [`Message`].
    pub fn to_message(&self) -> Message {
        match &self.kind {
            EntryKind::SystemPrompt(text) => Message::system(text),
            EntryKind::Developer {
                content,
                tag,
                metadata,
            } => {
                if tag.as_deref() == Some("agent_progress") {
                    let id = metadata
                        .as_ref()
                        .and_then(|m| m["id"].as_str())
                        .unwrap_or("?");
                    Message::developer(format!("[Agent {id} progress]\n{content}"))
                } else {
                    Message::developer(content)
                }
            }
            EntryKind::User { content, parts } => {
                if let Some(parts) = parts {
                    Message::user_with_parts(content, parts.clone())
                } else {
                    Message::user(content)
                }
            }
            EntryKind::Assistant {
                content,
                tool_calls,
                reasoning,
                reasoning_details,
                ..
            } => {
                let mut message = if let Some(tc) = tool_calls {
                    Message::assistant_with_tool_calls(content, tc.clone())
                } else {
                    Message::assistant(content)
                };
                message.reasoning = reasoning.clone();
                message.reasoning_details = reasoning_details.clone();
                message
            }
            // Histories saved before tools kept file data out of their output.
            EntryKind::Tool {
                call_id,
                output,
                parts,
            } => {
                let mut message = Message::tool_result(call_id, without_blobs(output));
                // Loaded tools belong to the result itself; media goes in a
                // separate message (see `to_messages`).
                let references: Vec<ContentPart> = parts
                    .iter()
                    .filter(|part| matches!(part, ContentPart::ToolReference { .. }))
                    .cloned()
                    .collect();
                if !references.is_empty() {
                    message.parts = Some(references);
                }
                message
            }
        }
    }

    /// Get a reference to the entry's text content.
    pub fn content(&self) -> &str {
        match &self.kind {
            EntryKind::SystemPrompt(s)
            | EntryKind::Developer { content: s, .. }
            | EntryKind::User { content: s, .. }
            | EntryKind::Assistant { content: s, .. } => s,
            EntryKind::Tool { output, .. } => output,
        }
    }

    /// Get the reasoning trace, if any.
    pub fn reasoning(&self) -> Option<&str> {
        match &self.kind {
            EntryKind::Assistant { reasoning, .. } => reasoning.as_deref(),
            _ => None,
        }
    }

    /// Replace the entry's text content.
    pub fn set_content(&mut self, new: String) {
        if self.content() != new {
            self.invalidate_native_reasoning();
        }
        match &mut self.kind {
            EntryKind::SystemPrompt(s)
            | EntryKind::Developer { content: s, .. }
            | EntryKind::User { content: s, .. }
            | EntryKind::Assistant { content: s, .. } => *s = new,
            EntryKind::Tool { output, .. } => *output = new,
        }
    }

    fn invalidate_native_reasoning(&mut self) {
        if let EntryKind::Assistant {
            reasoning_details,
            reasoning,
            reasoning_model,
            ..
        } = &mut self.kind
            && (reasoning_details
                .native_items(NativeReasoningFormat::Anthropic)
                .is_some()
                || reasoning_details
                    .native_items(NativeReasoningFormat::Responses)
                    .is_some()
                || reasoning_details
                    .native_items(NativeReasoningFormat::Mistral)
                    .is_some())
        {
            *reasoning_details = ReasoningDetails::default();
            *reasoning = None;
            *reasoning_model = None;
        }
    }

    /// Returns `true` if this entry is the system prompt (`EntryKind::SystemPrompt`). Distinct from [`Self::is_system_message`], which checks for developer messages.
    pub fn is_system(&self) -> bool {
        matches!(self.kind, EntryKind::SystemPrompt(_))
    }

    /// Returns `true` if this entry is a developer-injected message (`EntryKind::Developer`).
    pub fn is_developer(&self) -> bool {
        matches!(self.kind, EntryKind::Developer { .. })
    }

    fn has_tag(&self, t: &str) -> bool {
        matches!(&self.kind, EntryKind::Developer { tag: Some(tag), .. } if tag == t)
    }

    /// The metadata of a developer entry tagged `t`, if it has both.
    fn tagged(&self, t: &str) -> Option<&serde_json::Value> {
        match &self.kind {
            EntryKind::Developer {
                tag: Some(tag),
                metadata,
                ..
            } if tag == t => metadata.as_ref(),
            _ => None,
        }
    }

    /// Returns `true` if this entry is a developer message without a tag (`EntryKind::Developer { tag: None, .. }`). This maps to `Role::Developer` in wire format. Distinct from [`Self::is_system`], which checks for the system prompt.
    pub fn is_system_message(&self) -> bool {
        matches!(&self.kind, EntryKind::Developer { tag: None, .. })
    }

    /// Returns `true` if this entry is a user message.
    pub fn is_user(&self) -> bool {
        matches!(self.kind, EntryKind::User { .. })
    }

    /// Returns `true` if this entry is an assistant response.
    pub fn is_assistant(&self) -> bool {
        matches!(self.kind, EntryKind::Assistant { .. })
    }

    /// Returns `true` if this entry is a tool result.
    pub fn is_tool(&self) -> bool {
        matches!(self.kind, EntryKind::Tool { .. })
    }

    /// Returns `true` if this entry is a memory injection.
    pub fn is_memory(&self) -> bool {
        self.has_tag("memory")
    }

    /// Returns `true` if this entry is a reminder.
    pub fn is_reminder(&self) -> bool {
        self.has_tag("reminder")
    }

    /// Returns `true` if this entry holds the interaction mode instruction.
    pub fn is_interaction_mode(&self) -> bool {
        self.has_tag("interaction_mode")
    }

    /// Returns `true` if this entry is a compaction summary.
    pub fn is_summary(&self) -> bool {
        self.has_tag("summary")
    }

    /// Returns `true` if this entry contains subagent progress information.
    pub fn is_agent_progress(&self) -> bool {
        self.has_tag("agent_progress")
    }
}

// ---------------------------------------------------------------------------
// Conversation
// ---------------------------------------------------------------------------

/// Ordered sequence of conversation entries.
///
/// The conversation is the mutable IR that flows through each agent turn. It is
/// caller-owned (the [`Agent`](super::Agent) borrows it during a turn). Entries are
/// serializable to/from JSON for session persistence.
///
/// # Entry kinds and wire mapping
///
/// Each entry carries an [`EntryKind`] tag that determines how it maps to LLM
/// wire format in [`to_messages`](Self::to_messages):
///
/// | Kind | Wire role | Notes |
/// |------|-----------|-------|
/// | `SystemPrompt` | `system` | Always position 0 |
/// | `Developer` | `developer` | System messages, reminders, memories, summaries, agent progress (differentiated by `tag`) |
/// | `User` | `user` | Plain text or multimodal parts |
/// | `Assistant` | `assistant` | May include tool calls |
/// | `Tool` | `tool` | Linked to assistant by `call_id` |
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conversation {
    entries: Vec<ConversationEntry>,
    #[serde(skip)]
    compaction_context: Option<CompactionContext>,
    #[serde(default, skip)]
    last_turn_start: Option<usize>,
    /// Entries not yet written to the transcript, oldest first. `None` when
    /// the conversation is not saved.
    #[serde(default, skip)]
    unsaved: Option<Vec<ConversationEntry>>,
    /// The last request as the provider counted it.
    #[serde(default, skip)]
    measured: Option<Measured>,
}

#[derive(Debug, Clone, Copy)]
struct Measured {
    prompt: u32,
    completion: u32,
    /// How many entries the request and its reply cover.
    entries: usize,
}

/// A summary in parts failed after some of them were paid for.
#[derive(Debug, thiserror::Error)]
#[error("{reason}")]
pub(crate) struct PartFailed {
    pub(crate) usage: TokenUsage,
    reason: String,
}

// ---------------------------------------------------------------------------
// Compaction tuning
// ---------------------------------------------------------------------------

/// Maximum silence without progress during a compaction LLM call before giving up.
const COMPACTION_TIMEOUT_SECS: u64 = 600;
/// Maximum silence without progress for Gemini compaction calls, whose thinking traces progress slowly.
const GEMINI_COMPACTION_TIMEOUT_SECS: u64 = 1_200;

fn compaction_timeout_secs(model: &Model) -> u64 {
    if model.is_gemini() {
        GEMINI_COMPACTION_TIMEOUT_SECS
    } else {
        COMPACTION_TIMEOUT_SECS
    }
}
/// Added after a compaction that lands mid-task, so the model carries on
/// instead of answering the summary.
const CONTINUATION_NOTE: &str = "The conversation was compacted while you were working. \
    The summary above covers what happened so far. Carry on with the task from where you \
    stopped: do not ask the user anything first, do not repeat finished work, and do not \
    stop to report the compaction. Keep replies and progress updates in the language of the user's \
    request unless they asked for another language (default to English when unclear), even if the \
    summary uses another language.";
/// Rough characters-per-token heuristic for sizing input.
pub(crate) const CHARS_PER_TOKEN: usize = 2;
/// Tokens we reserve for the compaction model's response.
const RESPONSE_BUDGET_TOKENS: u32 = 12_000;
/// Tokens we reserve for the system prompt and trailing instruction.
const SYSTEM_OVERHEAD_TOKENS: u32 = 2_000;
/// Most tokens of user messages a summary repeats verbatim. A small window
/// takes at most a tenth.
const USER_MESSAGE_TOKENS: u32 = 20_000;
/// Floor on input budget so small-context models still get a usable window.
const MIN_INPUT_CHARS: usize = 4_096;
/// Bytes per token when measuring the next request. Closer than
/// [`CHARS_PER_TOKEN`], since a request that fits needs no compaction.
const BYTES_PER_TOKEN: usize = 4;
/// About what a model counts for one image.
const IMAGE_TOKENS: usize = 1_800;
/// Most requests one compaction makes for a history over the input limit.
const MAX_COMPACTION_PARTS: usize = 4;
/// What is left of a long tool result when the history is over the input limit.
const SHORTENED_OUTPUT_CHARS: usize = 2_000;
/// Conservative default when the provider can't report a context window.
const DEFAULT_CONTEXT_WINDOW: u32 = 32_000;

/// Tool names whose calls indicate a file was *read* during a span.
const READ_TOOLS: &[&str] = &[
    "file_read",
    "read_lines",
    "glob",
    "grep",
    "image_read",
    "attach",
];
/// Tool names whose calls indicate a file was *modified* during a span.
const MODIFY_TOOLS: &[&str] = &[
    "file_write",
    "file_delete",
    "str_replace",
    "str_replace_regex",
];

/// Build a deterministic `## Files Touched` markdown block from the tool calls
/// in a summarized span, classifying each touched path as read or modified.
///
/// Returns `None` when no file-touching tool calls are present. Paths are
/// de-duplicated, preserve first-seen order, and a path that was ever modified
/// is reported only under Modified.
fn files_touched_block(entries: &[&ConversationEntry]) -> Option<String> {
    let mut read: Vec<String> = Vec::new();
    let mut modified: Vec<String> = Vec::new();

    for entry in entries {
        let EntryKind::Assistant {
            tool_calls: Some(calls),
            ..
        } = &entry.kind
        else {
            continue;
        };
        for call in calls {
            let Some(path) = call
                .arguments
                .get("path")
                .or_else(|| call.arguments.get("file_path"))
                .and_then(|v| v.as_str())
            else {
                continue;
            };
            let name = call.name.as_str();
            if MODIFY_TOOLS.contains(&name) {
                if !modified.iter().any(|p| p == path) {
                    modified.push(path.to_string());
                }
            } else if READ_TOOLS.contains(&name) && !read.iter().any(|p| p == path) {
                read.push(path.to_string());
            }
        }
    }

    // A modified file is more salient than a read of the same path.
    read.retain(|p| !modified.iter().any(|m| m == p));

    if read.is_empty() && modified.is_empty() {
        return None;
    }

    let mut out = String::from("## Files Touched");
    if !modified.is_empty() {
        out.push_str("\n### Modified");
        for p in &modified {
            out.push_str("\n- ");
            out.push_str(p);
        }
    }
    if !read.is_empty() {
        out.push_str("\n### Read");
        for p in &read {
            out.push_str("\n- ");
            out.push_str(p);
        }
    }
    Some(out)
}

/// Whether both name one model at one provider, whatever their aliases.
fn same_model(a: &Model, b: &Model) -> bool {
    a.provider == b.provider && a.capability_name() == b.capability_name()
}

/// Whether an entry past the system-prompt prefix goes into an LLM summary.
/// Shared by [`Conversation::summarizable_entry_count`] and the compaction
/// body so the size gate counts exactly what would be summarized.
fn is_summarizable(e: &ConversationEntry) -> bool {
    let excluded = e.is_memory()
        || e.is_reminder()
        || e.is_interaction_mode()
        || (e.has_tag(NATIVE_COMPACTION_TAG) && e.kept().is_none())
        || matches!(e.kind, EntryKind::SystemPrompt(_));
    !excluded
        && (!e.content().is_empty()
            || matches!(&e.kind, EntryKind::Assistant { tool_calls: Some(calls), .. } if !calls.is_empty()))
}

/// How much a checkpoint repeats of what the user wrote, in a window of this
/// many tokens.
fn carried_chars(window: u32) -> usize {
    USER_MESSAGE_TOKENS.min(window / 10) as usize * CHARS_PER_TOKEN
}

/// The start and end of a tool result, for a history that is too long.
fn shortened(text: &str) -> String {
    let head = text.floor_char_boundary(SHORTENED_OUTPUT_CHARS / 2);
    let tail = text.ceil_char_boundary(text.len().saturating_sub(SHORTENED_OUTPUT_CHARS / 2));
    let note = "\n[... left out ...]\n";
    if head + note.len() >= tail {
        return text.to_owned();
    }
    format!("{}{note}{}", &text[..head], &text[tail..])
}

/// Divide `messages` into parts of at most `limit` bytes of text, in order.
/// A longer message is divided too.
fn split_messages(messages: Vec<Message>, limit: usize) -> Vec<Vec<Message>> {
    let mut parts = vec![Vec::new()];
    let mut room = limit;
    let mut add = |message: Message| {
        if message.content.len() > room {
            parts.push(Vec::new());
            room = limit;
        }
        room = room.saturating_sub(message.content.len());
        if let Some(part) = parts.last_mut() {
            part.push(message);
        }
    };
    for mut message in messages {
        while message.content.len() > limit {
            let rest = message
                .content
                .split_off(message.content.floor_char_boundary(limit));
            let next = Message {
                content: rest,
                parts: None,
                ..message.clone()
            };
            add(std::mem::replace(&mut message, next));
        }
        add(message);
    }
    parts
}

/// The usage of two requests as one. The charge is known only if both are.
fn sum(first: TokenUsage, second: TokenUsage) -> TokenUsage {
    TokenUsage {
        billed_usd: first.billed_usd.zip(second.billed_usd).map(|(a, b)| a + b),
        prompt_tokens: first.prompt_tokens.saturating_add(second.prompt_tokens),
        completion_tokens: first
            .completion_tokens
            .saturating_add(second.completion_tokens),
        total_tokens: first.total_tokens.saturating_add(second.total_tokens),
        cache_read_tokens: first
            .cache_read_tokens
            .saturating_add(second.cache_read_tokens),
        cache_creation_tokens: first
            .cache_creation_tokens
            .saturating_add(second.cache_creation_tokens),
        cache_creation_1h_tokens: first
            .cache_creation_1h_tokens
            .saturating_add(second.cache_creation_1h_tokens),
        reasoning_tokens: first
            .reasoning_tokens
            .saturating_add(second.reasoning_tokens),
        ..second
    }
}

/// Finish with a user turn. Some providers move developer messages into the
/// system instruction, leaving an unsupported assistant prefill.
fn finish_with(messages: &mut Vec<Message>, instruction: &str) {
    if let Some(last) = messages.last_mut()
        && last.role == Role::User
    {
        last.content.push_str("\n\n");
        last.content.push_str(instruction);
    } else {
        messages.push(Message::user(instruction));
    }
}

/// Ask for a summary of `part`, or for an update of `prior` with it. The request
/// is made for the user of `agent`, on the hosts its requests may use.
fn summary_request(
    model: &Model,
    prior: Option<&str>,
    part: Vec<Message>,
    max_output_tokens: u32,
    agent: Option<&AgentLlmConfig>,
) -> CompletionRequest {
    let mut messages = Vec::with_capacity(part.len() + 3);
    messages.push(Message::system(match prior {
        Some(_) => COMPACTION_PROMPT_ITERATIVE,
        None => COMPACTION_PROMPT,
    }));
    messages.extend(prior.map(Message::developer));
    messages.extend(part);
    finish_with(
        &mut messages,
        "Now produce the summary as instructed in the system prompt.",
    );
    CompletionRequest {
        model: model.clone(),
        messages,
        tools: vec![],
        max_tokens: Some(max_output_tokens),
        reasoning: ReasoningLevel::Off,
        reasoning_summary: None,
        sampling: SamplingParams {
            temperature: Some(Decimal::new(3, 1)),
            ..Default::default()
        },
        modalities: vec![],
        audio_config: None,
        image_config: None,
        user: agent.and_then(|llm| llm.user.clone()),
        provider_preferences: agent.and_then(|llm| llm.provider_preferences.clone()),
        // The summary shares no prefix with the agent's requests to cache.
        session_id: None,
    }
}

/// Run one summary request. Returns `None` when the model wrote nothing.
async fn request_summary(
    provider: &dyn LlmProvider,
    request: CompletionRequest,
) -> anyhow::Result<Option<(String, TokenUsage)>> {
    let model = request.model.clone();
    // Bounded by an inactivity timeout reset on content or reasoning progress,
    // so slow thinking traces can finish while stalled streams still fail cleanly.
    let timeout_secs = compaction_timeout_secs(&model);
    let timeout = std::time::Duration::from_secs(timeout_secs);
    let mut stream = provider.complete(request);
    let mut summary = String::new();
    let mut usage = TokenUsage::default();
    let mut finish_reason = None;
    let mut reasoning_chars = 0usize;
    let mut deadline = tokio::time::Instant::now() + timeout;
    while let Some(result) = match tokio::time::timeout_at(deadline, stream.next()).await {
        Ok(next) => next,
        Err(_) => {
            tracing::warn!(
                model = %model,
                "Compaction LLM call timed out after {timeout_secs}s without progress"
            );
            return Err(anyhow::anyhow!(
                "compaction timed out after {timeout_secs}s without progress"
            ));
        }
    } {
        match result {
            Ok(StreamEvent::ContentDelta(delta)) => {
                if !delta.is_empty() {
                    deadline = tokio::time::Instant::now() + timeout;
                }
                summary.push_str(&delta);
            }
            Ok(StreamEvent::ReasoningDelta(delta)) => {
                if !delta.is_empty() {
                    reasoning_chars += delta.len();
                    deadline = tokio::time::Instant::now() + timeout;
                }
            }
            Ok(StreamEvent::ReasoningDetailsDelta(details)) => {
                if !details.is_empty() {
                    deadline = tokio::time::Instant::now() + timeout;
                }
            }
            Ok(StreamEvent::Usage(u)) => usage = u,
            Ok(StreamEvent::Finished(reason)) => finish_reason = Some(reason),
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(model = %model, "Compaction LLM stream error: {e}");
                return Err(anyhow::anyhow!("compaction stream error: {e}"));
            }
        }
    }

    if summary.trim().is_empty() {
        tracing::warn!(
            model = %model,
            ?finish_reason,
            reasoning_chars,
            prompt_tokens = usage.prompt_tokens,
            completion_tokens = usage.completion_tokens,
            "Compaction LLM call returned empty summary, skipping"
        );
        return Ok(None);
    }
    Ok(Some((summary, usage)))
}

impl Conversation {
    pub fn interaction_mode(&self) -> InteractionMode {
        let Some(saved) = self
            .entries
            .iter()
            .find_map(|entry| entry.tagged("interaction_mode"))
        else {
            return InteractionMode::default();
        };
        serde_json::from_value(saved.clone()).unwrap_or_else(|error| {
            tracing::warn!(%error, "Invalid saved interaction mode; using Act mode");
            InteractionMode::default()
        })
    }

    /// Replace the mode instruction without growing the conversation on each switch.
    pub fn set_interaction_mode(&mut self, mode: InteractionMode) {
        let new = ConversationEntry::developer(
            mode.developer_instruction(),
            Some("interaction_mode"),
            Some(serde_json::json!(mode)),
        );
        let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.is_interaction_mode())
        else {
            self.add(new);
            return;
        };
        if entry.content() == new.content()
            && entry.tagged("interaction_mode") == new.tagged("interaction_mode")
        {
            return;
        }
        entry.kind = new.kind;
        // The saved line is the old mode: write the new one after it.
        let entry = entry.clone();
        self.enqueue(&entry);
    }

    /// Create an empty conversation.
    pub fn new() -> Self {
        Self {
            compaction_context: None,
            entries: Vec::new(),
            last_turn_start: None,
            measured: None,
            unsaved: None,
        }
    }

    /// Create a conversation pre-seeded with a system prompt.
    pub fn with_system(content: impl Into<String>) -> Self {
        let mut conv = Self::new();
        conv.add(ConversationEntry::system(content));
        conv
    }

    /// Append an entry to the conversation.
    pub fn add(&mut self, entry: ConversationEntry) {
        self.enqueue(&entry);
        self.entries.push(entry);
    }

    /// Add the lines of a saved transcript, oldest first, applying their
    /// rewinds and compactions so that only the active context stays. System
    /// prompts are left out. For a conversation that does not track saves.
    pub fn replay(&mut self, transcript: Vec<ConversationEntry>) {
        for entry in transcript {
            if let Some(dropped) = entry.rewound() {
                self.truncate(self.entries.len().saturating_sub(dropped));
                continue;
            }
            if entry.is_system() {
                continue;
            }

            // A compaction line keeps the lines it says it kept. A summary
            // without a count, from an older version, keeps none.
            let kept = (entry.is_summary() || entry.is_native_checkpoint())
                .then(|| entry.kept().or(entry.is_summary().then_some(0)))
                .flatten();
            match kept {
                Some(kept) => {
                    let prefix = self.compaction_prefix();
                    let split = self.entries.len().saturating_sub(kept).max(prefix);
                    let tail = self.entries.split_off(split);
                    self.drop_history(self.entries.len());
                    self.entries.push(entry);
                    self.entries.extend(tail);
                }
                None => self.add(entry),
            }
        }
    }

    fn enqueue(&mut self, entry: &ConversationEntry) {
        if let Some(queue) = &mut self.unsaved
            && entry.persists()
        {
            queue.push(entry.clone());
        }
    }

    /// Start recording what has to be written to the transcript, beginning
    /// with every entry now in the conversation.
    pub fn track_saves(&mut self) {
        self.unsaved = Some(
            self.entries
                .iter()
                .filter(|entry| entry.persists())
                .cloned()
                .collect(),
        );
    }

    /// Record that the entries now in the conversation are on disk.
    pub fn mark_saved(&mut self) {
        if let Some(queue) = &mut self.unsaved {
            queue.clear();
        }
    }

    /// Take the entries to append to the transcript, oldest first. A
    /// checkpoint comes after the entries it kept and carries how many.
    pub fn take_unsaved(&mut self) -> Vec<ConversationEntry> {
        self.unsaved
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Put back entries from [`take_unsaved`](Self::take_unsaved) that could
    /// not be written, ahead of anything added since.
    pub fn restore_unsaved(&mut self, mut entries: Vec<ConversationEntry>) {
        if let Some(queue) = &mut self.unsaved {
            entries.append(queue);
            *queue = entries;
        }
    }

    /// Keep only the first `len` entries. Unsaved ones among those removed
    /// are forgotten; saved ones stay in the transcript, and a rewind line
    /// queued after the rest tells a reader to undo them.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.entries.len() {
            return;
        }
        let removed = self.entries[len..]
            .iter()
            .filter(|entry| entry.persists() && !entry.is_interaction_mode())
            .count();
        self.entries.truncate(len);
        self.measured = self.measured.filter(|measured| measured.entries <= len);
        if self.last_turn_start.is_some_and(|start| start > len) {
            self.last_turn_start = Some(len);
        }
        let Some(queue) = &mut self.unsaved else {
            return;
        };
        // Unsaved entries are the newest, so they go first.
        let unsaved = queue.iter().filter(|e| !e.is_interaction_mode()).count();
        let forgotten = removed.min(unsaved);
        let mut keep = unsaved - forgotten;
        queue.retain(|entry| {
            if entry.is_interaction_mode() {
                return true;
            }
            let kept = keep > 0;
            keep = keep.saturating_sub(1);
            kept
        });
        if removed > forgotten {
            queue.push(ConversationEntry::rewind(removed - forgotten));
        }
    }

    /// View the entry history.
    pub fn entries(&self) -> &[ConversationEntry] {
        &self.entries
    }

    /// Mutable access to the entry history.
    pub fn entries_mut(&mut self) -> &mut Vec<ConversationEntry> {
        self.measured = None;
        &mut self.entries
    }

    /// Drop the entries `keep` refuses. The last request then no longer says
    /// how large the next one is.
    fn retain(&mut self, keep: impl FnMut(&ConversationEntry) -> bool) {
        let before = self.entries.len();
        self.entries.retain(keep);
        if self.entries.len() < before {
            self.measured = None;
        }
    }

    /// Clear all entries.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.measured = None;
        self.last_turn_start = None;
    }

    /// Mark the current position as the start of the latest turn.
    pub fn mark_turn_start(&mut self) {
        self.last_turn_start = Some(self.entries.len());
    }

    /// Entries added since the last [`mark_turn_start`](Self::mark_turn_start) call.
    pub fn last_turn(&self) -> &[ConversationEntry] {
        match self.last_turn_start {
            Some(idx) if idx < self.entries.len() => &self.entries[idx..],
            _ => &[],
        }
    }

    /// Set or replace the system prompt. If the first entry is already a
    /// System entry, it is replaced. Otherwise a new one is prepended.
    pub fn set_system(&mut self, content: impl Into<String>) {
        let entry = ConversationEntry::system(content);
        if self.entries.first().is_some_and(|e| e.is_system()) {
            self.entries[0] = entry;
        } else {
            self.enqueue(&entry);
            self.entries.insert(0, entry);
        }
    }

    /// Replace entry at index 0 or push if empty.
    pub fn replace_first(&mut self, entry: ConversationEntry) {
        if self.entries.is_empty() {
            self.entries.push(entry);
        } else {
            self.entries[0] = entry;
        }
    }

    /// Ensure every assistant tool call has a matching tool result and vice
    /// versa. Unpaired tool calls are stripped from their assistant entry (the
    /// assistant text is kept) and orphan tool-result entries are removed.
    ///
    /// Also enforces adjacency: tool-result entries are moved to immediately
    /// follow their corresponding assistant entry. OpenAI (and compatible
    /// APIs) require tool messages right after the assistant that made the
    /// call — any interleaved reminder/memory/progress entry would cause a
    /// 400 error.
    pub fn sanitize(&mut self) {
        // IDs can repeat across responses. Pair each result with the latest
        // preceding unmatched occurrence, then restore adjacency per exchange.
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        struct CallPosition {
            assistant: usize,
            call: usize,
        }
        let mut pending: HashMap<&str, Vec<CallPosition>> = HashMap::new();
        let mut pairs = HashMap::new();
        for (index, entry) in self.entries.iter().enumerate() {
            match &entry.kind {
                EntryKind::Assistant {
                    tool_calls: Some(calls),
                    ..
                } => {
                    for (call, tool) in calls.iter().enumerate() {
                        pending.entry(&tool.id).or_default().push(CallPosition {
                            assistant: index,
                            call,
                        });
                    }
                }
                EntryKind::Tool { call_id, .. } => {
                    if let Some(position) = pending.get_mut(call_id.as_str()).and_then(Vec::pop) {
                        pairs.insert(position, index);
                    }
                }
                _ => {}
            }
        }
        let mut entries: Vec<_> = std::mem::take(&mut self.entries)
            .into_iter()
            .map(Some)
            .collect();
        for index in 0..entries.len() {
            let Some(mut entry) = entries[index].take() else {
                continue;
            };
            if entry.is_tool() {
                continue;
            }
            let mut results = Vec::new();
            let mut changed = false;
            if let EntryKind::Assistant {
                tool_calls: Some(calls),
                ..
            } = &mut entry.kind
            {
                let before = calls.len();
                let mut call = 0;
                calls.retain(|_| {
                    let position = CallPosition {
                        assistant: index,
                        call,
                    };
                    call += 1;
                    if let Some(result) = pairs
                        .get(&position)
                        .and_then(|result| entries[*result].take())
                    {
                        results.push(result);
                        true
                    } else {
                        false
                    }
                });
                changed = before != calls.len();
                if calls.is_empty()
                    && let EntryKind::Assistant { tool_calls, .. } = &mut entry.kind
                {
                    *tool_calls = None;
                }
            }
            if changed {
                entry.invalidate_native_reasoning();
            }
            self.entries.push(entry);
            self.entries.extend(results);
        }
    }

    /// Remove all Memory entries.
    pub fn strip_memories(&mut self) {
        self.retain(|e| !e.is_memory());
    }

    /// Remove unused reminders while preserving the input of signed responses.
    pub fn strip_reminders(&mut self) {
        let bound = self.entries.iter().rposition(|entry| {
            matches!(&entry.kind,
            EntryKind::Assistant { reasoning_details, reasoning_prefix: Some(_), .. }
                if reasoning_details.is_context_bound())
        });
        let mut index = 0;
        self.retain(|entry| {
            let keep = bound.is_some_and(|bound| index < bound) || !entry.is_reminder();
            index += 1;
            keep
        });
    }

    /// Remove all agent progress entries.
    pub fn strip_agent_progress(&mut self) {
        self.retain(|e| !e.is_agent_progress());
    }

    /// Remove unused reminders, then push a new reminder.
    pub fn replace_reminder(&mut self, content: impl Into<String>) {
        self.strip_reminders();
        self.add(ConversationEntry::reminder(content));
    }

    /// Replace or insert an agent progress entry for the given subagent ID.
    pub fn replace_agent_progress(&mut self, id: impl Into<String>, content: impl Into<String>) {
        let id = id.into();
        self.retain(|e| {
            e.tagged("agent_progress")
                .is_none_or(|m| m["id"].as_str() != Some(&id))
        });
        self.add(ConversationEntry::agent_progress(id, content));
    }

    /// Collect all memory IDs referenced in this conversation's active entries.
    pub fn memory_ids(&self) -> HashSet<&str> {
        self.entries[self.active_start()..]
            .iter()
            .filter_map(|entry| entry.tagged("memory")?["id"].as_str())
            .filter(|id| !id.is_empty())
            .collect()
    }

    /// Remove memory entries whose similarity score falls below the threshold.
    pub fn strip_low_score_memories(&mut self, keep: usize) {
        let mut memory_entries: Vec<(usize, f64)> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| Some((i, e.tagged("memory")?["score"].as_f64().unwrap_or(0.0))))
            .collect();

        if memory_entries.len() <= keep {
            return;
        }

        memory_entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let to_remove: HashSet<usize> = memory_entries[keep..].iter().map(|(i, _)| *i).collect();

        let mut idx = 0;
        self.retain(|_| {
            let keep = !to_remove.contains(&idx);
            idx += 1;
            keep
        });
    }

    /// Find the content of the most recent assistant entry, if any.
    pub fn last_assistant_content(&self) -> Option<&str> {
        self.entries
            .iter()
            .rev()
            .find(|e| e.is_assistant())
            .map(|e| e.content())
    }

    // -- Wire format conversion -------------------------------------------

    /// Convert entries to LLM wire-format [`Message`] values.
    ///
    /// Entries map to messages according to their [`EntryKind`]. Tool images
    /// follow the corresponding group of tool results in a user message.
    ///
    /// Call [`sanitize`](Self::sanitize) before this if tool call/result pairing
    /// might be inconsistent (e.g. after session load with partial writes).
    pub fn to_messages(&self) -> Vec<Message> {
        self.messages_for_model(None, true)
    }

    /// Replay reasoning and native checkpoints only since the last model change.
    pub fn to_messages_for_model(&self, model: &Model) -> Vec<Message> {
        self.messages_for_model(Some(model), true)
    }

    fn reasoning_replay_start(&self, model: &Model) -> usize {
        self.entries
            .iter()
            .rposition(|entry| {
                matches!(&entry.kind, EntryKind::Assistant { reasoning_model, .. }
                if !reasoning_model.as_ref().is_some_and(|source| same_model(source, model)))
            })
            .map_or(0, |index| index + 1)
    }

    /// Keep the exact tool definitions and reasoning settings used by this agent.
    pub fn set_compaction_context(&mut self, llm: &AgentLlmConfig, tools: Vec<ToolDefinition>) {
        self.compaction_context = Some(CompactionContext {
            llm: llm.clone(),
            tools,
        });
    }

    /// The compaction context, when it was recorded for `model`.
    fn context_for(&self, model: &Model) -> Option<&CompactionContext> {
        self.compaction_context
            .as_ref()
            .filter(|context| same_model(&context.llm.model, model))
    }

    /// Fingerprint the tools and the entries of the active window before
    /// `end`: those since the previous checkpoint.
    fn source_digest(&self, end: usize) -> Option<String> {
        let start = self.entries[..end]
            .iter()
            .rposition(ConversationEntry::is_summary)
            .unwrap_or_else(|| self.compaction_prefix());
        self.window_digest(&self.entries[start..end])
    }

    fn window_digest(&self, window: &[ConversationEntry]) -> Option<String> {
        let tools = self
            .compaction_context
            .as_ref()
            .map_or(&[][..], |context| context.tools.as_slice());
        let mut hash = RequestPrefix::new(tools)?;
        for entry in window {
            if !entry.has_tag(NATIVE_COMPACTION_TAG)
                && !entry.is_memory()
                && !entry.is_reminder()
                && !entry.is_agent_progress()
                && !entry.is_interaction_mode()
            {
                hash.update(&entry.kind)?;
            }
        }
        Some(hash.digest())
    }

    fn native_checkpoint(&self, model: &Model) -> Option<(usize, ReasoningDetails)> {
        let replay_start = self.reasoning_replay_start(model);
        self.entries
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, entry)| {
                if index < replay_start {
                    return None;
                }
                let checkpoint =
                    NativeCheckpoint::deserialize(entry.tagged(NATIVE_COMPACTION_TAG)?).ok()?;
                (same_model(&checkpoint.model, model)
                    && checkpoint.source_digest == self.source_digest(index)?)
                .then_some((index, checkpoint.context))
            })
    }

    pub(crate) fn messages_without_checkpoint(&self, model: &Model) -> Vec<Message> {
        self.messages_for_model(Some(model), false)
    }

    fn messages_for_model(&self, model: Option<&Model>, use_checkpoint: bool) -> Vec<Message> {
        let mut msgs = Vec::with_capacity(self.entries.len());
        let replay_start = model.map_or(0, |model| self.reasoning_replay_start(model));
        let summary = self.entries.iter().rposition(ConversationEntry::is_summary);
        let native = model
            .filter(|_| use_checkpoint)
            .and_then(|model| self.native_checkpoint(model))
            .filter(|(index, _)| summary.is_none_or(|summary| *index > summary));
        let mut start = 0;
        let checkpoint = native
            .map(|(index, context)| (index, Some(context)))
            .or(summary.map(|index| (index, None)));
        if let Some((index, native)) = checkpoint {
            msgs.extend(
                self.entries[..self.compaction_prefix()]
                    .iter()
                    .map(ConversationEntry::to_message),
            );
            start = index;
            if let Some(context) = native {
                let mut snapshot = Message::assistant("");
                snapshot.reasoning_details = context;
                msgs.push(snapshot);
                start = index + 1;
            }
            msgs.extend(
                self.entries[..index]
                    .iter()
                    .filter(|entry| entry.is_interaction_mode())
                    .map(ConversationEntry::to_message),
            );
        }

        let tools = model
            .and_then(|model| self.context_for(model))
            .map_or(&[][..], |context| context.tools.as_slice());
        let mut prefix = RequestPrefix::new(tools);
        let mut hashed = 0;
        let mut parts = Vec::new();
        for (index, entry) in self.entries.iter().enumerate().skip(start) {
            // A checkpoint that no longer applies still carries its summary,
            // which is all that is left of the history before it.
            if entry.has_tag(NATIVE_COMPACTION_TAG) && entry.kept().is_none() {
                continue;
            }
            if !matches!(entry.kind, EntryKind::Tool { .. }) && !parts.is_empty() {
                msgs.push(Message::user_with_parts(
                    "Attachments returned by the preceding tools:",
                    std::mem::take(&mut parts),
                ));
            }
            let mut message = entry.to_message();
            if index < replay_start {
                // Keep earlier traces for display without reviving them when
                // switching back to a model used before another response.
                message.reasoning = None;
                message.reasoning_details = ReasoningDetails::default();
            }
            if model.is_some() && message.reasoning_details.is_context_bound() {
                for preceding in &msgs[hashed..] {
                    prefix = prefix.and_then(|mut prefix| {
                        prefix.push(preceding)?;
                        Some(prefix)
                    });
                }
                hashed = msgs.len();
                let stored = match &entry.kind {
                    EntryKind::Assistant {
                        reasoning_prefix, ..
                    } => reasoning_prefix.as_deref(),
                    _ => None,
                };
                let expected = prefix.as_ref().and_then(|prefix| {
                    let mut prefix = prefix.clone();
                    prefix.push(&message)?;
                    Some(prefix.digest())
                });
                if stored.is_none() || stored != expected.as_deref() {
                    message.reasoning = None;
                    message.reasoning_details = ReasoningDetails::default();
                    tracing::debug!("Omitting reasoning with an unverified request prefix");
                }
            }
            msgs.push(message);
            if let EntryKind::Tool {
                parts: tool_parts, ..
            } = &entry.kind
            {
                parts.extend(
                    tool_parts
                        .iter()
                        .filter(|part| !matches!(part, ContentPart::ToolReference { .. }))
                        .cloned(),
                );
            }
        }
        if !parts.is_empty() {
            msgs.push(Message::user_with_parts(
                "Attachments returned by the preceding tools:",
                parts,
            ));
        }

        msgs
    }

    // -- Compaction --------------------------------------------------------

    /// Prefer native compaction, otherwise summarize entries via an LLM call.
    ///
    /// Both native checkpoints and local summaries replace the entries
    /// before them in memory. The saved transcript keeps them: the checkpoint
    /// is queued after the entries it keeps and records how many.
    ///
    /// # Local fallback
    ///
    /// 1. Collects summarizable entries since the last summary (excludes system prompt, memories, reminders, empty)
    /// 2. Sizes the input to fit the compaction model's context window
    /// 3. Sanitizes the input: drops `Assistant.tool_calls` and converts `Tool`
    ///    entries to developer messages so the request has no orphaned tool refs
    /// 4. Sends to the LLM with [`COMPACTION_PROMPT`] under a hard timeout
    /// 5. On success, inserts a summary checkpoint at the kept boundary while
    ///    keeping earlier entries intact (memories and reminders in the kept
    ///    tail are stripped only after the LLM call succeeds)
    ///
    /// Returns `Ok(Some(summary))` on success, `Ok(None)` when there is nothing
    /// to summarize or the model returned empty output, and `Err` on stream
    /// errors or timeout. The conversation is **not mutated** unless the call
    /// succeeds with non-empty output.
    pub async fn compact_with_llm(
        &mut self,
        provider: &dyn LlmProvider,
        model: &Model,
    ) -> anyhow::Result<Option<CompactionResult>> {
        self.compact_with_llm_keeping_tokens(provider, model, DEFAULT_KEEP_RECENT_TOKENS)
            .await
    }

    /// Like [`compact_with_llm`](Self::compact_with_llm) but allows the caller
    /// to specify how many recent user turns to preserve verbatim after
    /// compaction. A "turn" is a user message plus all following
    /// assistant/tool/developer entries until the next user message.
    pub async fn compact_with_llm_keeping(
        &mut self,
        provider: &dyn LlmProvider,
        model: &Model,
        keep_recent_turns: usize,
    ) -> anyhow::Result<Option<CompactionResult>> {
        let start = self.active_start();

        // Walk backwards through the active entries counting user messages
        // as turn starts. Everything from the Nth-from-last user message
        // onward is kept verbatim.
        let keep_from = if keep_recent_turns == 0 {
            self.entries.len()
        } else {
            let mut turns_seen = 0usize;
            let mut split = start;
            for i in (start..self.entries.len()).rev() {
                if self.entries[i].is_user() {
                    turns_seen += 1;
                    if turns_seen >= keep_recent_turns {
                        split = i;
                        break;
                    }
                }
            }
            split
        };

        self.compact_from(provider, model, keep_from).await
    }

    /// Like [`compact_with_llm_keeping`](Self::compact_with_llm_keeping) but
    /// preserves recent history by a *token budget* rather than a turn count.
    ///
    /// Walks backward from the newest entry accumulating an estimated token
    /// count (via `CHARS_PER_TOKEN`) and snaps the kept boundary to a user
    /// message, so a partial turn is never kept and recent context stays stable
    /// even when individual turns vary wildly in size.
    pub async fn compact_with_llm_keeping_tokens(
        &mut self,
        provider: &dyn LlmProvider,
        model: &Model,
        keep_recent_tokens: u32,
    ) -> anyhow::Result<Option<CompactionResult>> {
        let keep_from = self.keep_recent_from(keep_recent_tokens);
        self.compact_from(provider, model, keep_from).await
    }

    pub(crate) fn has_compaction_input(&self, keep_recent_tokens: u32) -> bool {
        let start = self.active_start();
        let keep_from = self.keep_recent_from(keep_recent_tokens);
        self.entries
            .get(start..keep_from)
            .unwrap_or_default()
            .iter()
            .any(|entry| is_summarizable(entry) && !entry.is_summary())
    }

    fn keep_recent_from(&self, keep_recent_tokens: u32) -> usize {
        let start = self.active_start();

        if keep_recent_tokens == 0 {
            self.entries.len()
        } else {
            let budget_chars = (keep_recent_tokens as usize).saturating_mul(CHARS_PER_TOKEN);
            let mut acc = 0usize;
            // Default: keep nothing extra (summarize everything) if no user
            // boundary is found. As we walk back, `split` tracks the oldest
            // user message we've decided to keep.
            let mut split = self.entries.len();
            let mut current_turn_chars = None;
            for i in (start..self.entries.len()).rev() {
                acc = acc.saturating_add(self.entries[i].request_bytes());
                if self.entries[i].is_user() {
                    split = i;
                    current_turn_chars.get_or_insert(acc);
                    if acc >= budget_chars {
                        break;
                    }
                }
            }
            // Keeping an unfinished turn that is over budget frees nothing
            // where it is needed most, in a long tool loop. Summarize it too;
            // the continuation note carries the request.
            if current_turn_chars.is_some_and(|chars| chars > budget_chars)
                && self.turn_in_progress()
            {
                self.entries.len()
            } else {
                split
            }
        }
    }

    /// Note what the provider counted for the entries so far.
    pub(crate) fn set_measured(&mut self, prompt: u32, completion: u32) {
        self.measured = (prompt > 0).then_some(Measured {
            prompt,
            completion,
            entries: self.entries.len(),
        });
    }

    /// Prompt size of the last request, as the provider counted it, and an
    /// estimate for the next one, which adds the reply and the entries since. `None` when
    /// the history changed in between, or was just restored.
    pub(crate) fn request_tokens(&self) -> Option<(u32, u32)> {
        let last = self.measured?;
        let added = self.entries.get(last.entries..)?.iter().map(|entry| {
            let images = match &entry.kind {
                EntryKind::User {
                    parts: Some(parts), ..
                }
                | EntryKind::Tool { parts, .. } => parts
                    .iter()
                    .filter(|part| {
                        matches!(
                            part,
                            ContentPart::Image { .. } | ContentPart::ImageUrl { .. }
                        )
                    })
                    .count(),
                _ => 0,
            };
            entry.request_bytes() / BYTES_PER_TOKEN + images * IMAGE_TOKENS
        });
        let added = added.fold(0, usize::saturating_add);
        let next = last
            .prompt
            .saturating_add(last.completion)
            .saturating_add(u32::try_from(added).unwrap_or(u32::MAX));
        Some((last.prompt, next))
    }

    /// Where the input starts that the model has not seen, if the user is
    /// waiting for an answer to it and there is history before it to compact.
    pub(crate) fn new_input_from(&self) -> Option<usize> {
        let from = self
            .entries
            .iter()
            .rposition(|entry| entry.is_assistant() || entry.is_tool())?
            + 1;
        let history = self.entries.get(self.active_start()..from)?;
        (self.entries[from..].iter().any(ConversationEntry::is_user)
            && history.iter().any(|entry| !entry.is_summary()))
        .then_some(from)
    }

    /// Compact the history before `input_from`, which stays as it is, with as
    /// much recent history as fits in `keep_recent_tokens`. The result is for a
    /// model with a window of `target_window`. Without `native`, any model can
    /// read it.
    pub(crate) async fn compact_before_input(
        &mut self,
        provider: &dyn LlmProvider,
        model: &Model,
        input_from: usize,
        keep_recent_tokens: u32,
        target_window: u32,
        native: bool,
    ) -> anyhow::Result<Option<CompactionResult>> {
        if native && let Some(result) = self.compact_natively(provider, model, input_from).await? {
            return Ok(Some(result));
        }
        let keep_from = if self.has_compaction_input(keep_recent_tokens) {
            self.keep_recent_from(keep_recent_tokens).min(input_from)
        } else {
            input_from
        };
        self.compact_locally(provider, model, keep_from, target_window)
            .await
    }

    /// Whether the model is mid-task: the newest message is not a final
    /// assistant reply, so another request follows.
    fn turn_in_progress(&self) -> bool {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.is_user() || entry.is_assistant() || entry.is_tool())
            .is_some_and(|entry| {
                !matches!(
                    &entry.kind,
                    EntryKind::Assistant { tool_calls, .. }
                        if tool_calls.as_ref().is_none_or(Vec::is_empty)
                )
            })
    }

    /// The note to add after a compaction that keeps no user message while
    /// the model is mid-task, so it does not stop at the summary.
    fn continuation_after(&self, keep_from: usize) -> Option<ConversationEntry> {
        if self.entries[keep_from..]
            .iter()
            .any(ConversationEntry::is_user)
            || !self.turn_in_progress()
        {
            return None;
        }
        let request = self.entries[..keep_from]
            .iter()
            .rev()
            .find(|entry| entry.is_user())
            .map(|entry| entry.content().to_owned())
            .or_else(|| {
                self.entries
                    .iter()
                    .rev()
                    .find_map(|entry| entry.continued_request().map(str::to_owned))
            });
        Some(ConversationEntry::continuation(request))
    }

    /// The newest user messages in `span`, oldest first, as many as fit in
    /// `max_chars`. Includes those an earlier summary there carries.
    fn user_messages_to_carry(
        &self,
        span: std::ops::Range<usize>,
        max_chars: usize,
    ) -> Vec<String> {
        let mut messages: Vec<String> = Vec::new();
        for entry in &self.entries[span] {
            messages.extend(entry.carried_user_messages());
            if entry.is_user() && !entry.content().trim().is_empty() {
                messages.push(entry.content().to_owned());
            }
        }
        let mut left = max_chars;
        let fitting = messages
            .iter()
            .rev()
            .take_while(|message| {
                let fits = message.len() <= left;
                left = left.saturating_sub(message.len());
                fits
            })
            .count();
        messages.split_off(messages.len() - fitting)
    }

    /// Number of leading entries (just the system prompt, if present) that are
    /// never eligible for summarization.
    fn compaction_prefix(&self) -> usize {
        if self.entries.first().is_some_and(|e| e.is_system()) {
            1
        } else {
            0
        }
    }

    /// Where the active LLM context starts: the latest summary checkpoint if
    /// present, otherwise right after the leading system prompt.
    fn active_start(&self) -> usize {
        self.entries
            .iter()
            .rposition(ConversationEntry::is_summary)
            .unwrap_or_else(|| self.compaction_prefix())
    }

    /// Remove the entries before `end`, keeping the system prompt and the
    /// interaction mode. They are in the transcript, which is the only place
    /// that replays them.
    fn drop_history(&mut self, end: usize) {
        self.measured = None;
        let prefix = self.compaction_prefix();
        let kept: Vec<ConversationEntry> = self
            .entries
            .drain(prefix..end.max(prefix))
            .filter(ConversationEntry::is_interaction_mode)
            .collect();
        self.entries.splice(prefix..prefix, kept);
    }

    fn compaction_request(&self, model: &Model) -> CompletionRequest {
        let messages = self.to_messages_for_model(model);
        let mut request = if let Some(context) = self.context_for(model) {
            let mut request = CompletionRequest::from_config(&context.llm, messages);
            request.tools = context.tools.clone();
            request
        } else {
            let mut request = CompletionRequest::new(model.clone(), messages);

            // Another model compacts, still for the same user and on the same hosts.
            if let Some(CompactionContext { llm, .. }) = &self.compaction_context {
                request.user = llm.user.clone();
                request.provider_preferences = llm.provider_preferences.clone();
            }

            request
        };
        request.max_tokens = Some(RESPONSE_BUDGET_TOKENS);
        request
    }

    /// Compact everything before `keep_from` into a checkpoint only this
    /// model's provider can read.
    async fn compact_natively(
        &mut self,
        provider: &dyn LlmProvider,
        model: &Model,
        keep_from: usize,
    ) -> anyhow::Result<Option<CompactionResult>> {
        if !self.entries[self.active_start()..keep_from]
            .iter()
            .any(|entry| entry.is_user() || entry.is_assistant())
        {
            return Ok(None);
        }
        let request = if keep_from == self.entries.len() {
            self.compaction_request(model)
        } else {
            let mut history = self.clone();
            history.entries.truncate(keep_from);
            history.compaction_request(model)
        };
        let timeout_secs = compaction_timeout_secs(model);
        let result = tokio::time::timeout(
            Duration::from_secs(timeout_secs),
            provider.compact(request, NATIVE_COMPACTION_PROMPT),
        )
        .await
        .map_err(|_| anyhow::anyhow!("Native compaction timed out"))??;
        let Some(result) = result else {
            return Ok(None);
        };
        anyhow::ensure!(
            !result.context.is_empty(),
            "Native compaction returned no context"
        );
        let window = provider
            .context_window(model)
            .await
            .unwrap_or(DEFAULT_CONTEXT_WINDOW);
        let user_messages =
            self.user_messages_to_carry(self.active_start()..keep_from, carried_chars(window));
        let continuation = self.continuation_after(keep_from);
        let tail = self.entries.split_off(keep_from);
        let kept = tail
            .iter()
            .filter(|entry| entry.persists() && !entry.is_interaction_mode())
            .count();
        // Nothing before the checkpoint stays in memory, so the window it
        // is checked against holds only the tools.
        let checkpoint = NativeCheckpoint {
            model: model.clone(),
            source_digest: self
                .window_digest(&[])
                .ok_or_else(|| anyhow::anyhow!("Could not fingerprint compaction history"))?,
            context: result.context,
        };
        let mut metadata = serde_json::to_value(checkpoint)?;
        metadata[KEPT_FIELD] = serde_json::json!(kept);
        let turn_start = self.last_turn_start;
        // Everything before the checkpoint is in the transcript. Only the
        // system prompt and the interaction mode stay in memory.
        self.drop_history(self.entries.len());
        let index = self.entries.len();
        self.last_turn_start = turn_start.map(|start| match start.checked_sub(keep_from) {
            Some(into_tail) if !tail.is_empty() => index + 1 + into_tail,
            _ => index,
        });
        // The provider's context has the user messages. The entry repeats them
        // for a model that cannot read it.
        let checkpoint = ConversationEntry::developer(
            result.summary.clone(),
            Some(NATIVE_COMPACTION_TAG),
            Some(metadata),
        );
        let continued = continuation
            .as_ref()
            .and_then(ConversationEntry::continued_request);
        self.add(checkpoint.with_user_messages(&user_messages, continued));
        self.entries.extend(tail);
        self.entries.extend(continuation);
        tracing::info!(provider = provider.name(), model = %model, entries = self.entries.len(), "Native context checkpoint saved");
        Ok(Some(CompactionResult {
            summary: result.summary,
            usage: result.usage,
        }))
    }

    /// Shared compaction body: summarize active entries before `keep_from`
    /// into a summary checkpoint at `keep_from`, dropping the entries before it
    /// except the system prompt and the interaction mode, and keeping
    /// `entries[keep_from..]` verbatim after the checkpoint.
    /// Returns `Ok(None)` when there is nothing new to summarize.
    async fn compact_from(
        &mut self,
        provider: &dyn LlmProvider,
        model: &Model,
        keep_from: usize,
    ) -> anyhow::Result<Option<CompactionResult>> {
        if let Some((index, _)) = self.native_checkpoint(model)
            && provider.supports_native_context(&self.compaction_request(model))
            && !self.entries[index + 1..]
                .iter()
                .any(|entry| entry.is_user() || entry.is_assistant() || entry.is_tool())
        {
            return Ok(None);
        }
        let all = self.entries.len();
        if let Some(result) = self.compact_natively(provider, model, all).await? {
            return Ok(Some(result));
        }
        self.compact_locally(provider, model, keep_from, u32::MAX)
            .await
    }

    /// Let the model summarize what it sees of a native checkpoint of its own.
    /// The text of the checkpoint may say nothing. `None` when there is no such
    /// checkpoint before `keep_from`, or this failed.
    async fn summarize_natively(
        &self,
        provider: &dyn LlmProvider,
        model: &Model,
        keep_from: usize,
        max_output_tokens: u32,
    ) -> Option<(String, TokenUsage)> {
        let (index, _) = self.native_checkpoint(model)?;
        let mut history = self.clone();
        history.entries.truncate(keep_from);
        let mut request = history.compaction_request(model);
        if index >= keep_from || !provider.supports_native_context(&request) {
            return None;
        }
        request.max_tokens = Some(max_output_tokens);
        request.reasoning = ReasoningLevel::Off;
        finish_with(
            &mut request.messages,
            &format!("{COMPACTION_PROMPT}\n\nWrite the summary now. Do not call tools."),
        );
        match request_summary(provider, request).await {
            Ok(written) => written,
            Err(error) => {
                tracing::warn!(model = %model, "Could not summarize a native checkpoint: {error}");
                None
            }
        }
    }

    /// Summarize `to_summarize` with as many requests as it takes to fit the
    /// model's `window`, each one updating the summary so far.
    async fn summarize_in_parts(
        &self,
        provider: &dyn LlmProvider,
        model: &Model,
        to_summarize: &[&ConversationEntry],
        window: u32,
        max_output_tokens: u32,
    ) -> anyhow::Result<Option<(String, TokenUsage)>> {
        let available_tokens =
            window.saturating_sub(RESPONSE_BUDGET_TOKENS + SYSTEM_OVERHEAD_TOKENS);
        let max_input_chars = ((available_tokens as usize) * CHARS_PER_TOKEN).max(MIN_INPUT_CHARS);

        // The previous summary is all that is left of older history, so it is
        // always sent. Every part updates it.
        let prior = to_summarize
            .iter()
            .rposition(|e| e.is_summary() || e.is_native_checkpoint());
        let mut summary = prior.map(|i| to_summarize[i].summary_text().to_owned());
        let room = max_input_chars
            .saturating_sub(summary.as_ref().map_or(0, String::len))
            .max(MIN_INPUT_CHARS);

        // Build the message list, sanitizing entries to avoid provider errors:
        // - `Assistant { tool_calls: Some(_) }` is rewritten to plain assistant
        //   text (with a `[tool calls: …]` annotation) because the compaction
        //   request declares `tools: vec![]`, and providers reject `tool_calls`
        //   in messages when no tools are declared.
        // - `Tool { … }` entries become `developer` messages — `tool` messages
        //   require a preceding `Assistant` with matching `tool_calls`, which
        //   we just stripped.
        let mut messages = Vec::with_capacity(to_summarize.len());
        let mut chars = 0usize;
        for (i, entry) in to_summarize.iter().enumerate() {
            if Some(i) == prior {
                continue;
            }
            let mut msg = match &entry.kind {
                EntryKind::Assistant {
                    tool_calls: Some(_),
                    ..
                } => Message::assistant(entry.summary_content()),
                EntryKind::Tool { output, .. } => {
                    Message::developer(format!("[tool result]\n{output}"))
                }
                _ if entry.is_summary() => Message::developer(entry.summary_text()),
                _ => entry.to_message(),
            };
            // Summaries retain outcomes; signed and encrypted reasoning belongs
            // only on the original assistant message in the active history.
            msg.reasoning = None;
            msg.reasoning_details = ReasoningDetails::default();
            chars += msg.content.len();
            messages.push((entry.is_tool(), msg));
        }

        // Over the limit, tool output goes first, oldest first: its middle
        // matters least. What is still too long is summarized in parts.
        for (_, msg) in messages.iter_mut().filter(|(is_tool, _)| *is_tool) {
            if chars <= room {
                break;
            }
            let short = shortened(&msg.content);
            chars -= msg.content.len() - short.len();
            msg.content = short;
        }
        let messages = messages.into_iter().map(|(_, msg)| msg).collect();
        let mut parts = if chars <= room {
            vec![messages]
        } else {
            let summary_chars = max_output_tokens as usize * CHARS_PER_TOKEN;
            let part_chars = max_input_chars
                .saturating_sub(summary_chars)
                .clamp(MIN_INPUT_CHARS, room);
            split_messages(messages, part_chars)
        };
        let cut = parts.len().saturating_sub(MAX_COMPACTION_PARTS);
        parts.drain(..cut);

        let count = parts.len();
        let mut usage = TokenUsage::default();
        let agent = self.compaction_context.as_ref().map(|context| &context.llm);
        for (index, part) in parts.into_iter().enumerate() {
            tracing::info!(
                model = %model,
                part = index + 1,
                parts = count,
                messages = part.len(),
                context_window = window,
                max_output_tokens,
                "Compaction: sending LLM request"
            );
            let request =
                summary_request(model, summary.as_deref(), part, max_output_tokens, agent);
            let (text, used) = match request_summary(provider, request).await {
                Ok(Some(written)) => written,
                failed if index == 0 => return failed,
                failed => {
                    let reason = failed.err().map_or_else(
                        || "a part of the summary came back empty".to_owned(),
                        |error| error.to_string(),
                    );
                    return Err(PartFailed { usage, reason }.into());
                }
            };
            summary = Some(text);
            usage = if index == 0 { used } else { sum(usage, used) };
        }
        let mut summary = summary.unwrap_or_default();
        if cut > 0 {
            tracing::warn!("Compaction: the oldest {cut} parts did not fit");
            summary.push_str(
                "\n\nThe oldest part of the history was too long to summarize and is not covered here.",
            );
        }
        Ok(Some((summary, usage)))
    }

    /// Replace the entries before `keep_from` with a summary in plain text, for
    /// a model with a window of `target_window` if that is the smaller one.
    async fn compact_locally(
        &mut self,
        provider: &dyn LlmProvider,
        model: &Model,
        keep_from: usize,
        target_window: u32,
    ) -> anyhow::Result<Option<CompactionResult>> {
        let start = self.active_start();
        if keep_from <= start {
            return Ok(None);
        }

        let to_summarize: Vec<&ConversationEntry> = self.entries[start..keep_from]
            .iter()
            .filter(|e| is_summarizable(e))
            .collect();

        if !to_summarize.iter().any(|e| !e.is_summary()) {
            return Ok(None);
        }

        // Derive the input/output budget from the compaction model's context
        // window. Fall back to a conservative default if the provider doesn't
        // report one.
        let window = provider
            .context_window(model)
            .await
            .unwrap_or(DEFAULT_CONTEXT_WINDOW);
        let limit = window.min(target_window);
        let max_output_tokens = RESPONSE_BUDGET_TOKENS.min((limit / 4).max(512));

        let written = match self
            .summarize_natively(provider, model, keep_from, max_output_tokens)
            .await
        {
            Some(written) => Some(written),
            None => {
                self.summarize_in_parts(provider, model, &to_summarize, window, max_output_tokens)
                    .await?
            }
        };
        let Some((summary, usage)) = written else {
            return Ok(None);
        };

        // Append a deterministic Files Touched section derived from the tool
        // calls in the summarized span — computed in code (not asked of the
        // LLM) so a compacted coding session keeps an accurate read/modified
        // map regardless of how the model phrased its summary.
        let summary = match files_touched_block(&to_summarize) {
            Some(block) => format!("{}\n\n{block}", summary.trim_end()),
            None => summary,
        };

        let kept_count = self.entries.len() - keep_from;
        tracing::info!(
            "Compacted {} entries into summary ({} chars), keeping {} recent entries",
            to_summarize.len(),
            summary.len(),
            kept_count,
        );

        let continuation = self.continuation_after(keep_from);
        let user_messages = self.user_messages_to_carry(start..keep_from, carried_chars(limit));

        // The LLM call succeeded. The summarized entries are in the
        // transcript already; the summary replaces them in memory. Transient
        // memories and reminders go from the kept tail.
        let turn_start = self.last_turn_start;
        let mut before_turn = 0;
        let tail: Vec<ConversationEntry> = self
            .entries
            .drain(keep_from..)
            .enumerate()
            .filter_map(|(offset, entry)| {
                let keep = !(entry.is_memory() || entry.is_reminder());
                if keep && turn_start.is_some_and(|start| keep_from + offset < start) {
                    before_turn += 1;
                }
                keep.then_some(entry)
            })
            .collect();
        let kept = tail
            .iter()
            .filter(|entry| entry.persists() && !entry.is_interaction_mode())
            .count();
        self.drop_history(keep_from);
        let checkpoint = ConversationEntry::summary_keeping(summary.clone(), kept)
            .with_user_messages(
                &user_messages,
                continuation
                    .as_ref()
                    .and_then(ConversationEntry::continued_request),
            );
        let summary_index = self.entries.len();
        self.add(checkpoint);
        self.entries.extend(tail);
        self.entries.extend(continuation);
        // A turn that began in the summarized span now starts at the summary.
        self.last_turn_start = turn_start.map(|start| {
            if start < keep_from {
                summary_index
            } else {
                summary_index + 1 + before_turn
            }
        });

        Ok(Some(CompactionResult { summary, usage }))
    }

    /// Count entries eligible for LLM summarization (excludes system prompt, memories, reminders, and empty entries).
    pub fn summarizable_entry_count(&self) -> usize {
        self.entries
            .iter()
            .skip(self.compaction_prefix())
            .filter(|e| is_summarizable(e))
            .count()
    }

    /// Replace binary content parts (images, documents, video, audio) with
    /// text placeholders across active user and tool entries. Returns the
    /// number of parts replaced. This frees large base64 payloads that can
    /// cause context overflow.
    pub fn strip_binary_parts(&mut self) -> usize {
        let mut count = 0;
        let start = self.active_start();

        for entry in &mut self.entries[start..] {
            let parts = match &mut entry.kind {
                EntryKind::User {
                    parts: Some(parts), ..
                }
                | EntryKind::Tool { parts, .. } => parts,
                _ => continue,
            };
            let mut stripped = 0;
            {
                for part in parts.iter_mut() {
                    let replacement = match part {
                        ContentPart::Image { media_type, .. } => {
                            Some(format!("[Image: {}]", media_type))
                        }
                        ContentPart::Document {
                            media_type,
                            filename,
                            ..
                        } => Some(format!("[Document: {} ({})]", filename, media_type)),
                        ContentPart::Video {
                            media_type,
                            filename,
                            ..
                        } => Some(format!("[Video: {} ({})]", filename, media_type)),
                        ContentPart::Audio {
                            media_type,
                            filename,
                            ..
                        } => Some(format!("[Audio: {} ({})]", filename, media_type)),
                        ContentPart::ImageUrl { url } => Some(format!("[Image: {}]", url)),
                        ContentPart::VideoUrl { url } => Some(format!("[Video: {}]", url)),
                        ContentPart::Text { .. } | ContentPart::ToolReference { .. } => None,
                    };

                    if let Some(text) = replacement {
                        *part = ContentPart::Text { text };
                        stripped += 1;
                    }
                }
            }
            // The agent learns why the file it got is gone.
            if stripped > 0
                && let EntryKind::Tool { output, .. } = &mut entry.kind
            {
                output.push_str("\n[The model rejected the attachment, so it was removed.]");
            }
            count += stripped;
        }

        count
    }

    /// Remove all tool-related entries: Tool entries and tool_calls from
    /// Assistant entries. Returns the number of entries removed.
    pub fn strip_tool_messages(&mut self) -> usize {
        let before = self.entries.len();

        self.retain(|e| !e.is_tool());

        for entry in &mut self.entries {
            entry.invalidate_native_reasoning();
            if let EntryKind::Assistant { tool_calls, .. } = &mut entry.kind {
                *tool_calls = None;
            }
        }

        before - self.entries.len()
    }
}

impl Default for Conversation {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_types::{ProviderPreferences, Role};

    #[test]
    fn tool_images_follow_all_results_and_survive_session_serialization() {
        let mut conversation = Conversation::new();
        conversation.add(ConversationEntry::assistant_with_tool_calls(
            "",
            vec![
                ToolCall {
                    id: "one".into(),
                    name: "image_read".into(),
                    arguments: serde_json::json!({}),
                },
                ToolCall {
                    id: "two".into(),
                    name: "read".into(),
                    arguments: serde_json::json!({}),
                },
            ],
            None,
        ));
        let entry = ConversationEntry::tool_with_parts(
            "one",
            "Image loaded",
            vec![ContentPart::Image {
                media_type: "image/png".into(),
                data: "aW1hZ2U=".into(),
            }],
        );
        conversation.add(serde_json::from_str(&serde_json::to_string(&entry).unwrap()).unwrap());
        conversation.add(ConversationEntry::tool("two", "text"));
        let messages = conversation.to_messages();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[1].role, Role::Tool);
        assert_eq!(messages[2].role, Role::Tool);
        assert_eq!(messages[3].role, Role::User);
        assert!(
            matches!(&messages[3].parts.as_ref().unwrap()[0], ContentPart::Image { media_type, data } if media_type == "image/png" && data == "aW1hZ2U=")
        );
        assert_eq!(conversation.strip_binary_parts(), 1);
        assert!(matches!(
            &conversation.to_messages()[3].parts.as_ref().unwrap()[0],
            ContentPart::Text { .. }
        ));
    }

    #[test]
    fn loaded_tools_stay_on_their_tool_result() {
        let mut conversation = Conversation::new();
        conversation.add(ConversationEntry::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "search".into(),
                name: "tool_search".into(),
                arguments: serde_json::json!({"query": "docs"}),
            }],
            None,
        ));
        let entry = ConversationEntry::tool_with_parts(
            "search",
            "Loaded these tools",
            vec![ContentPart::ToolReference {
                tool_name: "mcp__docs__search".into(),
            }],
        );
        conversation.add(serde_json::from_str(&serde_json::to_string(&entry).unwrap()).unwrap());

        let messages = conversation.to_messages();
        assert_eq!(messages.len(), 2, "no attachments message");
        assert_eq!(messages[1].role, Role::Tool);
        assert!(matches!(
            messages[1].parts.as_deref(),
            Some([ContentPart::ToolReference { tool_name }]) if tool_name == "mcp__docs__search"
        ));
        assert_eq!(conversation.strip_binary_parts(), 0);
    }

    #[test]
    fn tool_document_reaches_the_next_user_message() {
        let mut conversation = Conversation::new();
        conversation.add(ConversationEntry::tool_with_parts(
            "call",
            "Attached file: report.pdf",
            vec![ContentPart::Document {
                media_type: "application/pdf".into(),
                filename: "report.pdf".into(),
                data: "cGRm".into(),
            }],
        ));
        let messages = conversation.to_messages();
        assert_eq!(
            messages[1].content,
            "Attachments returned by the preceding tools:"
        );
        assert!(
            matches!(&messages[1].parts.as_ref().unwrap()[0], ContentPart::Document { filename, data, .. } if filename == "report.pdf" && data == "cGRm")
        );
    }

    #[test]
    fn repeated_provider_tool_ids_keep_each_exchange() {
        let mut conversation = Conversation::new();
        for output in ["first result", "second result"] {
            conversation.add(ConversationEntry::assistant_with_tool_calls(
                "",
                vec![ToolCall {
                    id: "call_0".into(),
                    name: "lookup".into(),
                    arguments: serde_json::json!({}),
                }],
                None,
            ));
            conversation.add(ConversationEntry::tool("call_0", output));
        }
        conversation.sanitize();
        let messages = conversation.to_messages();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[1].content, "first result");
        assert_eq!(messages[3].content, "second result");
        conversation.sanitize();
        assert_eq!(conversation.to_messages().len(), 4);
    }

    #[test]
    fn assistant_reasoning_survives_conversion_and_session_serialization() {
        let entry = ConversationEntry::assistant_with_reasoning("answer", Some("thinking".into()));
        let restored: ConversationEntry =
            serde_json::from_str(&serde_json::to_string(&entry).unwrap()).unwrap();
        assert_eq!(restored.to_message().reasoning.as_deref(), Some("thinking"));
        assert!(
            ConversationEntry::user("question")
                .to_message()
                .reasoning
                .is_none()
        );
    }

    #[test]
    fn reasoning_replay_is_limited_to_the_source_model_and_survives_serialization() {
        let source: Model = "openrouter:example/model".parse().unwrap();
        let details = serde_json::json!([{"type":"reasoning.encrypted","data":"opaque","signature":"signature","index":0}]);
        let entry = ConversationEntry::assistant_with_reasoning("answer", Some("thinking".into()))
            .with_reasoning_details(
                serde_json::from_value(details.clone()).unwrap(),
                source.clone(),
            );
        let restored = serde_json::from_str(&serde_json::to_string(&entry).unwrap()).unwrap();
        let mut conversation = Conversation::new();
        let restored: ConversationEntry = restored;
        let mut prefix =
            RequestPrefix::from_request(&CompletionRequest::new(source.clone(), vec![])).unwrap();
        prefix.push(&restored.to_message()).unwrap();
        conversation.add(restored.with_reasoning_prefix(Some(prefix.digest())));
        for same in [source, "openrouter:alias,example/model".parse().unwrap()] {
            let original = conversation.to_messages_for_model(&same);
            assert_eq!(
                serde_json::to_value(&original[0].reasoning_details).unwrap(),
                details
            );
            assert_eq!(original[0].reasoning.as_deref(), Some("thinking"));
        }
        for other in ["openrouter:example/other", "openai:example/model"] {
            let messages = conversation.to_messages_for_model(&other.parse().unwrap());
            assert!(messages[0].reasoning.is_none());
            assert!(messages[0].reasoning_details.is_empty());
            assert_eq!(messages[0].content, "answer");
        }
    }

    #[test]
    fn switching_back_does_not_replay_thinking_from_before_the_model_change() {
        let source: Model = "openrouter:example/model".parse().unwrap();
        for other in ["openrouter:example/other", "openai:example/model"] {
            for details in [
                ReasoningDetails::chat_field("reasoning_content", "old thinking"),
                serde_json::from_value(serde_json::json!([
                    {"type":"reasoning.encrypted","data":"opaque","signature":"signed"}
                ]))
                .unwrap(),
            ] {
                let mut conversation = Conversation::new();
                let entry = ConversationEntry::assistant_with_tool_calls(
                    "first answer",
                    vec![ToolCall {
                        id: "call_example".into(),
                        name: "example".into(),
                        arguments: serde_json::json!({}),
                    }],
                    Some("old thinking".into()),
                )
                .with_reasoning_details(details, source.clone());
                let mut prefix = RequestPrefix::new(&[]).unwrap();
                prefix.push(&entry.to_message()).unwrap();
                conversation.add(entry.with_reasoning_prefix(Some(prefix.digest())));
                conversation.add(ConversationEntry::tool("call_example", "evidence"));
                conversation.add(
                    ConversationEntry::assistant("other answer").with_reasoning_details(
                        ReasoningDetails::default(),
                        other.parse().unwrap(),
                    ),
                );
                let restored: Conversation =
                    serde_json::from_str(&serde_json::to_string(&conversation).unwrap()).unwrap();
                let messages = restored.to_messages_for_model(&source);
                assert!(
                    messages.iter().all(|message| message.reasoning.is_none()
                        && message.reasoning_details.is_empty())
                );
                assert_eq!(messages[0].content, "first answer");
                assert_eq!(
                    messages[0].tool_calls.as_ref().unwrap()[0].id,
                    "call_example"
                );
                assert_eq!(messages[1].tool_call_id.as_deref(), Some("call_example"));
                assert_eq!(messages[1].content, "evidence");
                assert_eq!(messages[2].content, "other answer");
                assert_eq!(restored.entries()[0].reasoning(), Some("old thinking"));

                let mut resumed = restored;
                let details = serde_json::from_value(serde_json::json!([
                    {"type":"reasoning.encrypted","data":"new opaque","signature":"new signed"}
                ]))
                .unwrap();
                let entry = ConversationEntry::assistant_with_reasoning(
                    "resumed answer",
                    Some("new thinking".into()),
                )
                .with_reasoning_details(details, source.clone());
                let mut prefix =
                    RequestPrefix::from_request(&CompletionRequest::new(source.clone(), messages))
                        .unwrap();
                prefix.push(&entry.to_message()).unwrap();
                resumed.add(entry.with_reasoning_prefix(Some(prefix.digest())));
                let messages = resumed.to_messages_for_model(&source);
                assert!(messages[0].reasoning.is_none());
                assert_eq!(messages[3].reasoning.as_deref(), Some("new thinking"));
                assert!(!messages[3].reasoning_details.is_empty());
            }
        }
    }

    #[test]
    fn editing_native_history_invalidates_replay_instead_of_restoring_removed_tool_calls() {
        for kind in [
            NativeReasoningFormat::Anthropic,
            NativeReasoningFormat::Responses,
            NativeReasoningFormat::Mistral,
        ] {
            let model: Model = "openrouter:example/model".parse().unwrap();
            let original = ConversationEntry::assistant_with_tool_calls("original", vec![ToolCall {
                id:"call_example".into(),name:"lookup".into(),arguments:serde_json::json!({}),
            }], Some("thinking".into())).with_reasoning_details(
                ReasoningDetails::native(kind, vec![serde_json::json!({"type":"thinking","thinking":"thinking","signature":"signature"})]), model.clone(),
            );
            let mut edited = original.clone();
            edited.set_content("original".into());
            assert!(!edited.to_message().reasoning_details.is_empty());
            edited.set_content("edited".into());
            assert!(edited.to_message().reasoning_details.is_empty());
            let mut conversation = Conversation::new();
            conversation.add(original.clone());
            conversation.sanitize();
            let message = &conversation.to_messages_for_model(&model)[0];
            assert!(message.tool_calls.is_none());
            assert!(message.reasoning_details.is_empty());
            assert_eq!(message.content, "original");
            let mut conversation = Conversation::new();
            conversation.add(original);
            conversation.add(ConversationEntry::tool("call_example", "evidence"));
            conversation.strip_tool_messages();
            assert!(
                conversation.to_messages_for_model(&model)[0]
                    .reasoning_details
                    .is_empty()
            );
        }
    }

    #[test]
    fn interrupted_or_unattributed_reasoning_is_retained_for_display_only() {
        let mut conversation = Conversation::new();
        conversation.add(ConversationEntry::assistant_with_reasoning(
            "partial",
            Some("unfinished thinking".into()),
        ));
        assert_eq!(
            conversation.to_messages()[0].reasoning.as_deref(),
            Some("unfinished thinking")
        );
        let request =
            conversation.to_messages_for_model(&"openrouter:example/model".parse().unwrap());
        assert!(request[0].reasoning.is_none());
        assert!(request[0].reasoning_details.is_empty());
        assert_eq!(request[0].content, "partial");
    }

    #[test]
    fn reasoning_and_tool_arguments_count_toward_the_recent_history_budget() {
        let mut conversation = Conversation::new();
        conversation.add(ConversationEntry::user("task"));
        let entry = ConversationEntry::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_provider".into(),
                name: "example".into(),
                arguments: serde_json::json!({"input":"a".repeat(100)}),
            }],
            Some("thinking".repeat(100)),
        );
        assert!(entry.request_bytes() > 900);
        conversation.add(entry);
        conversation.add(ConversationEntry::tool("call_provider", "evidence"));
        assert_eq!(
            conversation.keep_recent_from(100),
            conversation.entries().len()
        );
    }

    #[test]
    fn test_conversation_add_entry() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::user("hello"));
        assert_eq!(conv.entries().len(), 1);
    }

    #[test]
    fn test_conversation_with_system() {
        let conv = Conversation::with_system("You are helpful");
        assert_eq!(conv.entries().len(), 1);
        assert!(conv.entries()[0].is_system());
    }

    #[test]
    fn test_last_assistant_content() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::user("hi"));
        assert!(conv.last_assistant_content().is_none());

        conv.add(ConversationEntry::assistant("hello"));
        conv.add(ConversationEntry::user("how are you?"));
        let last = conv.last_assistant_content().unwrap();
        assert_eq!(last, "hello");
    }

    #[test]
    fn test_strip_tool_messages() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::system("sys"));
        conv.add(ConversationEntry::user("do stuff"));
        conv.add(ConversationEntry::assistant_with_tool_calls(
            "I'll help",
            vec![ToolCall {
                id: "c1".into(),
                name: "exec".into(),
                arguments: serde_json::json!({}),
            }],
            None,
        ));
        conv.add(ConversationEntry::tool("c1", "result"));
        conv.add(ConversationEntry::assistant("done!"));
        conv.add(ConversationEntry::user("thanks"));

        let stripped = conv.strip_tool_messages();
        assert_eq!(stripped, 1); // 1 tool entry removed

        assert_eq!(conv.entries().len(), 5);
        // Assistant entry should have tool_calls stripped
        assert!(conv.entries()[2].is_assistant());
        if let EntryKind::Assistant { tool_calls, .. } = &conv.entries()[2].kind {
            assert!(tool_calls.is_none());
        }
        assert_eq!(conv.entries()[2].content(), "I'll help");
    }

    #[test]
    fn test_strip_binary_parts() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::user("hello"));
        conv.add(ConversationEntry::user_with_parts(
            "look at this",
            vec![
                ContentPart::Image {
                    media_type: "image/png".into(),
                    data: "iVBORw0KGgo=".into(),
                },
                ContentPart::Text {
                    text: "caption".into(),
                },
            ],
        ));
        conv.add(ConversationEntry::assistant("nice image"));
        conv.add(ConversationEntry::user_with_parts(
            "another",
            vec![ContentPart::Document {
                media_type: "application/pdf".into(),
                filename: "report.pdf".into(),
                data: "JVBER=".into(),
            }],
        ));

        let stripped = conv.strip_binary_parts();
        assert_eq!(stripped, 2); // 1 image + 1 document

        // First user entry is plain text — unchanged
        if let EntryKind::User { parts, .. } = &conv.entries()[0].kind {
            assert!(parts.is_none());
        }

        // Second entry: image replaced with placeholder, text kept
        if let EntryKind::User { parts, .. } = &conv.entries()[1].kind {
            let parts = parts.as_ref().unwrap();
            assert_eq!(parts.len(), 2);
            assert!(
                matches!(&parts[0], ContentPart::Text { text } if text == "[Image: image/png]")
            );
            assert!(matches!(&parts[1], ContentPart::Text { text } if text == "caption"));
        }

        // Fourth entry: document replaced
        if let EntryKind::User { parts, .. } = &conv.entries()[3].kind {
            let parts = parts.as_ref().unwrap();
            assert_eq!(parts.len(), 1);
            assert!(matches!(&parts[0], ContentPart::Text { text } if text.contains("report.pdf")));
        }
    }

    // -- New tests for new functionality -----------------------------------

    #[test]
    fn test_strip_memories() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::system("sys"));
        conv.add(ConversationEntry::memory("remembered fact", "m1", 0.85));
        conv.add(ConversationEntry::user("hello"));
        conv.add(ConversationEntry::memory("another fact", "m2", 0.72));

        conv.strip_memories();

        assert_eq!(conv.entries().len(), 2);
        assert!(conv.entries()[0].is_system());
        assert!(conv.entries()[1].is_user());
    }

    #[test]
    fn test_strip_low_score_memories() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::system("sys"));
        conv.add(ConversationEntry::memory("low", "m1", 0.5));
        conv.add(ConversationEntry::memory("high", "m2", 0.95));
        conv.add(ConversationEntry::memory("mid", "m3", 0.75));
        conv.add(ConversationEntry::user("hello"));

        conv.strip_low_score_memories(1);

        // Only the highest-scoring memory should remain
        let memories: Vec<_> = conv.entries().iter().filter(|e| e.is_memory()).collect();
        assert_eq!(memories.len(), 1);
        assert_eq!(memories[0].content(), "high");

        // Non-memory entries untouched
        assert_eq!(conv.entries().len(), 3); // sys + memory + user
    }

    #[test]
    fn test_strip_low_score_memories_keeps_all_when_under_limit() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::memory("a", "m1", 0.9));
        conv.add(ConversationEntry::memory("b", "m2", 0.8));

        conv.strip_low_score_memories(5);

        let memories: Vec<_> = conv.entries().iter().filter(|e| e.is_memory()).collect();
        assert_eq!(memories.len(), 2);
    }

    #[test]
    fn test_replace_reminder() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::system("sys"));
        conv.add(ConversationEntry::reminder("old reminder"));
        conv.add(ConversationEntry::user("hello"));

        conv.replace_reminder("new reminder");

        // Old reminder gone, new one appended
        let reminders: Vec<_> = conv.entries().iter().filter(|e| e.is_reminder()).collect();
        assert_eq!(reminders.len(), 1);
        assert_eq!(reminders[0].content(), "new reminder");
    }

    #[test]
    fn test_memory_ids() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::memory("fact 1", "id-a", 0.9));
        conv.add(ConversationEntry::user("hello"));
        conv.add(ConversationEntry::memory("fact 2", "id-c", 0.7));

        let ids = conv.memory_ids();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains("id-a"));
        assert!(ids.contains("id-c"));
    }

    #[test]
    fn test_to_messages_system() {
        let conv = Conversation::with_system("You are helpful");
        let msgs = conv.to_messages();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::System);
        assert_eq!(msgs[0].content, "You are helpful");
    }

    #[test]
    fn test_to_messages_reminder() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::reminder("remember this"));
        let msgs = conv.to_messages();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::Developer);
        assert_eq!(msgs[0].content, "remember this");
    }

    #[test]
    fn test_to_messages_memory() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::memory("a fact", "m1", 0.85));
        let msgs = conv.to_messages();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::Developer);
        assert_eq!(msgs[0].content, "a fact");
    }

    #[test]
    fn test_to_messages_summary() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::summary("conversation summary here"));
        let msgs = conv.to_messages();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::Developer);
        assert_eq!(msgs[0].content, "conversation summary here");
    }

    #[test]
    fn test_to_messages_tool() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::tool("call-1", "result data"));
        let msgs = conv.to_messages();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::Tool);
        assert_eq!(msgs[0].tool_call_id.as_deref(), Some("call-1"));
        assert_eq!(msgs[0].content, "result data");
    }

    #[test]
    fn test_to_messages_user_with_parts() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::user_with_parts(
            "Look",
            vec![ContentPart::Text {
                text: "caption".into(),
            }],
        ));
        let msgs = conv.to_messages();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, Role::User);
        assert!(msgs[0].parts.is_some());
    }

    #[test]
    fn test_to_messages_system_message() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::system("system prompt"));
        conv.add(ConversationEntry::system_message("injected info"));
        let msgs = conv.to_messages();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, Role::System);
        assert_eq!(msgs[0].content, "system prompt");
        assert_eq!(msgs[1].role, Role::Developer);
        assert_eq!(msgs[1].content, "injected info");
    }

    #[test]
    fn test_set_content() {
        let mut entry = ConversationEntry::user("old");
        entry.set_content("new".to_string());
        assert_eq!(entry.content(), "new");

        let mut tool_entry = ConversationEntry::tool("c1", "old output");
        tool_entry.set_content("new output".to_string());
        assert_eq!(tool_entry.content(), "new output");
    }

    #[test]
    fn test_set_system() {
        let mut conv = Conversation::with_system("old");
        conv.set_system("new");
        assert_eq!(conv.entries().len(), 1);
        assert_eq!(conv.entries()[0].content(), "new");

        // When no system entry exists, prepend
        let mut conv2 = Conversation::new();
        conv2.add(ConversationEntry::user("hello"));
        conv2.set_system("injected");
        assert_eq!(conv2.entries().len(), 2);
        assert!(conv2.entries()[0].is_system());
        assert_eq!(conv2.entries()[0].content(), "injected");
    }

    #[test]
    fn test_entry_kind_predicates() {
        assert!(ConversationEntry::system("s").is_system());
        assert!(ConversationEntry::user("u").is_user());
        assert!(ConversationEntry::assistant("a").is_assistant());
        assert!(ConversationEntry::tool("id", "out").is_tool());
        assert!(ConversationEntry::memory("m", "id", 0.5).is_memory());
        assert!(ConversationEntry::reminder("r").is_reminder());
        assert!(ConversationEntry::summary("s").is_summary());
    }

    #[test]
    fn test_strip_reminders() {
        let mut conv = Conversation::new();
        conv.add(ConversationEntry::reminder("r1"));
        conv.add(ConversationEntry::user("u"));
        conv.add(ConversationEntry::reminder("r2"));

        conv.strip_reminders();
        assert_eq!(conv.entries().len(), 1);
        assert!(conv.entries()[0].is_user());
    }

    // -- compact_with_llm --------------------------------------------------

    mod compact_with_llm_tests {
        use super::*;
        use async_trait::async_trait;
        use flashmind_types::{
            AgentEvent, AliasedModel, CompletionStream, FinishReason, Provider, Role,
        };
        use std::sync::{Arc, Mutex};

        /// Records each request passed to `complete()` and replays a scripted
        /// response stream. Optionally reports a custom context window.
        struct MockProvider {
            captured: Arc<Mutex<Vec<CompletionRequest>>>,
            response: Vec<Result<StreamEvent, String>>,
            context_window: Option<u32>,
        }

        impl MockProvider {
            fn new(response: Vec<Result<StreamEvent, String>>) -> Self {
                Self {
                    captured: Arc::new(Mutex::new(Vec::new())),
                    response,
                    context_window: None,
                }
            }

            fn replying(text: &str) -> Self {
                Self::new(vec![
                    Ok(StreamEvent::ContentDelta(text.into())),
                    Ok(StreamEvent::Finished(FinishReason::Stop)),
                ])
            }

            fn with_context_window(mut self, window: u32) -> Self {
                self.context_window = Some(window);
                self
            }

            fn captured(&self) -> Arc<Mutex<Vec<CompletionRequest>>> {
                self.captured.clone()
            }
        }

        #[async_trait]
        impl LlmProvider for MockProvider {
            fn name(&self) -> &str {
                "mock-compaction"
            }

            fn provider(&self) -> Provider {
                Provider::Ollama
            }

            async fn context_window(&self, _model: &Model) -> Option<u32> {
                self.context_window
            }

            fn complete(&self, request: CompletionRequest) -> CompletionStream {
                crate::tool_pairs::assert_tool_pairs(&request.messages);
                self.captured.lock().unwrap().push(request);
                let events = self.response.clone();
                Box::pin(async_stream::stream! {
                    for ev in events {
                        match ev {
                            Ok(e) => yield Ok(e),
                            Err(msg) => yield Err(anyhow::anyhow!(msg)),
                        }
                    }
                })
            }
        }

        enum NativeOutcome {
            Success,
            Unsupported,
            Failed,
            Pending,
        }

        struct NativeProvider {
            outcome: NativeOutcome,
            captured: Mutex<Vec<CompletionRequest>>,
            local: MockProvider,
        }

        impl NativeProvider {
            fn new(outcome: NativeOutcome) -> Self {
                Self {
                    outcome,
                    captured: Mutex::new(Vec::new()),
                    local: MockProvider::replying("local summary"),
                }
            }
        }

        #[async_trait]
        impl LlmProvider for NativeProvider {
            fn name(&self) -> &str {
                "native"
            }
            fn provider(&self) -> Provider {
                Provider::OpenAi
            }
            fn complete(&self, request: CompletionRequest) -> CompletionStream {
                self.local.complete(request)
            }
            fn supports_native_context(&self, request: &CompletionRequest) -> bool {
                request.sampling.top_k.is_none()
            }
            async fn compact(
                &self,
                request: CompletionRequest,
                instructions: &str,
            ) -> anyhow::Result<Option<flashmind_types::NativeCompaction>> {
                if !self.supports_native_context(&request) {
                    return Ok(None);
                }
                assert!(instructions.contains("important reasoning"));
                self.captured.lock().unwrap().push(request);
                match self.outcome {
                    NativeOutcome::Success => Ok(Some(flashmind_types::NativeCompaction {
                        context: ReasoningDetails::native(
                            NativeReasoningFormat::Responses,
                            vec![
                                serde_json::json!({"type":"compaction","encrypted_content":"opaque","extra":"keep"}),
                            ],
                        ),
                        summary: "native checkpoint".into(),
                        usage: TokenUsage::default(),
                    })),
                    NativeOutcome::Unsupported => Ok(None),
                    NativeOutcome::Failed => anyhow::bail!("native failed"),
                    NativeOutcome::Pending => std::future::pending().await,
                }
            }
        }

        fn native_conversation() -> (Conversation, Model) {
            let model: Model = "openai:example-model".parse().unwrap();
            let mut conversation = Conversation::with_system("original instructions");
            conversation.add(ConversationEntry::user("original task"));
            conversation.add(
                ConversationEntry::assistant_with_reasoning(
                    "original answer",
                    Some("trace-only fact".into()),
                )
                .with_reasoning_details(ReasoningDetails::default(), model.clone()),
            );
            (conversation, model)
        }

        #[tokio::test]
        async fn native_compaction_precedes_local_summary_and_survives_reload_and_model_switches() {
            let (mut conversation, model) = native_conversation();
            let provider = NativeProvider::new(NativeOutcome::Success);
            let mut config = AgentLlmConfig::new(model.clone());
            config.reasoning = ReasoningLevel::High;
            conversation.set_compaction_context(
                &config,
                vec![ToolDefinition {
                    name: "lookup".into(),
                    description: "Find evidence".into(),
                    parameters: serde_json::json!({"type":"object"}),
                    deferred: false,
                    namespace: None,
                }],
            );
            let result = conversation
                .compact_with_llm_keeping_tokens(&provider, &model, u32::MAX)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(result.summary, "native checkpoint");
            assert!(provider.local.captured.lock().unwrap().is_empty());
            {
                let captured = provider.captured.lock().unwrap();
                assert_eq!(captured[0].reasoning, ReasoningLevel::High);
                assert_eq!(captured[0].max_tokens, Some(RESPONSE_BUDGET_TOKENS));
                assert_eq!(captured[0].tools[0].name, "lookup");
                assert_eq!(
                    captured[0].messages[2].reasoning.as_deref(),
                    Some("trace-only fact")
                );
            }
            let mut restored: Conversation =
                serde_json::from_str(&serde_json::to_string(&conversation).unwrap()).unwrap();
            restored.set_compaction_context(
                &config,
                conversation
                    .compaction_context
                    .as_ref()
                    .unwrap()
                    .tools
                    .clone(),
            );
            let messages = restored.to_messages_for_model(&model);
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[0].content, "original instructions");
            assert_eq!(
                messages[1]
                    .reasoning_details
                    .native_items(NativeReasoningFormat::Responses)
                    .unwrap(),
                [
                    serde_json::json!({"type":"compaction","encrypted_content":"opaque","extra":"keep"})
                ]
            );
            let other = restored.to_messages_for_model(&"openai:other-model".parse().unwrap());
            assert_eq!(other.len(), 2);
            assert_eq!(other[0].content, "original instructions");
            assert!(other[1].content.starts_with("native checkpoint"));
            assert!(other[1].content.contains("original task"));
            assert!(
                other
                    .iter()
                    .all(|message| message.reasoning_details.is_empty())
            );
            assert!(
                restored
                    .compact_with_llm_keeping_tokens(&provider, &model, 0)
                    .await
                    .unwrap()
                    .is_none()
            );
            assert_eq!(provider.captured.lock().unwrap().len(), 1);
            restored.add(ConversationEntry::user("next task"));
            assert_eq!(
                restored.to_messages_for_model(&model)[2].content,
                "next task"
            );
            restored
                .compact_with_llm_keeping_tokens(&provider, &model, 0)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(provider.captured.lock().unwrap()[1].messages.len(), 3);
            let messages = restored.to_messages_for_model(&model);
            assert_eq!(messages.len(), 3);
            assert!(messages[2].content.contains("next task"));
        }

        #[tokio::test]
        async fn a_native_checkpoint_from_an_older_version_still_loads() {
            let (mut conversation, model) = native_conversation();
            conversation
                .compact_with_llm_keeping_tokens(
                    &NativeProvider::new(NativeOutcome::Success),
                    &model,
                    0,
                )
                .await
                .unwrap();
            let expected = conversation.to_messages_for_model(&model);
            // Older versions saved no user messages in it.
            let EntryKind::Developer {
                content,
                metadata: Some(metadata),
                ..
            } = &mut conversation.entries[1].kind
            else {
                panic!("expected the checkpoint")
            };
            *content = "native checkpoint".into();
            assert!(
                metadata
                    .as_object_mut()
                    .unwrap()
                    .remove(USER_MESSAGES_FIELD)
                    .is_some()
            );
            let saved = serde_json::to_string(&conversation).unwrap();
            let restored: Conversation = serde_json::from_str(&saved).unwrap();
            let messages = restored.to_messages_for_model(&model);
            assert_eq!(messages[1].reasoning_details, expected[1].reasoning_details);
            let other: Model = "openai:other-model".parse().unwrap();
            assert_eq!(
                restored.to_messages_for_model(&other)[1].content,
                "native checkpoint"
            );
        }

        #[tokio::test]
        async fn switching_models_does_not_revive_an_earlier_native_window() {
            let (mut conversation, first) = native_conversation();
            let provider = NativeProvider::new(NativeOutcome::Success);
            conversation
                .compact_with_llm_keeping_tokens(&provider, &first, 0)
                .await
                .unwrap();
            conversation.add(ConversationEntry::user("second task"));
            let second: Model = "openai:second-model".parse().unwrap();
            conversation.add(
                ConversationEntry::assistant("second answer")
                    .with_reasoning_details(ReasoningDetails::default(), second.clone()),
            );
            conversation
                .compact_with_llm_keeping_tokens(&provider, &second, 0)
                .await
                .unwrap();
            // The second checkpoint replaced the first and the history, so the
            // first model sees only its summary text.
            let first_window = conversation.to_messages_for_model(&first);
            assert_eq!(first_window.len(), 2);
            assert!(
                first_window
                    .iter()
                    .all(|message| message.reasoning.is_none()
                        && message.reasoning_details.is_empty())
            );
            let summary = &first_window[1].content;
            assert!(summary.starts_with("native checkpoint"), "{summary}");
            assert_eq!(summary.matches("original task").count(), 1);
            assert_eq!(summary.matches("second task").count(), 1);
            let second_window = conversation.to_messages_for_model(&second);
            assert_eq!(second_window.len(), 2);
            assert!(!second_window[1].reasoning_details.is_empty());
        }

        #[tokio::test]
        async fn transport_changes_allow_local_recompaction_without_a_new_turn() {
            let (mut conversation, model) = native_conversation();
            let provider = NativeProvider::new(NativeOutcome::Success);
            conversation
                .compact_with_llm_keeping_tokens(&provider, &model, 0)
                .await
                .unwrap();
            let mut config = AgentLlmConfig::new(model.clone());
            config.sampling.top_k = Some(5);
            conversation.set_compaction_context(&config, vec![]);
            let result = conversation
                .compact_with_llm_keeping_tokens(&provider, &model, 0)
                .await
                .unwrap()
                .expect("local fallback must run");
            assert_eq!(result.summary, "local summary");
        }

        #[tokio::test]
        async fn transport_fallback_summarizes_the_native_checkpoint() {
            let (mut conversation, model) = native_conversation();
            let provider = NativeProvider::new(NativeOutcome::Success);
            conversation
                .compact_with_llm_keeping_tokens(&provider, &model, 0)
                .await
                .unwrap();
            let mut config = AgentLlmConfig::new(model);
            config.sampling.top_k = Some(5);
            let cancel = tokio_util::sync::CancellationToken::new();
            let mut stream = crate::streaming::stream_llm_response(
                &provider,
                &config,
                &cancel,
                &mut conversation,
                &[],
            );
            while stream.next().await.is_some() {}
            stream.take_result().unwrap().unwrap();
            let captured = provider.local.captured.lock().unwrap();
            let summary = &captured[0].messages[1].content;
            assert!(summary.starts_with("native checkpoint"), "{summary}");
            assert_eq!(captured[0].messages.len(), 2);
            assert!(
                captured[0]
                    .messages
                    .iter()
                    .all(|message| message.reasoning_details.is_empty())
            );
        }

        #[tokio::test]
        async fn changed_tools_invalidate_native_checkpoints() {
            let (mut conversation, model) = native_conversation();
            conversation
                .compact_with_llm_keeping_tokens(
                    &NativeProvider::new(NativeOutcome::Success),
                    &model,
                    0,
                )
                .await
                .unwrap();
            conversation.set_compaction_context(
                &AgentLlmConfig::new(model.clone()),
                vec![ToolDefinition {
                    name: "new_tool".into(),
                    description: "Changed tools".into(),
                    parameters: serde_json::json!({}),
                    deferred: false,
                    namespace: None,
                }],
            );
            let summary = &conversation.to_messages_for_model(&model)[1].content;
            assert!(summary.starts_with("native checkpoint"), "{summary}");
        }

        #[tokio::test]
        async fn unsupported_native_compaction_falls_back_but_failure_and_cancellation_keep_history()
         {
            let (mut conversation, model) = native_conversation();
            let provider = NativeProvider::new(NativeOutcome::Unsupported);
            assert_eq!(
                conversation
                    .compact_with_llm_keeping_tokens(&provider, &model, 0)
                    .await
                    .unwrap()
                    .unwrap()
                    .summary,
                "local summary"
            );
            assert_eq!(provider.local.captured.lock().unwrap().len(), 1);
            let (mut conversation, model) = native_conversation();
            let before = serde_json::to_value(&conversation).unwrap();
            assert!(
                conversation
                    .compact_with_llm_keeping_tokens(
                        &NativeProvider::new(NativeOutcome::Failed),
                        &model,
                        0
                    )
                    .await
                    .is_err()
            );
            assert_eq!(serde_json::to_value(&conversation).unwrap(), before);
            let provider = NativeProvider::new(NativeOutcome::Pending);
            {
                use std::future::Future;
                use std::task::{Context, Waker};
                let mut future = std::pin::pin!(
                    conversation.compact_with_llm_keeping_tokens(&provider, &model, 0)
                );
                assert!(
                    future
                        .as_mut()
                        .poll(&mut Context::from_waker(Waker::noop()))
                        .is_pending()
                );
            }
            assert_eq!(serde_json::to_value(&conversation).unwrap(), before);
        }

        fn test_model() -> Model {
            Model {
                provider: Provider::Ollama,
                model: AliasedModel {
                    name: "test".into(),
                    real_name: None,
                },
            }
        }

        #[tokio::test]
        async fn local_compaction_keeps_tool_exchanges_and_invalidates_bound_reasoning() {
            let mut conv = Conversation::with_system("sys");
            let details: ReasoningDetails = serde_json::from_value(serde_json::json!([
                {"type":"reasoning.encrypted","data":"opaque","index":0}
            ]))
            .unwrap();
            conv.add(ConversationEntry::user("old task"));
            conv.add(
                ConversationEntry::assistant_with_tool_calls(
                    "",
                    vec![ToolCall {
                        id: "call_old".into(),
                        name: "file_read".into(),
                        arguments: serde_json::json!({"path":"/srv/project/example.rs"}),
                    }],
                    Some("old thinking".into()),
                )
                .with_reasoning_details(details.clone(), test_model()),
            );
            conv.add(ConversationEntry::tool("call_old", "old evidence"));
            conv.add(ConversationEntry::assistant("old answer"));
            conv.add(ConversationEntry::user("recent task"));
            let recent = ConversationEntry::assistant_with_tool_calls(
                "",
                vec![ToolCall {
                    id: "call_recent".into(),
                    name: "example".into(),
                    arguments: serde_json::json!({}),
                }],
                None,
            )
            .with_reasoning_details(details.clone(), test_model());
            let mut prefix = RequestPrefix::from_request(&CompletionRequest::new(
                test_model(),
                conv.to_messages_for_model(&test_model()),
            ))
            .unwrap();
            prefix.push(&recent.to_message()).unwrap();
            conv.add(recent.with_reasoning_prefix(Some(prefix.digest())));
            assert!(
                !conv
                    .to_messages_for_model(&test_model())
                    .last()
                    .unwrap()
                    .reasoning_details
                    .is_empty()
            );
            conv.add(ConversationEntry::tool("call_recent", "recent evidence"));
            let provider = MockProvider::replying("summary");
            conv.compact_with_llm_keeping(&provider, &test_model(), 1)
                .await
                .unwrap()
                .unwrap();
            let captured = provider.captured.lock().unwrap();
            assert!(
                captured[0]
                    .messages
                    .iter()
                    .any(|message| message.content.contains("/srv/project/example.rs"))
            );
            assert!(
                captured[0]
                    .messages
                    .iter()
                    .all(|message| message.reasoning.is_none()
                        && message.reasoning_details.is_empty())
            );
            let messages = conv.to_messages_for_model(&test_model());
            let assistant = messages
                .iter()
                .find(|message| message.role == Role::Assistant)
                .unwrap();
            assert!(assistant.reasoning_details.is_empty());
            assert_eq!(conv.entries().iter().find(|entry| matches!(&entry.kind,
                EntryKind::Assistant { tool_calls: Some(calls), .. } if calls[0].id == "call_recent"))
                .unwrap().to_message().reasoning_details, details);
            assert_eq!(assistant.tool_calls.as_ref().unwrap()[0].id, "call_recent");
            assert!(
                messages
                    .iter()
                    .any(|message| message.tool_call_id.as_deref() == Some("call_recent"))
            );
            assert!(
                conv.entries().iter().any(|entry| entry.is_summary()
                    && entry.content().contains("/srv/project/example.rs"))
            );
        }

        #[tokio::test]
        async fn manual_compaction_summarizes_history_under_the_recent_budget() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("first question"));
            conv.add(ConversationEntry::assistant("first answer"));
            conv.add(ConversationEntry::user("recent question"));
            conv.add(ConversationEntry::assistant("recent answer"));
            let provider = MockProvider::replying("conversation summary");
            let model = test_model();
            let events: Vec<_> = crate::compaction::compact_manually(&mut conv, &provider, &model)
                .collect()
                .await;
            assert!(
                matches!(events.as_slice(), [AgentEvent::Compacted(summary)] if summary == "conversation summary")
            );
            let messages = conv.to_messages();
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[0].role, Role::System);
            assert_eq!(messages[1].role, Role::Developer);
            assert_eq!(
                messages[1].content,
                carrying(
                    "conversation summary",
                    &["first question", "recent question"]
                )
            );
            assert_eq!(conv.entries().len(), 2);
            assert!(conv.entries().last().unwrap().is_summary());
        }

        #[tokio::test]
        async fn manual_compaction_preserves_history_when_the_summary_fails() {
            for response in [vec![], vec![Err("example stream failure".into())]] {
                let mut conv = Conversation::with_system("sys");
                conv.add(ConversationEntry::user("question"));
                conv.add(ConversationEntry::assistant("answer"));
                conv.add(ConversationEntry::memory("remembered fact", "m1", 0.9));
                let before = conv.entries().to_vec();
                let provider = MockProvider::new(response);
                let model = test_model();
                let events: Vec<_> =
                    crate::compaction::compact_manually(&mut conv, &provider, &model)
                        .collect()
                        .await;
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, AgentEvent::Compacted(_)))
                );
                assert_eq!(conv.entries().len(), before.len());
                for (entry, original) in conv.entries().iter().zip(&before) {
                    assert_eq!(entry.timestamp, original.timestamp);
                    assert_eq!(entry.content(), original.content());
                }
            }
        }

        #[tokio::test]
        async fn manual_compaction_without_history_skips_the_model() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::memory("remembered fact", "m1", 0.9));
            let provider = MockProvider::new(vec![]);
            let model = test_model();
            let events: Vec<_> = crate::compaction::compact_manually(&mut conv, &provider, &model)
                .collect()
                .await;
            assert!(
                matches!(events.as_slice(), [AgentEvent::Status(message)] if message == "Nothing to summarize.")
            );
            assert!(provider.captured().lock().unwrap().is_empty());
            assert_eq!(conv.entries().len(), 2);
        }

        #[tokio::test]
        async fn a_summary_is_made_for_the_agents_user_on_its_hosts() {
            let llm = AgentLlmConfig::new("ollama:agent".parse().unwrap())
                .with_user("example-user")
                .with_provider_preferences(ProviderPreferences {
                    zdr: Some(true),
                    ..Default::default()
                });

            // Also when another model writes it.
            for model in [llm.model.clone(), "ollama:other".parse().unwrap()] {
                let mut conv = Conversation::with_system("sys");
                conv.add(ConversationEntry::user("a question"));
                conv.set_compaction_context(&llm, vec![]);
                let provider = MockProvider::replying("summary");
                conv.compact_with_llm_keeping(&provider, &model, 0)
                    .await
                    .unwrap()
                    .expect("a summary");

                let captured = provider.captured();
                let requests = captured.lock().unwrap();
                assert_eq!(requests[0].model, model);
                assert_eq!(requests[0].user, llm.user);
                let preferences = requests[0].provider_preferences.as_ref().unwrap();
                assert_eq!(preferences.zdr, Some(true));
            }
        }

        #[tokio::test]
        async fn empty_conversation_returns_none_and_doesnt_mutate() {
            let mut conv = Conversation::new();
            let provider = MockProvider::new(vec![]);
            let result = conv.compact_with_llm(&provider, &test_model()).await;
            assert!(matches!(result, Ok(None)));
            assert_eq!(conv.entries().len(), 0);
        }

        #[tokio::test]
        async fn only_system_prompt_returns_none_and_doesnt_strip_memories() {
            let mut conv = Conversation::with_system("you are helpful");
            conv.add(ConversationEntry::memory("a fact", "m1", 0.9));
            conv.add(ConversationEntry::reminder("a reminder"));

            let provider = MockProvider::new(vec![]);
            let result = conv.compact_with_llm(&provider, &test_model()).await;

            assert!(matches!(result, Ok(None)));
            // Memories and reminders must NOT have been stripped — nothing
            // was summarizable, so the conversation is untouched.
            assert!(conv.entries().iter().any(|e| e.is_memory()));
            assert!(conv.entries().iter().any(|e| e.is_reminder()));
        }

        #[tokio::test]
        async fn happy_path_replaces_history_with_the_summary() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::memory("old fact", "m1", 0.9));
            conv.add(ConversationEntry::user("hello"));
            conv.add(ConversationEntry::assistant("hi there"));

            // keep_recent_turns=0 so everything is summarized
            let provider = MockProvider::replying("a brief summary");
            let captured = provider.captured();
            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await;

            assert_eq!(
                result.unwrap().map(|r| r.summary),
                Some("a brief summary".to_string())
            );
            let messages = conv.to_messages();
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[0].role, Role::System);
            assert_eq!(messages[1].role, Role::Developer);
            assert_eq!(messages[1].content, carrying("a brief summary", &["hello"]));
            assert_eq!(conv.entries().len(), 2);
            assert!(conv.entries()[1].is_summary());
            assert_eq!(
                conv.entries()[1].content(),
                carrying("a brief summary", &["hello"])
            );
            assert_eq!(conv.entries()[1].kept(), Some(0));

            // The captured request must NOT include any memory entries.
            let reqs = captured.lock().unwrap();
            assert_eq!(reqs.len(), 1);
            for m in &reqs[0].messages {
                assert_ne!(m.content, "old fact");
            }
        }

        #[tokio::test]
        async fn preserves_recent_turns_after_summary() {
            let mut conv = Conversation::with_system("sys");
            // Old turns (will be summarized)
            conv.add(ConversationEntry::user("old question 1"));
            conv.add(ConversationEntry::assistant("old answer 1"));
            conv.add(ConversationEntry::user("old question 2"));
            conv.add(ConversationEntry::assistant("old answer 2"));
            // Recent turns (will be kept)
            conv.add(ConversationEntry::user("recent question"));
            conv.add(ConversationEntry::assistant("recent answer"));

            let provider = MockProvider::replying("summary of old stuff");
            let captured = provider.captured();
            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 1)
                .await;

            assert_eq!(
                result.unwrap().map(|r| r.summary),
                Some("summary of old stuff".to_string())
            );
            // Active wire messages: system + summary + recent user + recent assistant
            let messages = conv.to_messages();
            assert_eq!(messages.len(), 4);
            assert_eq!(messages[0].role, Role::System);
            assert_eq!(
                messages[1].content,
                carrying(
                    "summary of old stuff",
                    &["old question 1", "old question 2"]
                )
            );
            assert_eq!(messages[2].role, Role::User);
            assert_eq!(messages[2].content, "recent question");
            assert_eq!(messages[3].role, Role::Assistant);
            assert_eq!(messages[3].content, "recent answer");
            // Memory holds the system prompt, the summary and the kept turn.
            assert_eq!(conv.entries().len(), 4);
            assert!(conv.entries()[1].is_summary());
            assert_eq!(conv.entries()[1].kept(), Some(2));
            assert_eq!(conv.entries()[2].content(), "recent question");
            assert_eq!(conv.entries()[3].content(), "recent answer");

            // The recent entries must NOT appear in the summarization request.
            let reqs = captured.lock().unwrap();
            for m in &reqs[0].messages {
                assert_ne!(m.content, "recent question");
                assert_ne!(m.content, "recent answer");
            }
        }

        #[tokio::test]
        async fn keeps_tool_calls_with_recent_turns() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("old msg"));
            conv.add(ConversationEntry::assistant("old reply"));
            // Recent turn with tool calls
            conv.add(ConversationEntry::user("search for X"));
            conv.add(ConversationEntry::assistant_with_tool_calls(
                "searching",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "web_search".into(),
                    arguments: serde_json::json!({"q": "X"}),
                }],
                None,
            ));
            conv.add(ConversationEntry::tool("c1", "found X"));
            conv.add(ConversationEntry::assistant("here are results"));

            let provider = MockProvider::replying("summary");
            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 1)
                .await;

            assert!(result.unwrap().is_some());
            // Active wire messages: system + summary + user + assistant(tool_calls) + tool + assistant
            let messages = conv.to_messages();
            assert_eq!(messages.len(), 6);
            assert_eq!(messages[2].role, Role::User);
            assert_eq!(messages[2].content, "search for X");
            assert_eq!(messages[4].role, Role::Tool);
            assert_eq!(conv.entries().len(), 6);
            assert!(conv.entries()[1].is_summary());
            assert_eq!(conv.entries()[1].kept(), Some(4));
        }

        // -------------------------------------------------------------------
        // Token-budget keep-recent + Files Touched
        // -------------------------------------------------------------------

        #[tokio::test]
        async fn token_budget_keeps_recent_snapped_to_user_boundary() {
            let mut conv = Conversation::with_system("sys");
            // Two old turns (~10 chars each) then one large recent turn.
            conv.add(ConversationEntry::user("old q one!!"));
            conv.add(ConversationEntry::assistant("old a one!!"));
            conv.add(ConversationEntry::user("old q two!!"));
            conv.add(ConversationEntry::assistant("old a two!!"));
            conv.add(ConversationEntry::user("recent question"));
            conv.add(ConversationEntry::assistant("recent answer"));

            // Budget of 10 tokens ≈ 20 chars (CHARS_PER_TOKEN=2). The newest
            // user+assistant pair (~28 chars) already exceeds it, so only the
            // last turn is kept and it snaps to the "recent question" boundary.
            let provider = MockProvider::replying("summary");
            let result = conv
                .compact_with_llm_keeping_tokens(&provider, &test_model(), 10)
                .await;

            assert!(result.unwrap().is_some());
            // Active wire messages: system + summary + recent user + recent assistant
            let messages = conv.to_messages();
            assert_eq!(messages.len(), 4);
            assert_eq!(
                messages[1].content,
                carrying("summary", &["old q one!!", "old q two!!"])
            );
            assert_eq!(messages[2].role, Role::User);
            assert_eq!(messages[2].content, "recent question");
            assert_eq!(messages[3].content, "recent answer");
            assert_eq!(conv.entries().len(), 4);
            assert!(conv.entries()[1].is_summary());
        }

        #[tokio::test]
        async fn token_budget_keeps_everything_when_under_budget() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("q"));
            conv.add(ConversationEntry::assistant("a"));

            let provider = MockProvider::replying("summary");
            // Huge budget → nothing to summarize.
            let result = conv
                .compact_with_llm_keeping_tokens(&provider, &test_model(), 1_000_000)
                .await;

            assert!(result.unwrap().is_none());
            assert_eq!(conv.entries().len(), 3);
        }

        /// A summary followed by the user messages it carries.
        fn carrying(summary: &str, messages: &[&str]) -> String {
            let messages: String = messages
                .iter()
                .map(|message| format!("\n\n<user_message>\n{message}\n</user_message>"))
                .collect();
            format!("{summary}{USER_MESSAGES_HEADER}{messages}")
        }

        /// A turn stopped after a tool round: the model has more to do.
        fn mid_task(conv: &mut Conversation, call_id: &str, output: &str) {
            conv.add(ConversationEntry::assistant_with_tool_calls(
                "",
                vec![ToolCall {
                    id: call_id.into(),
                    name: "exec".into(),
                    arguments: serde_json::json!({}),
                }],
                None,
            ));
            conv.add(ConversationEntry::tool(call_id, output));
        }

        #[tokio::test]
        async fn mid_task_compaction_asks_the_model_to_continue_the_request() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("fix the failing test"));
            mid_task(&mut conv, "c1", "test output");

            let result = conv
                .compact_with_llm_keeping_tokens(
                    &MockProvider::replying("summary"),
                    &test_model(),
                    0,
                )
                .await;

            assert!(result.unwrap().is_some());
            let messages = conv.to_messages();
            assert_eq!(messages.len(), 3);
            assert_eq!(messages[1].content, "summary");
            assert!(messages[2].content.starts_with(CONTINUATION_NOTE));
            assert!(messages[2].content.ends_with("fix the failing test"));
            let entries = conv.entries();
            assert_eq!(entries.len(), 3);
            assert!(entries[1].is_summary());
            assert!(entries[2].is_reminder());
        }

        #[tokio::test]
        async fn second_mid_task_compaction_still_repeats_the_request() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("fix the failing test"));
            mid_task(&mut conv, "c1", "test output");
            conv.compact_with_llm_keeping_tokens(
                &MockProvider::replying("summary"),
                &test_model(),
                0,
            )
            .await
            .unwrap();
            mid_task(&mut conv, "c2", "more output");

            conv.compact_with_llm_keeping_tokens(
                &MockProvider::replying("summary"),
                &test_model(),
                0,
            )
            .await
            .unwrap();

            let last = conv.entries().last().unwrap();
            assert!(last.is_reminder());
            assert!(last.content().ends_with("fix the failing test"));
            let messages = conv.to_messages();
            assert_eq!(messages.len(), 3);
            assert!(messages[2].content.ends_with("fix the failing test"));
        }

        #[tokio::test]
        async fn mid_task_turn_over_the_recent_budget_is_summarized() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("old question"));
            conv.add(ConversationEntry::assistant("old answer"));
            conv.add(ConversationEntry::user("long task"));
            mid_task(&mut conv, "c1", &"x".repeat(200));

            // 10 tokens is about 20 chars; the current turn alone is far over.
            conv.compact_with_llm_keeping_tokens(
                &MockProvider::replying("summary"),
                &test_model(),
                10,
            )
            .await
            .unwrap();

            let messages = conv.to_messages();
            assert_eq!(messages.len(), 3);
            assert_eq!(messages[1].content, carrying("summary", &["old question"]));
            assert!(messages[2].content.ends_with("long task"));
            let entries = conv.entries();
            assert_eq!(entries.len(), 3);
            assert!(entries[1].is_summary());
            assert!(entries[2].is_reminder());
        }

        #[tokio::test]
        async fn finished_turn_over_the_recent_budget_is_kept() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("old question"));
            conv.add(ConversationEntry::assistant("old answer"));
            conv.add(ConversationEntry::user("long task"));
            mid_task(&mut conv, "c1", &"x".repeat(200));
            conv.add(ConversationEntry::assistant("done"));

            conv.compact_with_llm_keeping_tokens(
                &MockProvider::replying("summary"),
                &test_model(),
                10,
            )
            .await
            .unwrap();

            let messages = conv.to_messages();
            assert_eq!(messages[1].content, carrying("summary", &["old question"]));
            assert_eq!(messages[2].content, "long task");
            assert!(!conv.entries().iter().any(ConversationEntry::is_reminder));
        }

        #[tokio::test]
        async fn iterative_compaction_summarizes_only_the_active_window() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("turn 1"));
            conv.add(ConversationEntry::assistant("reply 1"));
            conv.add(ConversationEntry::user("turn 2"));
            conv.add(ConversationEntry::assistant("reply 2"));

            let first = MockProvider::replying("summary 1");
            conv.compact_with_llm_keeping(&first, &test_model(), 1)
                .await
                .unwrap()
                .unwrap();

            conv.add(ConversationEntry::user("turn 3"));
            conv.add(ConversationEntry::assistant("reply 3"));

            let second = MockProvider::replying("summary 2");
            let captured = second.captured();
            conv.compact_with_llm_keeping(&second, &test_model(), 1)
                .await
                .unwrap()
                .unwrap();

            // Second compaction sees summary 1 + turn 2, never pre-summary turn 1.
            let reqs = captured.lock().unwrap();
            assert_eq!(reqs.len(), 1);
            assert!(reqs[0].messages[0].content.contains("Update the existing"));
            assert!(reqs[0].messages.iter().any(|m| m.content == "summary 1"));
            assert!(reqs[0].messages.iter().any(|m| m.content == "turn 2"));
            assert!(reqs[0].messages.iter().all(|m| m.content != "turn 1"));
            assert!(reqs[0].messages.iter().all(|m| m.content != "turn 3"));

            // Wire messages start at summary 2 and keep turn 3.
            let wire: Vec<_> = conv.to_messages().into_iter().map(|m| m.content).collect();
            assert_eq!(
                wire,
                [
                    "sys",
                    &carrying("summary 2", &["turn 1", "turn 2"]),
                    "turn 3",
                    "reply 3"
                ]
            );

            // Memory holds only the active window; older turns live in the
            // transcript.
            let visible: Vec<_> = conv
                .entries()
                .iter()
                .filter(|e| e.is_user() || e.is_assistant())
                .map(ConversationEntry::content)
                .collect();
            assert_eq!(visible, ["turn 3", "reply 3"]);
        }

        #[tokio::test]
        async fn compaction_without_new_turns_after_summary_is_a_noop() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("turn 1"));
            conv.add(ConversationEntry::assistant("reply 1"));
            conv.compact_with_llm_keeping(&MockProvider::replying("summary"), &test_model(), 0)
                .await
                .unwrap()
                .unwrap();

            let unused = MockProvider::new(vec![]);
            assert!(
                conv.compact_with_llm_keeping(&unused, &test_model(), 0)
                    .await
                    .unwrap()
                    .is_none()
            );
            let events: Vec<_> =
                crate::compaction::compact_manually(&mut conv, &unused, &test_model())
                    .collect()
                    .await;
            assert!(
                matches!(events.as_slice(), [AgentEvent::Status(msg)] if msg == "Nothing to summarize.")
            );
            assert!(unused.captured().lock().unwrap().is_empty());
        }

        #[tokio::test]
        async fn active_window_helpers_ignore_the_dropped_history() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::memory("old memory", "mem-old", 0.9));
            conv.add(ConversationEntry::user_with_parts(
                "see image",
                vec![ContentPart::Image {
                    media_type: "image/png".into(),
                    data: "base64data".into(),
                }],
            ));
            conv.add(ConversationEntry::tool("c1", "x".repeat(500)));
            conv.add(ConversationEntry::assistant("noted"));
            conv.compact_with_llm_keeping(&MockProvider::replying("summary"), &test_model(), 0)
                .await
                .unwrap()
                .unwrap();

            assert!(conv.memory_ids().is_empty());
            assert_eq!(conv.strip_binary_parts(), 0);
            assert_eq!(conv.entries().len(), 2);
        }

        #[tokio::test]
        async fn summary_appends_files_touched() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("edit the config"));
            conv.add(ConversationEntry::assistant_with_tool_calls(
                "reading then writing",
                vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "file_read".into(),
                        arguments: serde_json::json!({"path": "src/lib.rs"}),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "str_replace".into(),
                        arguments: serde_json::json!({"file_path": "src/main.rs"}),
                    },
                ],
                None,
            ));
            conv.add(ConversationEntry::tool("c1", "contents"));
            conv.add(ConversationEntry::tool("c2", "ok"));

            let provider = MockProvider::replying("did the edit");
            let summary = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await
                .unwrap()
                .unwrap()
                .summary;

            assert!(summary.contains("## Files Touched"), "got: {summary}");
            assert!(
                summary.contains("### Modified\n- src/main.rs"),
                "got: {summary}"
            );
            assert!(summary.contains("### Read\n- src/lib.rs"), "got: {summary}");
        }

        #[test]
        fn files_touched_block_classifies_and_dedupes() {
            let read_then_modified = ConversationEntry::assistant_with_tool_calls(
                "",
                vec![
                    ToolCall {
                        id: "a".into(),
                        name: "grep".into(),
                        arguments: serde_json::json!({"path": "a.rs"}),
                    },
                    ToolCall {
                        id: "b".into(),
                        name: "file_read".into(),
                        arguments: serde_json::json!({"path": "b.rs"}),
                    },
                    // b.rs is later modified → should only show under Modified.
                    ToolCall {
                        id: "c".into(),
                        name: "file_write".into(),
                        arguments: serde_json::json!({"path": "b.rs"}),
                    },
                ],
                None,
            );
            let entries = [&read_then_modified];
            let block = files_touched_block(&entries).expect("some files");
            assert!(block.contains("### Modified\n- b.rs"), "got: {block}");
            assert!(block.contains("### Read\n- a.rs"), "got: {block}");
            // b.rs must not also appear under Read.
            assert_eq!(block.matches("b.rs").count(), 1, "got: {block}");

            // No file ops → None.
            let plain = ConversationEntry::assistant("just text");
            assert!(files_touched_block(&[&plain]).is_none());
        }

        #[tokio::test]
        async fn all_recent_returns_none() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("q1"));
            conv.add(ConversationEntry::assistant("a1"));

            let provider = MockProvider::new(vec![]);
            // keep_recent_turns=3 but only 1 turn exists — nothing to summarize
            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 3)
                .await;

            assert!(matches!(result, Ok(None)));
            // Conversation must be untouched
            assert_eq!(conv.entries().len(), 3);
        }

        #[tokio::test]
        async fn iterative_summary_uses_iterative_prompt() {
            let mut conv = Conversation::with_system("sys");
            // Previous summary from earlier compaction
            conv.add(ConversationEntry::summary("old summary content"));
            conv.add(ConversationEntry::user("new question"));
            conv.add(ConversationEntry::assistant("new answer"));
            conv.add(ConversationEntry::user("another question"));
            conv.add(ConversationEntry::assistant("another answer"));

            let provider = MockProvider::replying("updated summary");
            let captured = provider.captured();
            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 1)
                .await;

            assert_eq!(
                result.unwrap().map(|r| r.summary),
                Some("updated summary".to_string())
            );
            // The system prompt sent to the compaction LLM should be the iterative variant
            let reqs = captured.lock().unwrap();
            assert!(
                reqs[0].messages[0].content.contains("Update the existing"),
                "should use iterative compaction prompt when prior summary exists"
            );
        }

        #[tokio::test]
        async fn llm_error_leaves_conversation_untouched() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::memory("keep me", "m1", 0.9));
            conv.add(ConversationEntry::user("hi"));
            conv.add(ConversationEntry::assistant("hello"));

            let provider = MockProvider::new(vec![Err("boom".into())]);
            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await;

            assert!(result.is_err());
            // Memories and reminders must survive a failed compaction.
            assert!(conv.entries().iter().any(|e| e.is_memory()));
            assert!(conv.entries().iter().any(|e| e.is_user()));
            assert!(conv.entries().iter().any(|e| e.is_assistant()));
        }

        #[tokio::test]
        async fn empty_summary_returns_ok_none_and_doesnt_mutate() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::memory("keep me", "m1", 0.9));
            conv.add(ConversationEntry::user("hi"));

            let provider = MockProvider::replying("   ");
            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await;

            assert!(matches!(result, Ok(None)));
            assert!(conv.entries().iter().any(|e| e.is_memory()));
        }

        #[tokio::test]
        async fn assistant_tool_calls_are_stripped_from_request() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("run something"));
            conv.add(ConversationEntry::assistant_with_tool_calls(
                "ok working",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "exec".into(),
                    arguments: serde_json::json!({"cmd": "ls"}),
                }],
                None,
            ));
            conv.add(ConversationEntry::tool("c1", "file1\nfile2"));
            conv.add(ConversationEntry::assistant("done"));

            let provider = MockProvider::replying("summary");
            let captured = provider.captured();
            let _ = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await;

            let reqs = captured.lock().unwrap();
            assert_eq!(reqs.len(), 1);
            for m in &reqs[0].messages {
                assert!(
                    m.tool_calls.is_none(),
                    "compaction request must not include tool_calls; declared tools is empty"
                );
                assert_ne!(
                    m.role,
                    Role::Tool,
                    "tool-role messages get rejected without a paired tool_call; should be rewritten"
                );
            }
            // The assistant message keeps its content + a tool-call annotation.
            assert!(reqs[0].messages.iter().any(|m| m.role == Role::Assistant
                && m.content.contains("ok working")
                && m.content.contains("[tool calls: exec]")));
            // The tool result becomes a developer message.
            assert!(
                reqs[0]
                    .messages
                    .iter()
                    .any(|m| m.role == Role::Developer && m.content.contains("[tool result]"))
            );
        }

        #[tokio::test]
        async fn trailing_user_does_not_produce_consecutive_user_messages() {
            // Merge the instruction into the final user message so it stays
            // a user turn without adding adjacent user messages.
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("hi"));

            let provider = MockProvider::replying("summary");
            let captured = provider.captured();
            let _ = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await;

            let reqs = captured.lock().unwrap();
            let msgs = &reqs[0].messages;
            assert_eq!(msgs.last().unwrap().role, Role::User);
            assert!(msgs.last().unwrap().content.starts_with("hi\n\n"));
            // No two adjacent user messages.
            for pair in msgs.windows(2) {
                assert!(
                    !(pair[0].role == Role::User && pair[1].role == Role::User),
                    "adjacent user messages would be rejected by Anthropic"
                );
            }
        }

        #[tokio::test]
        async fn summary_request_ends_with_a_user_turn_after_assistant_output() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("question"));
            conv.add(ConversationEntry::assistant("answer"));
            let provider = MockProvider::replying("summary");
            conv.compact_with_llm_keeping(&provider, &test_model(), 0)
                .await
                .unwrap();
            let requests = provider.captured();
            let requests = requests.lock().unwrap();
            let messages = &requests[0].messages;
            assert_eq!(messages.last().unwrap().role, Role::User);
            assert!(
                messages
                    .last()
                    .unwrap()
                    .content
                    .contains("Now produce the summary")
            );
            assert!(
                messages
                    .iter()
                    .any(|message| message.role == Role::Assistant && message.content == "answer")
            );
        }

        #[tokio::test]
        async fn budget_cut_keeps_the_previous_summary() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::summary("the previous summary"));
            conv.add(ConversationEntry::user("old question"));
            conv.add(ConversationEntry::assistant("y".repeat(5_000)));
            conv.add(ConversationEntry::user("recent question"));
            conv.add(ConversationEntry::assistant("recent answer"));
            let provider = MockProvider::replying("summary").with_context_window(4_000);

            conv.compact_with_llm_keeping(&provider, &test_model(), 0)
                .await
                .unwrap();

            let requests = provider.captured();
            let requests = requests.lock().unwrap();
            let messages = &requests[0].messages;
            assert_eq!(messages[0].content, COMPACTION_PROMPT_ITERATIVE);
            assert_eq!(messages[1].content, "the previous summary");
            assert!(messages[2].content.starts_with("old question"));
        }

        #[tokio::test]
        async fn compaction_carries_user_messages_verbatim() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("never touch the parser"));
            conv.add(ConversationEntry::assistant("understood"));
            conv.add(ConversationEntry::user("now rename the module"));
            conv.add(ConversationEntry::assistant("renamed"));

            let result = conv
                .compact_with_llm_keeping(&MockProvider::replying("summary"), &test_model(), 0)
                .await
                .unwrap()
                .unwrap();

            assert_eq!(result.summary, "summary", "shown without the messages");
            let content = conv.to_messages()[1].content.clone();
            assert!(content.starts_with("summary"), "{content}");
            let first = content.find("never touch the parser").unwrap();
            assert!(first < content.find("now rename the module").unwrap());
        }

        #[tokio::test]
        async fn a_second_compaction_still_carries_user_messages_once() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("never touch the parser"));
            conv.add(ConversationEntry::assistant("understood"));
            conv.compact_with_llm_keeping(&MockProvider::replying("summary"), &test_model(), 0)
                .await
                .unwrap();
            // As after a restart.
            let saved = serde_json::to_string(&conv.entries()[1]).unwrap();
            let mut conv = Conversation::with_system("sys");
            conv.add(serde_json::from_str(&saved).unwrap());
            conv.add(ConversationEntry::user("now rename the module"));
            conv.add(ConversationEntry::assistant("renamed"));
            let provider = MockProvider::replying("summary");

            conv.compact_with_llm_keeping(&provider, &test_model(), 0)
                .await
                .unwrap();

            let content = conv.to_messages()[1].content.clone();
            assert_eq!(content.matches("never touch the parser").count(), 1);
            assert_eq!(content.matches("now rename the module").count(), 1);
            let requests = provider.captured();
            let requests = requests.lock().unwrap();
            assert_eq!(requests[0].messages[1].content, "summary");
        }

        #[tokio::test]
        async fn carried_user_messages_stay_within_their_budget() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("the oldest request"));
            conv.add(ConversationEntry::user("z".repeat(4_000)));
            conv.add(ConversationEntry::user("w".repeat(500)));
            conv.add(ConversationEntry::user("the newest request"));
            conv.add(ConversationEntry::assistant("done"));
            // A tenth of the window is 400 tokens, about 800 characters.
            let provider = MockProvider::replying("summary").with_context_window(4_000);

            conv.compact_with_llm_keeping(&provider, &test_model(), 0)
                .await
                .unwrap();

            let content = conv.to_messages()[1].content.clone();
            assert!(content.contains("the newest request"));
            assert!(content.contains(&"w".repeat(500)));
            assert!(!content.contains("zzzz"));
            assert!(!content.contains("the oldest request"), "no gaps");
        }

        /// Every message sent in request `index`, joined.
        fn sent(provider: &MockProvider, index: usize) -> String {
            let captured = provider.captured();
            let captured = captured.lock().unwrap();
            let messages = captured[index].messages.iter();
            messages
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        }

        fn requests(provider: &MockProvider) -> usize {
            provider.captured().lock().unwrap().len()
        }

        #[tokio::test]
        async fn long_tool_output_is_shortened_before_anything_else() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("the first request"));
            let output = format!("HEAD{}TAIL", "é".repeat(4_000));
            conv.add(ConversationEntry::tool("c1", output));
            conv.add(ConversationEntry::assistant("the last answer"));
            let provider = MockProvider::replying("summary").with_context_window(4_000);

            conv.compact_with_llm_keeping(&provider, &test_model(), 0)
                .await
                .unwrap();

            assert_eq!(requests(&provider), 1);
            let sent = sent(&provider, 0);
            for text in ["the first request", "HEAD", "TAIL", "the last answer"] {
                assert!(sent.contains(text), "{text}");
            }
        }

        #[tokio::test]
        async fn a_history_over_the_input_limit_is_summarized_in_parts() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("the first request"));
            conv.add(ConversationEntry::assistant("y".repeat(6_000)));
            conv.add(ConversationEntry::user("the second request"));
            conv.add(ConversationEntry::assistant("the last answer"));
            let usage = TokenUsage {
                prompt_tokens: 100,
                completion_tokens: 10,
                total_tokens: 110,
                cache_creation_tokens: 9,
                cache_creation_1h_tokens: 5,
                billed_usd: Some(Decimal::ONE),
                ..TokenUsage::default()
            };
            let provider = MockProvider::new(vec![
                Ok(StreamEvent::ContentDelta("summary".into())),
                Ok(StreamEvent::Usage(usage)),
                Ok(StreamEvent::Finished(FinishReason::Stop)),
            ])
            .with_context_window(4_000);

            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await
                .unwrap()
                .unwrap();

            let parts = requests(&provider);
            assert_eq!(parts, 3);
            let all: Vec<String> = (0..parts).map(|index| sent(&provider, index)).collect();
            assert!(all[0].contains("the first request"));
            assert!(all[2].contains("the last answer"));
            let answer: usize = all.iter().map(|sent| sent.matches('y').count()).sum();
            assert!(answer >= 6_000);
            // Each later part updates the summary so far.
            assert!(all[1].starts_with(COMPACTION_PROMPT_ITERATIVE));
            assert!(all[1].contains("\nsummary\n"), "{}", all[1]);
            assert_eq!(result.usage.prompt_tokens, 300);
            assert_eq!(result.usage.cache_creation_1h_tokens, 15);
            assert_eq!(result.usage.billed_usd, Some(Decimal::from(3)));
            let content = conv.to_messages()[1].content.clone();
            assert_eq!(content.matches("the first request").count(), 1);
            assert_eq!(content.matches("the second request").count(), 1);
        }

        #[tokio::test]
        async fn history_beyond_the_last_part_is_reported() {
            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("the first request"));
            conv.add(ConversationEntry::assistant("y".repeat(40_000)));
            conv.add(ConversationEntry::user("the last request"));
            conv.add(ConversationEntry::assistant("done"));
            let provider = MockProvider::replying("summary").with_context_window(4_000);

            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await
                .unwrap()
                .unwrap();

            assert_eq!(requests(&provider), MAX_COMPACTION_PARTS);
            assert!(result.summary.contains("not covered"), "{}", result.summary);
            assert!(!sent(&provider, 0).contains("the first request"));
            let content = conv.to_messages()[1].content.clone();
            assert!(content.contains("the first request"), "carried verbatim");
        }

        #[tokio::test]
        async fn a_failed_part_leaves_the_conversation_unchanged() {
            struct FailsSecond(MockProvider);

            #[async_trait]
            impl LlmProvider for FailsSecond {
                fn name(&self) -> &str {
                    "fails-second"
                }

                fn provider(&self) -> Provider {
                    Provider::Ollama
                }

                async fn context_window(&self, _: &Model) -> Option<u32> {
                    Some(4_000)
                }

                fn complete(&self, request: CompletionRequest) -> CompletionStream {
                    let stream = self.0.complete(request);
                    if requests(&self.0) < 2 {
                        return stream;
                    }
                    Box::pin(futures_util::stream::once(async {
                        Err(anyhow::anyhow!("dropped"))
                    }))
                }
            }

            let mut conv = Conversation::with_system("sys");
            conv.add(ConversationEntry::user("request"));
            conv.add(ConversationEntry::assistant("y".repeat(6_000)));
            let before = serde_json::to_value(&conv).unwrap();
            let provider = FailsSecond(MockProvider::replying("summary"));

            let result = conv
                .compact_with_llm_keeping(&provider, &test_model(), 0)
                .await;

            assert!(result.is_err());
            assert_eq!(requests(&provider.0), 2);
            assert_eq!(serde_json::to_value(&conv).unwrap(), before);

            // The first part was paid for, so it is still reported.
            let provider = FailsSecond(MockProvider::new(vec![
                Ok(StreamEvent::ContentDelta("summary".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    prompt_tokens: 100,
                    total_tokens: 110,
                    ..TokenUsage::default()
                })),
                Ok(StreamEvent::Finished(FinishReason::Stop)),
            ]));
            let model = test_model();
            let events: Vec<_> = crate::compaction::compact_manually(&mut conv, &provider, &model)
                .collect()
                .await;
            assert!(events.iter().any(|event| matches!(
                event,
                AgentEvent::CompactionUsage { usage, .. } if usage.prompt_tokens == 100
            )));
            assert!(matches!(events.last(), Some(AgentEvent::Error(_))));
        }

        #[test]
        fn a_history_that_lost_entries_is_not_measured_any_more() {
            type Change = fn(&mut Conversation);
            let changes: [(Change, bool); 5] = [
                (|conv| conv.truncate(1), false),
                (Conversation::clear, false),
                (Conversation::strip_memories, false),
                (Conversation::strip_agent_progress, true),
                (|conv| conv.truncate(3), true),
            ];
            for (index, (change, measured)) in changes.into_iter().enumerate() {
                let mut conv = Conversation::with_system("sys");
                conv.add(ConversationEntry::memory("fact", "m1", 0.9));
                conv.add(ConversationEntry::assistant("answer"));
                conv.set_measured(1_000, 10);
                conv.add(ConversationEntry::user("a question taken back"));
                change(&mut conv);
                for _ in 0..4 {
                    conv.add(ConversationEntry::user("next"));
                }
                assert_eq!(conv.request_tokens().is_some(), measured, "change {index}");
            }
        }
    }
}
