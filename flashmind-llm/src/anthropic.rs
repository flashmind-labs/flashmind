//! Anthropic direct API provider.
//!
//! Uses the Anthropic Messages API with SSE streaming. Supports tool calling,
//! reasoning (extended thinking), and image/document inputs.
//!
//! See <https://docs.anthropic.com/en/api/messages> for the API reference.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use async_stream::stream;
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use eventsource_stream::EventStreamError;
use futures_util::Stream;
#[cfg(test)]
use futures_util::StreamExt;
use reqwest::{Client, Response};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::ContextWindowCache;
use crate::deferred::Native;
use crate::http::{
    RequestTimer, error_body, http_client_builder, send_stream_with_retry, streaming_http_client,
    wait_for_rate_limit,
};
use crate::sse::{
    StreamWatchdog, completion_request_error, content_filter_error, server_events,
    stream_error_kind, stream_timeouts_for_model,
};
use crate::wire_types::ApiCacheControl;
use flashmind_types::message::{ContentPart, Message, Role};
use flashmind_types::model::ReasoningLevel;
use flashmind_types::{
    CompletionRequest, CompletionStream, FinishReason, LlmError, LlmErrorKind, LlmProvider,
    LongPromptPricing, ModelCapabilities, ModelInfo, ModelPricing, NativeCompaction,
    NativeReasoningFormat, ReasoningDetails, StreamEvent, TokenUsage,
};
use metrics;
use ratelimit::Ratelimiter;

const ANTHROPIC_API_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_MODELS_URL: &str = "https://api.anthropic.com/v1/models";
pub(crate) const ANTHROPIC_VERSION: &str = "2023-06-01";
const COMPACTION_BETA: &str = "compact-2026-09-04";

/// Default rate limit for Anthropic (requests per minute).
const DEFAULT_RPM: u32 = 60;

/// Anthropic Messages API provider.
///
/// Direct integration with Claude models using SSE streaming. Supports tool calling,
/// reasoning (extended thinking), and image/document inputs.
///
/// # Example
///
/// ```rust,ignore
/// let provider = AnthropicProvider::new(api_key);
/// ```
pub struct AnthropicProvider {
    client: Client,
    api_url: String,
    models_url: String,
    api_key: String,
    /// Windows of the listed models, for one this crate does not know.
    windows: ContextWindowCache,
    /// Request rate limiter.
    rate_limiter: Arc<Ratelimiter>,
}

impl AnthropicProvider {
    /// Create a new Anthropic provider with the given API key and a default rate limit.
    pub fn new(api_key: String) -> Self {
        Self::with_rate_limit(api_key, DEFAULT_RPM)
    }

    /// Create a new Anthropic provider with a custom rate limit (requests per minute).
    pub fn with_rate_limit(api_key: String, rpm: u32) -> Self {
        Self::with_rate_limiter(api_key, crate::http::create_rate_limiter(rpm))
    }

    /// Create a new Anthropic provider with a pre-built rate limiter.
    pub fn with_rate_limiter(api_key: String, rate_limiter: Arc<Ratelimiter>) -> Self {
        let client = http_client_builder()
            .connect_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(120))
            .build()
            .expect("Failed to build HTTP client");
        Self {
            client,
            api_url: ANTHROPIC_API_URL.into(),
            models_url: ANTHROPIC_MODELS_URL.into(),
            api_key,
            windows: ContextWindowCache::new(),
            rate_limiter,
        }
    }
}

// Anthropic API types

/// Request body for the Anthropic Messages API.
///
/// Serialised as the JSON body of `POST /v1/messages`.
/// See <https://docs.anthropic.com/en/api/messages-examples> for examples.
#[derive(Serialize)]
struct AnthropicRequest {
    /// Model identifier (e.g. `"claude-sonnet-4-20250514"`).
    model: String,
    /// Maximum output tokens — required by Anthropic (we use context window as default).
    max_tokens: u32,
    /// System prompt (top-level in Anthropic API, not a message), with a
    /// one-hour breakpoint so later conversations can read tools and system
    /// from the cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<[AnthropicSystemBlock; 1]>,
    /// Message history.
    messages: Vec<AnthropicMessage>,
    stream: bool,
    /// Fallback automatic cache breakpoint when no message block can carry
    /// an explicit rolling breakpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<ApiCacheControl>,
    /// Tool definitions (Anthropic format).
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicTool>>,
    /// Extended thinking configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<AnthropicThinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<AnthropicOutputConfig>,
    /// Temperature for sampling.
    #[serde(
        skip_serializing_if = "Option::is_none",
        with = "rust_decimal::serde::float_option"
    )]
    temperature: Option<Decimal>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        with = "rust_decimal::serde::float_option"
    )]
    top_p: Option<Decimal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<AnthropicMetadata>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename = "text")]
struct AnthropicSystemBlock {
    text: String,
    cache_control: ApiCacheControl,
}

#[derive(Serialize)]
struct AnthropicMetadata {
    user_id: String,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicThinking {
    Enabled { budget_tokens: u32 },
    Adaptive,
}

#[derive(Serialize)]
struct AnthropicOutputConfig {
    effort: AnthropicEffort,
}

/// Effort values accepted by `output_config.effort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum AnthropicEffort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl AnthropicEffort {
    /// Map a level onto what the model accepts. Claude has no `minimal`, and
    /// the 4.6 generation has no `xhigh`.
    fn for_model(level: ReasoningLevel, generation: ClaudeGeneration) -> Option<Self> {
        match level {
            ReasoningLevel::Off => None,
            ReasoningLevel::Minimal | ReasoningLevel::Low => Some(Self::Low),
            ReasoningLevel::Medium => Some(Self::Medium),
            ReasoningLevel::High => Some(Self::High),
            ReasoningLevel::XHigh if generation.supports_xhigh() => Some(Self::XHigh),
            ReasoningLevel::XHigh => Some(Self::High),
            ReasoningLevel::Max => Some(Self::Max),
        }
    }
}

/// Which thinking controls a Claude model accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClaudeGeneration {
    /// Before 4.6, or not a Claude model: manual `budget_tokens` thinking.
    Manual,
    /// Opus 4.6 and Sonnet 4.6: adaptive thinking, effort without `xhigh`.
    Adaptive46,
    /// Opus 4.7 and later: adaptive thinking with every effort level.
    Adaptive,
}

impl ClaudeGeneration {
    fn of(model: &str) -> Self {
        // OpenRouter slugs look like `~anthropic/claude-opus-5.5`.
        let model = model.trim_start_matches('~');
        let model = model.strip_prefix("anthropic/").unwrap_or(model);
        let Some(model) = model.strip_prefix("claude-") else {
            return Self::Manual;
        };
        if model.starts_with("fable-") || model.starts_with("mythos-") {
            return Self::Adaptive;
        }
        let Some(version) = ["opus-", "sonnet-", "haiku-"]
            .iter()
            .find_map(|family| model.strip_prefix(family))
        else {
            return Self::Manual;
        };
        let mut components = version.split(['-', '.']);
        let Some(major) = components
            .next()
            .and_then(|value| value.parse::<u32>().ok())
        else {
            return Self::Manual;
        };
        let minor = components
            .next()
            .filter(|value| value.len() <= 2)
            .and_then(|value| value.parse::<u32>().ok())
            .unwrap_or(0);
        match (major, minor) {
            (4, 6) => Self::Adaptive46,
            (major, minor) if major > 4 || (major == 4 && minor > 6) => Self::Adaptive,
            _ => Self::Manual,
        }
    }

    fn is_adaptive(self) -> bool {
        self != Self::Manual
    }

    fn supports_xhigh(self) -> bool {
        self == Self::Adaptive
    }
}

#[derive(Serialize)]
struct AnthropicMessage {
    role: &'static str,
    content: AnthropicContent,
}

#[derive(Serialize)]
#[serde(untagged)]
enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicBlock>),
    NativeBlocks(Vec<Value>),
}

#[derive(Serialize)]
struct AnthropicBlock {
    #[serde(flatten)]
    kind: BlockKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<ApiCacheControl>,
}

impl AnthropicContent {
    /// Blocks without cache breakpoints.
    fn blocks(kinds: Vec<BlockKind>) -> Self {
        let block = |kind| AnthropicBlock {
            kind,
            cache_control: None,
        };
        Self::Blocks(kinds.into_iter().map(block).collect())
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BlockKind {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        content: AnthropicToolResultContent,
    },
    Image {
        source: AnthropicImageSource,
    },
    Document {
        source: AnthropicDocumentSource,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
enum AnthropicToolResultContent {
    Text(String),
    /// Tools a tool search loaded. The API expands each reference into the
    /// tool's definition.
    References(Vec<AnthropicToolReference>),
}

#[derive(Serialize)]
#[serde(tag = "type", rename = "tool_reference")]
struct AnthropicToolReference {
    tool_name: String,
}

#[derive(Serialize)]
struct AnthropicImageSource {
    #[serde(rename = "type")]
    source_type: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    media_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<String>,
}

#[derive(Serialize)]
struct AnthropicDocumentSource {
    #[serde(rename = "type")]
    source_type: String,
    media_type: String,
    data: String,
}

#[derive(Serialize)]
struct AnthropicTool {
    name: String,
    description: String,
    input_schema: serde_json::Value,
    /// Keeps the tool out of context until a `tool_reference` loads it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    defer_loading: bool,
}

// SSE Event types
#[derive(Deserialize)]
struct ContentBlockStart {
    index: usize,
    content_block: Map<String, Value>,
}

#[derive(Deserialize)]
struct ContentBlockDelta {
    index: usize,
    delta: DeltaBlock,
}

#[derive(Deserialize)]
struct DeltaBlock {
    #[serde(rename = "type")]
    delta_type: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thinking: Option<String>,
    #[serde(default)]
    partial_json: Option<String>,
    #[serde(default)]
    signature: Option<String>,
    #[serde(default)]
    citation: Option<Value>,
}

#[derive(Deserialize)]
struct MessageDelta {
    delta: MessageDeltaInner,
    usage: Option<DeltaUsage>,
}

#[derive(Deserialize)]
struct MessageDeltaInner {
    stop_reason: Option<String>,
}

#[derive(Deserialize)]
struct DeltaUsage {
    #[serde(default, deserialize_with = "crate::wire_types::optional_usd")]
    cost: Option<rust_decimal::Decimal>,
    output_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct MessageStart {
    message: MessageStartInner,
}

#[derive(Deserialize)]
struct MessageStartInner {
    model: Option<String>,
    usage: Option<MessageUsage>,
}

#[derive(Deserialize)]
struct MessageUsage {
    #[serde(default, deserialize_with = "crate::wire_types::optional_usd")]
    cost: Option<rust_decimal::Decimal>,
    input_tokens: Option<u32>,
    #[allow(dead_code)]
    output_tokens: Option<u32>,
    #[serde(default)]
    cache_read_input_tokens: Option<u32>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u32>,
    cache_creation: Option<CacheCreation>,
}

/// `cache_creation_input_tokens` by cache lifetime.
#[derive(Deserialize)]
struct CacheCreation {
    #[serde(default)]
    ephemeral_1h_input_tokens: u32,
}

/// Tool results that loaded tools of `deferred` carry `tool_reference` blocks;
/// the others keep their text.
fn convert_messages(
    messages: &[Message],
    deferred: &[flashmind_types::ToolDefinition],
) -> (Option<String>, Vec<AnthropicMessage>) {
    let mut system = None;
    let mut api_messages = Vec::new();

    for msg in messages {
        match msg.role {
            Role::System => {
                system = Some(msg.content.clone());
            }
            Role::Assistant => {
                let content = if let Some(blocks) = msg
                    .reasoning_details
                    .native_items(NativeReasoningFormat::Anthropic)
                {
                    AnthropicContent::NativeBlocks(blocks.to_vec())
                } else if let Some(ref tool_calls) = msg.tool_calls {
                    let mut blocks = Vec::with_capacity(tool_calls.len() + 1);
                    if !msg.content.is_empty() {
                        blocks.push(BlockKind::Text {
                            text: msg.content.clone(),
                        });
                    }
                    blocks.extend(tool_calls.iter().map(|tc| BlockKind::ToolUse {
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        input: tc.arguments.clone(),
                    }));
                    AnthropicContent::blocks(blocks)
                } else {
                    AnthropicContent::Text(msg.content.clone())
                };
                api_messages.push(AnthropicMessage {
                    role: "assistant",
                    content,
                });
            }
            Role::Tool => {
                let references: Vec<AnthropicToolReference> =
                    crate::deferred::references(msg, deferred)
                        .into_iter()
                        .map(|tool| AnthropicToolReference {
                            tool_name: tool.name.clone(),
                        })
                        .collect();
                // The API documents `tool_reference` blocks alone in a tool
                // result, so the text meant for other providers is left out.
                let content = if !references.is_empty() {
                    AnthropicToolResultContent::References(references)
                } else {
                    AnthropicToolResultContent::Text(msg.content.clone())
                };
                // Tool results go as user messages in Anthropic format
                api_messages.push(AnthropicMessage {
                    role: "user",
                    content: AnthropicContent::blocks(vec![BlockKind::ToolResult {
                        tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                        content,
                    }]),
                });
            }
            Role::Developer => {
                let content = format!("<system>\n{}\n</system>", msg.content);
                api_messages.push(AnthropicMessage {
                    role: "user",
                    content: AnthropicContent::Text(content),
                });
            }
            Role::User => {
                let content = if let Some(ref parts) = msg.parts {
                    let mut blocks = Vec::with_capacity(parts.len() + 1);
                    if !msg.content.is_empty() {
                        blocks.push(BlockKind::Text {
                            text: msg.content.clone(),
                        });
                    }
                    blocks.extend(parts.iter().map(|p| match p {
                        ContentPart::Text { text } => BlockKind::Text { text: text.clone() },
                        ContentPart::Image { media_type, data } => BlockKind::Image {
                            source: AnthropicImageSource {
                                source_type: "base64".into(),
                                media_type: media_type.clone(),
                                data: Some(data.clone()),
                                url: None,
                            },
                        },
                        ContentPart::ImageUrl { url } => BlockKind::Image {
                            source: AnthropicImageSource {
                                source_type: "url".into(),
                                media_type: String::new(),
                                data: None,
                                url: Some(url.clone()),
                            },
                        },
                        ContentPart::Document {
                            media_type, data, ..
                        } => BlockKind::Document {
                            source: AnthropicDocumentSource {
                                source_type: "base64".into(),
                                media_type: media_type.clone(),
                                data: data.clone(),
                            },
                        },
                        ContentPart::Video { .. }
                        | ContentPart::VideoUrl { .. }
                        | ContentPart::Audio { .. } => BlockKind::Text {
                            text: p.placeholder().unwrap_or_default(),
                        },
                        ContentPart::ToolReference { tool_name } => BlockKind::Text {
                            text: format!("[Loaded tool: {tool_name}]"),
                        },
                    }));
                    AnthropicContent::blocks(blocks)
                } else {
                    AnthropicContent::Text(msg.content.clone())
                };
                api_messages.push(AnthropicMessage {
                    role: "user",
                    content,
                });
            }
        }
    }

    (system, api_messages)
}

/// With `deferred` set, tools marked deferred get `defer_loading`.
fn convert_tools<'a>(
    tools: impl IntoIterator<Item = &'a flashmind_types::ToolDefinition>,
    deferred: bool,
) -> Option<Vec<AnthropicTool>> {
    let converted: Vec<AnthropicTool> = tools
        .into_iter()
        .map(|t| AnthropicTool {
            name: t.name.clone(),
            description: t.description.clone(),
            input_schema: t.parameters.clone(),
            defer_loading: deferred && t.deferred,
        })
        .collect();
    if converted.is_empty() {
        return None;
    }
    Some(converted)
}

/// Ends a cached prefix at the last cacheable block of `message`.
fn mark_message(message: &mut AnthropicMessage, control: ApiCacheControl) -> bool {
    match &mut message.content {
        AnthropicContent::Text(text) if text.is_empty() => false,
        AnthropicContent::Text(text) => {
            let text = std::mem::take(text);
            message.content = AnthropicContent::Blocks(vec![AnthropicBlock {
                kind: BlockKind::Text { text },
                cache_control: Some(control),
            }]);
            true
        }
        AnthropicContent::Blocks(blocks) => {
            let last = blocks
                .iter_mut()
                .rev()
                .find(|block| !matches!(&block.kind, BlockKind::Text { text } if text.is_empty()));
            if let Some(block) = last {
                block.cache_control = Some(control);
                true
            } else {
                false
            }
        }
        AnthropicContent::NativeBlocks(_) => false,
    }
}

/// Puts a five-minute breakpoint on the last user message before the newest
/// message. The previous request ended at or after it, so a turn whose tool
/// results outrun the rolling breakpoint's 20-block lookback still reads
/// everything up to the turn's start.
fn mark_turn_start(source: &[Message], messages: &mut [AnthropicMessage]) {
    let roles: Vec<Role> = source
        .iter()
        .map(|message| message.role)
        .filter(|role| *role != Role::System)
        .collect();
    let Some(last) = roles.len().checked_sub(1) else {
        return;
    };
    let Some(index) = roles[..last].iter().rposition(|role| *role == Role::User) else {
        return;
    };
    if let Some(message) = messages.get_mut(index) {
        mark_message(message, ApiCacheControl::EPHEMERAL);
    }
}

/// Puts an explicit rolling five-minute breakpoint on the last cacheable
/// message. OpenRouter's Amazon Bedrock adapter ignores top-level
/// `cache_control` whenever any explicit breakpoint (such as the one-hour
/// system block) is present, so the rolling tail must be explicit too.
fn mark_tail(messages: &mut [AnthropicMessage]) -> bool {
    messages
        .iter_mut()
        .rev()
        .any(|message| mark_message(message, ApiCacheControl::EPHEMERAL))
}

/// Whether Claude itself keeps this request's deferred tools out of context.
pub(crate) fn defers_natively(request: &CompletionRequest) -> bool {
    Native::of(request.model.capability_name()) == Some(Native::ToolReference)
        && crate::deferred::can_hide(&request.tools)
}

/// Whether the history holds a compaction block, which needs the beta to replay.
fn has_compaction(request: &CompletionRequest) -> bool {
    request.messages.iter().any(|message| {
        message
            .reasoning_details
            .native_items(NativeReasoningFormat::Anthropic)
            .is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|block| block.get("type").and_then(Value::as_str) == Some("compaction"))
            })
    })
}

fn build_api_request(request: &CompletionRequest) -> AnthropicRequest {
    let deferred = defers_natively(request);
    let loadable = if deferred {
        request.tools.as_slice()
    } else {
        &[]
    };
    let (system, mut messages) = convert_messages(&request.messages, loadable);
    mark_turn_start(&request.messages, &mut messages);
    let marked_tail = mark_tail(&mut messages);
    let tools = if deferred {
        convert_tools(&request.tools, true)
    } else {
        convert_tools(
            crate::deferred::visible(&request.messages, &request.tools),
            false,
        )
    };

    let generation = ClaudeGeneration::of(request.model.capability_name());
    let adaptive = generation.is_adaptive();
    let mut thinking = match request.reasoning {
        ReasoningLevel::Off => None,
        _ if adaptive => Some(AnthropicThinking::Adaptive),
        ReasoningLevel::Minimal => Some(AnthropicThinking::Enabled {
            budget_tokens: 1024,
        }),
        ReasoningLevel::Low => Some(AnthropicThinking::Enabled {
            budget_tokens: 4000,
        }),
        ReasoningLevel::Medium => Some(AnthropicThinking::Enabled {
            budget_tokens: 16000,
        }),
        ReasoningLevel::High | ReasoningLevel::XHigh | ReasoningLevel::Max => {
            Some(AnthropicThinking::Enabled {
                budget_tokens: 64000,
            })
        }
    };
    let output_config = adaptive
        .then(|| AnthropicEffort::for_model(request.reasoning, generation))
        .flatten()
        .map(|effort| AnthropicOutputConfig { effort });

    let max_tokens = request.max_tokens.unwrap_or(match &thinking {
        None => 4096,
        Some(AnthropicThinking::Enabled { budget_tokens }) if *budget_tokens >= 16000 => {
            claude_model(request.model.capability_name())
                .map_or(MAX_OUTPUT_TOKENS, |model| model.max_output)
        }
        Some(_) => 16000,
    });
    // The API needs the budget below the limit, and the reply needs the rest.
    if let Some(AnthropicThinking::Enabled { budget_tokens }) = &mut thinking {
        let largest = max_tokens / 5 * 4;
        *budget_tokens = largest.min(*budget_tokens);
        if largest < MIN_THINKING_TOKENS {
            thinking = None;
        }
    }
    let system = system.filter(|text| !text.is_empty()).map(|text| {
        [AnthropicSystemBlock {
            text,
            cache_control: ApiCacheControl::ONE_HOUR,
        }]
    });
    let cache_control = (!marked_tail && system.is_none()).then_some(ApiCacheControl::EPHEMERAL);

    AnthropicRequest {
        model: request.model.name().to_string(),
        max_tokens,
        system,
        messages,
        stream: true,
        cache_control,
        tools,
        thinking,
        output_config,
        temperature: request.sampling.temperature,
        top_p: request.sampling.top_p,
        top_k: request.sampling.top_k,
        metadata: request.user.as_ref().map(|id| AnthropicMetadata {
            user_id: id.clone(),
        }),
    }
}

/// Beta that OpenRouter's Messages endpoint accepts for compaction blocks.
pub(crate) const OPENROUTER_COMPACTION_BETA: &str = "compact-2026-01-12";
/// The smallest input that Anthropic's `compact_20260112` edit will compact.
pub(crate) const MIN_COMPACTION_TRIGGER_TOKENS: u32 = 50_000;
/// Keeps the edit present for replay without compacting during a normal turn.
const INERT_COMPACTION_TRIGGER_TOKENS: u32 = 10_000_000;
/// The output every Claude since 4.5 can write.
const MAX_OUTPUT_TOKENS: u32 = 64_000;
/// The smallest manual thinking budget the API takes.
const MIN_THINKING_TOKENS: u32 = 1024;
/// Closes a history that ends with an assistant turn before compaction.
const COMPACTION_CHECKPOINT_REQUEST: &str =
    "Save a context checkpoint before my next request. Do not reply.";

/// Build a Messages request for OpenRouter's Anthropic-compatible endpoint.
///
/// Compaction blocks are only accepted while the `compact_20260112` edit is
/// configured, so a request that replays one carries it. With `compaction` set,
/// the edit compacts at the minimum trigger and pauses before generating a reply.
pub(crate) fn openrouter_request(
    request: &CompletionRequest,
    compaction: Option<&str>,
) -> anyhow::Result<Value> {
    let mut api_request = build_api_request(request);
    api_request.model = request.model.capability_name().to_owned();
    if compaction.is_some() {
        // Thinking would require signed blocks that Chat Completions history lacks.
        api_request.thinking = None;
        api_request.output_config = None;
        api_request.stream = false;
    } else if defers_natively(request) {
        // These turns would otherwise go to Chat Completions, which allows the
        // model's whole output.
        api_request.max_tokens = request.max_tokens.unwrap_or(MAX_OUTPUT_TOKENS);
    }
    if compaction.is_some()
        && api_request
            .messages
            .last()
            .is_some_and(|message| message.role == "assistant")
    {
        // Current models reject prefill; compaction pauses before any reply.
        api_request.messages.push(AnthropicMessage {
            role: "user",
            content: AnthropicContent::Text(COMPACTION_CHECKPOINT_REQUEST.into()),
        });
    }
    let mut body = serde_json::to_value(api_request)?;
    let edit = match compaction {
        None if !has_compaction(request) => return Ok(body),
        Some(instructions) => serde_json::json!({
            "type": "compact_20260112",
            "trigger": {"type": "input_tokens", "value": MIN_COMPACTION_TRIGGER_TOKENS},
            "pause_after_compaction": true,
            "instructions": instructions,
        }),
        None => serde_json::json!({
            "type": "compact_20260112",
            "trigger": {"type": "input_tokens", "value": INERT_COMPACTION_TRIGGER_TOKENS},
        }),
    };
    body["context_management"] = serde_json::json!({"edits": [edit]});
    Ok(body)
}

/// Read an OpenRouter compaction, whose summary block carries no signature.
pub(crate) fn parse_openrouter_compaction(body: Value) -> anyhow::Result<Option<NativeCompaction>> {
    parse_compaction_block(body, false)
}

/// Stream a Messages response from any Anthropic-compatible endpoint.
pub(crate) fn stream_messages(
    response: Response,
    start_timeout: Duration,
    idle_timeout: Duration,
) -> CompletionStream {
    Box::pin(process_sse_stream(
        response,
        RequestTimer::start(),
        start_timeout,
        idle_timeout,
    ))
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    async fn compact(
        &self,
        mut request: CompletionRequest,
        instructions: &str,
    ) -> anyhow::Result<Option<NativeCompaction>> {
        let max_tokens = request.max_tokens.take();
        let mut api_request = build_api_request(&request);
        // Another thinking budget than in a normal turn would miss the cache,
        // so manual thinking keeps the limit that fits it.
        if !matches!(
            api_request.thinking,
            Some(AnthropicThinking::Enabled { .. })
        ) && let Some(max_tokens) = max_tokens
        {
            api_request.max_tokens = max_tokens;
        }
        let mut body = serde_json::to_value(api_request)?;
        body["stream"] = Value::Bool(false);
        body["compaction"] = serde_json::json!({"type":"summarize","instructions":instructions});
        tracing::debug!(model = %request.model, messages = request.messages.len(), "Requesting native Anthropic compaction");
        let (compaction_timeout, _) = stream_timeouts_for_model(&request.model, None, None);
        wait_for_rate_limit(&self.rate_limiter).await;
        let response = streaming_http_client()
            .post(&self.api_url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("anthropic-beta", COMPACTION_BETA)
            .timeout(compaction_timeout)
            .json(&body)
            .send()
            .await?;
        let status = response.status();
        if matches!(status.as_u16(), 400 | 404 | 405 | 422 | 501) {
            tracing::warn!(model = %request.model, status = status.as_u16(), "Native Anthropic compaction unavailable; using local summarization");
            return Ok(None);
        }
        let body: Value = response.error_for_status()?.json().await?;
        parse_compaction(body)
    }

    async fn context_window(&self, model: &flashmind_types::Model) -> Option<u32> {
        let name = model.capability_name();

        if let Some(known) = claude_model(name) {
            return Some(known.context_window);
        }

        // A model newer than this crate: the API knows its window.
        if self.windows.get(name).is_none() {
            self.list_models().await;
        }

        self.windows.get(name).or(Some(UNKNOWN_CONTEXT_WINDOW))
    }

    async fn capabilities(&self, _model: &flashmind_types::Model) -> ModelCapabilities {
        ModelCapabilities {
            audio: false,
            ..ModelCapabilities::all()
        }
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        let client = streaming_http_client();
        let (start_timeout, idle_timeout) = stream_timeouts_for_model(&request.model, None, None);
        let api_key = self.api_key.clone();
        let rate_limiter = self.rate_limiter.clone();
        let provider_str = self.provider().to_string();
        let api_url = self.api_url.clone();
        let has_compaction = has_compaction(&request);

        Box::pin(stream! {
            let timer = RequestTimer::start();
            metrics::counter!("llm.requests.started").increment(1);
            let api_request = build_api_request(&request);

            tracing::debug!(model = %request.model, "Sending Anthropic completion request");

            // Wait for rate limiter before sending
            wait_for_rate_limit(&rate_limiter).await;

            let response = match send_stream_with_retry(|| {
                let request = client
                    .post(&api_url)
                    .header("x-api-key", &api_key)
                    .header("anthropic-version", ANTHROPIC_VERSION)
                    .header("content-type", "application/json")
                    .json(&api_request);
                if has_compaction { request.header("anthropic-beta", COMPACTION_BETA) } else { request }
            })
            .await
            {
                Ok(r) => r,
                Err(e) => {
                    timer.failed();
                    yield Err(completion_request_error(&provider_str, e));
                    return;
                }
            };

            if !response.status().is_success() {
                let status = response.status();
                let body = match error_body(response, idle_timeout).await {
                    Ok(body) => body,
                    Err(error) => {
                        timer.failed();
                        yield Err(error.into());
                        return;
                    }
                };
                let msg = format!(
                    "{} error: Anthropic API error {}: {}",
                    provider_str, status, body
                );
                yield Err(LlmError::classify(msg).into());
                timer.failed();
                return;
            }

            for await event in process_sse_stream(response, timer, start_timeout, idle_timeout) {
                yield event;
            }
        })
    }

    fn name(&self) -> &str {
        "anthropic"
    }

    fn provider(&self) -> flashmind_types::Provider {
        flashmind_types::Provider::Anthropic
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        #[derive(Deserialize)]
        struct ListResponse {
            data: Vec<AnthropicModelEntry>,
        }

        let mut url = reqwest::Url::parse(&self.models_url).ok()?;
        url.query_pairs_mut().append_pair("limit", "100");

        let resp = self
            .client
            .get(url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .send()
            .await
            .ok()?;

        if !resp.status().is_success() {
            return None;
        }

        let list: ListResponse = resp.json().await.ok()?;

        let models: Vec<ModelInfo> = list
            .data
            .into_iter()
            .filter(|e| e._type == "model")
            .map(AnthropicModelEntry::into_info)
            .collect();

        for model in &models {
            if let Some(window) = model.context_length {
                self.windows.set(&model.id, window);
            }
        }

        Some(models)
    }
}

/// A model as `GET /v1/models` lists it.
#[derive(Deserialize)]
struct AnthropicModelEntry {
    id: String,
    display_name: String,
    #[serde(default)]
    created_at: Option<DateTime<Utc>>,
    #[serde(rename = "type")]
    _type: String,
    #[serde(default)]
    max_input_tokens: Option<u32>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    capabilities: Option<ApiCapabilities>,
}

#[derive(Deserialize)]
struct ApiCapabilities {
    #[serde(default)]
    thinking: Option<ApiCapability>,
}

#[derive(Deserialize)]
struct ApiCapability {
    supported: bool,
}

impl AnthropicModelEntry {
    /// The API's own limits and capabilities come first, then the known ones.
    fn into_info(self) -> ModelInfo {
        let known = claude_model(&self.id);
        let capabilities = ModelCapabilities {
            tool_calling: true,
            images: true,
            documents: true,
            reasoning: self
                .capabilities
                .and_then(|capabilities| capabilities.thinking)
                .map_or(
                    known.is_some() || ClaudeGeneration::of(&self.id).is_adaptive(),
                    |thinking| thinking.supported,
                ),
            ..Default::default()
        };
        ModelInfo {
            video: Default::default(),
            image: Default::default(),
            name: Some(self.display_name),
            created_at: self.created_at,
            context_length: self
                .max_input_tokens
                .or(known.as_ref().map(|model| model.context_window))
                .or(Some(UNKNOWN_CONTEXT_WINDOW)),
            max_completion_tokens: self
                .max_tokens
                .or(known.as_ref().map(|model| model.max_output)),
            capabilities,
            categories: capabilities.categories(),
            pricing: anthropic_pricing(&self.id),
            id: self.id,
        }
    }
}

/// The smallest window of any Claude model, for one that is not listed.
const UNKNOWN_CONTEXT_WINDOW: u32 = 200_000;

/// Published limits and prices of a Claude model. Prices are US cents per
/// million tokens.
struct ClaudeModel {
    context_window: u32,
    max_output: u32,
    input: u32,
    output: u32,
    cache_read: u32,
    long_prompt: Option<LongPromptPricing>,
}

/// Limits and prices from
/// <https://platform.claude.com/docs/en/about-claude/pricing> and
/// <https://platform.claude.com/docs/en/models/overview>, read 2026-12-29.
/// Only exact IDs match, with or without a date, so that a new model has no
/// price instead of the price of another one.
fn claude_model(id: &str) -> Option<ClaudeModel> {
    let id = match id.rsplit_once('-') {
        Some((name, date)) if date.len() == 8 && date.parse::<u32>().is_ok() => name,
        _ => id,
    };
    let current = |input, output, cache_read| ClaudeModel {
        context_window: 1_000_000,
        max_output: 128_000,
        input,
        output,
        cache_read,
        long_prompt: None,
    };
    let older = |max_output, input, output, cache_read| ClaudeModel {
        context_window: 200_000,
        max_output,
        input,
        output,
        cache_read,
        long_prompt: None,
    };
    Some(match id {
        "claude-fable-5-2" | "claude-mythos-5-2" => current(800, 4000, 20),
        "claude-fable-5-1" | "claude-mythos-5-1" => current(1000, 5000, 25),
        "claude-fable-5" | "claude-mythos-5" => current(1000, 5000, 100),
        "claude-opus-5-6" | "claude-opus-5-5" => current(400, 2000, 20),
        "claude-opus-5" | "claude-opus-4-8" | "claude-opus-4-7" | "claude-opus-4-6" => {
            current(500, 2500, 50)
        }
        "claude-opus-4-5" => older(64_000, 500, 2500, 50),
        "claude-opus-4-1" | "claude-opus-4" => older(32_000, 1500, 7500, 150),
        "claude-sonnet-5-6" | "claude-sonnet-5-5" => current(200, 1000, 10),
        "claude-sonnet-5" => current(200, 1000, 20),
        "claude-sonnet-4-6" => current(300, 1500, 30),
        "claude-sonnet-4-5" | "claude-sonnet-4" => older(64_000, 300, 1500, 30),
        "claude-haiku-5-5" => ClaudeModel {
            long_prompt: Some(LongPromptPricing {
                max_normal_tokens: 100_000,
                multiplier: Decimal::from(5),
            }),
            ..current(10, 50, 1)
        },
        "claude-haiku-4-5" => older(64_000, 100, 500, 10),
        _ => return None,
    })
}

fn anthropic_pricing(model_id: &str) -> ModelPricing {
    let Some(model) = claude_model(model_id) else {
        return ModelPricing::default();
    };
    // Cents per million tokens to dollars per token.
    let per_token = |cents: u32| Decimal::new(i64::from(cents), 8);
    ModelPricing {
        prompt: Some(per_token(model.input)),
        completion: Some(per_token(model.output)),
        cache_read: Some(per_token(model.cache_read)),
        cache_write: Some(per_token(model.input) * Decimal::new(125, 2)),
        cache_write_1h: Some(per_token(model.input) * Decimal::TWO),
        long_prompt: model.long_prompt,
        ..ModelPricing::default()
    }
}

fn parse_compaction(body: Value) -> anyhow::Result<Option<NativeCompaction>> {
    parse_compaction_block(body, true)
}

fn parse_compaction_block(
    body: Value,
    require_signature: bool,
) -> anyhow::Result<Option<NativeCompaction>> {
    if body.get("stop_reason").and_then(Value::as_str) != Some("compaction") {
        return Ok(None);
    }
    let blocks = body
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("Native Anthropic compaction returned no content"))?;
    anyhow::ensure!(
        blocks.len() == 1 && blocks[0].get("type").and_then(Value::as_str) == Some("compaction"),
        "Native Anthropic compaction returned an invalid checkpoint"
    );
    let block = &blocks[0];
    let summary = block
        .get("content")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| anyhow::anyhow!("Native Anthropic compaction returned an empty summary"))?;
    anyhow::ensure!(
        !require_signature
            || block
                .get("signature")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty()),
        "Native Anthropic compaction returned no signature"
    );
    let add = |total: u32, count: u32| {
        total
            .checked_add(count)
            .ok_or_else(|| anyhow::anyhow!("Compaction token count overflow"))
    };
    let mut usage = TokenUsage {
        billed_usd: body
            .pointer("/usage/cost")
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .flatten(),
        response_model: body.get("model").and_then(Value::as_str).map(str::to_owned),
        ..TokenUsage::default()
    };
    let rows = body
        .pointer("/usage/iterations")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| body.get("usage").cloned().into_iter().collect());
    for row in rows {
        let count = |key: &str| -> anyhow::Result<u32> {
            Ok(u32::try_from(
                row.get(key).and_then(Value::as_u64).unwrap_or(0),
            )?)
        };
        let read = count("cache_read_input_tokens")?;
        let written = count("cache_creation_input_tokens")?;
        usage.prompt_tokens = [count("input_tokens")?, read, written]
            .into_iter()
            .try_fold(usage.prompt_tokens, add)?;
        usage.completion_tokens = add(usage.completion_tokens, count("output_tokens")?)?;
        usage.cache_read_tokens = add(usage.cache_read_tokens, read)?;
        usage.cache_creation_tokens = add(usage.cache_creation_tokens, written)?;
        let written_1h = row
            .pointer("/cache_creation/ephemeral_1h_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        usage.cache_creation_1h_tokens =
            add(usage.cache_creation_1h_tokens, u32::try_from(written_1h)?)?;
    }
    usage.total_tokens = add(usage.prompt_tokens, usage.completion_tokens)?;
    Ok(Some(NativeCompaction {
        context: ReasoningDetails::native(NativeReasoningFormat::Anthropic, blocks.clone()),
        summary: summary.to_owned(),
        usage,
    }))
}

fn process_sse_stream(
    response: Response,
    timer: RequestTimer,
    start_timeout: Duration,
    idle_timeout: Duration,
) -> impl Stream<Item = anyhow::Result<StreamEvent>> {
    let events = stream! {
        let stream = server_events(response.bytes_stream());
        futures_util::pin_mut!(stream);
        let mut watchdog = StreamWatchdog::new(start_timeout, idle_timeout);
        let mut finish_reason = FinishReason::Stop;
        let mut got_stop = false;
        let mut transport_error = None;
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u32;
        let mut cache_read_tokens = 0u32;
        let mut cache_creation_tokens = 0u32;
        let mut cache_creation_1h_tokens = 0u32;
        let mut billed_usd = None;
        let mut response_model = None;
        let mut blocks = BTreeMap::<usize, Map<String, Value>>::new();
        let mut tool_inputs = HashMap::<usize, String>::new();
        let mut open_blocks = HashSet::new();
        let mut native_complete = true;

        loop {
            let event = match watchdog.next(&mut stream).await {
                Ok(Some(event)) => event,
                Ok(None) => break,
                Err(error) => {
                    tracing::warn!(
                        waiting_for_output = !watchdog.answer_started(),
                        elapsed_ms = timer.elapsed().as_millis(),
                        timeout_secs = watchdog.current_timeout().as_secs_f64(),
                        "Anthropic SSE stream timed out"
                    );
                    yield Err(error.into());
                    return;
                }
            };
            let event = match event {
                Ok(e) => e,
                Err(e) => {
                    tracing::warn!(kind = stream_error_kind(&e), elapsed_ms = timer.elapsed().as_millis(), "Anthropic SSE error");
                    if let EventStreamError::Transport(error) = e {
                        transport_error = Some(anyhow::Error::new(error));
                        break;
                    }
                    continue;
                }
            };

            let event_type = event.event.as_str();
            let data = event.data.as_str();

            match event_type {
                "message_start" => {
                    if let Ok(msg) = serde_json::from_str::<MessageStart>(data)
                        && let Some(usage) = msg.message.usage {
                            cache_read_tokens = usage.cache_read_input_tokens.unwrap_or(0);
                            response_model = msg.message.model;
                            billed_usd = usage.cost;
                            cache_creation_tokens = usage.cache_creation_input_tokens.unwrap_or(0);
                            cache_creation_1h_tokens = usage
                                .cache_creation
                                .map_or(0, |written| written.ephemeral_1h_input_tokens);
                            // Anthropic reports uncached input separately from cache reads and writes.
                            prompt_tokens = usage.input_tokens.unwrap_or(0)
                                + cache_read_tokens + cache_creation_tokens;
                        }
                }
                "content_block_start" => {
                    if let Ok(block) = serde_json::from_str::<ContentBlockStart>(data) {
                        let kind = block.content_block.get("type").and_then(Value::as_str).unwrap_or("");
                        if kind == "thinking" || kind == "redacted_thinking" {
                            watchdog.record_reasoning();
                        } else if !kind.is_empty() {
                            watchdog.record_answer();
                        }
                        if kind == "tool_use" {
                            yield Ok(StreamEvent::ToolCallStart {
                                index: block.index,
                                id: block.content_block.get("id").and_then(Value::as_str).unwrap_or_default().to_owned(),
                                name: block.content_block.get("name").and_then(Value::as_str).unwrap_or_default().to_owned(),
                            });
                        }
                        if let Some(text) = block.content_block.get(if kind == "thinking" {"thinking"} else {"text"}).and_then(Value::as_str).filter(|text| !text.is_empty()) {
                            yield Ok(if kind == "thinking" { StreamEvent::ReasoningDelta(text.to_owned()) } else { StreamEvent::ContentDelta(text.to_owned()) });
                        }
                        blocks.insert(block.index, block.content_block);
                        open_blocks.insert(block.index);
                    }
                }
                "content_block_delta" => {
                    if let Ok(delta) = serde_json::from_str::<ContentBlockDelta>(data) {
                        match delta.delta.delta_type.as_str() {
                            "text_delta" => {
                                if let Some(text) = delta.delta.text {
                                    watchdog.record_answer();
                                    append_block_text(&mut blocks, delta.index, "text", &text);
                                    yield Ok(StreamEvent::ContentDelta(text));
                                }
                            }
                            "thinking_delta" => {
                                if let Some(thinking) = delta.delta.thinking {
                                    watchdog.record_reasoning();
                                    append_block_text(&mut blocks, delta.index, "thinking", &thinking);
                                    yield Ok(StreamEvent::ReasoningDelta(thinking));
                                }
                            }
                            "signature_delta" => {
                                if let Some(signature) = delta.delta.signature {
                                    watchdog.record_reasoning();
                                    append_block_text(&mut blocks, delta.index, "signature", &signature);
                                }
                            }
                            "citations_delta" => {
                                if let Some(citation) = delta.delta.citation
                                    && let Some(block) = blocks.get_mut(&delta.index)
                                {
                                    watchdog.record_answer();
                                    let citations = block.entry("citations").or_insert_with(|| Value::Array(Vec::new()));
                                    if let Value::Array(citations) = citations { citations.push(citation); }
                                }
                            }
                            "input_json_delta" => {
                                if let Some(json) = delta.delta.partial_json {
                                    watchdog.record_answer();
                                    tool_inputs.entry(delta.index).or_default().push_str(&json);
                                    yield Ok(StreamEvent::ToolCallDelta {
                                        index: delta.index,
                                        arguments: json,
                                    });
                                }
                            }
                            // Preserve citation and future provider deltas only
                            // when their complete block can be reconstructed.
                            _ => { native_complete = false; }
                        }
                    }
                }
                "content_block_stop" => {
                    if let Ok(event) = serde_json::from_str::<Value>(data)
                        && let Some(index) = event.get("index").and_then(Value::as_u64).and_then(|index| usize::try_from(index).ok())
                    {
                        open_blocks.remove(&index);
                        if let Some(input) = tool_inputs.remove(&index) {
                            match serde_json::from_str::<Value>(&input) {
                                Ok(input) => { if let Some(block) = blocks.get_mut(&index) { block.insert("input".into(), input); } }
                                Err(_) => native_complete = false,
                            }
                        }
                    }
                }
                "message_delta" => {
                    if let Ok(msg) = serde_json::from_str::<MessageDelta>(data) {
                        if let Some(reason) = msg.delta.stop_reason {
                            watchdog.record_answer();
                            finish_reason = match reason.as_str() {
                                "end_turn" | "stop" => FinishReason::Stop,
                                "tool_use" => FinishReason::ToolCalls,
                                "max_tokens" => FinishReason::Length,
                                "refusal" | "content_filter" => FinishReason::ContentFilter,
                                _ => FinishReason::Stop,
                            };
                        }
                        if let Some(usage) = msg.usage {
                            billed_usd = usage.cost.or(billed_usd);
                            completion_tokens = usage.output_tokens.unwrap_or(0);
                        }
                    }
                }
                "message_stop" => {
                    watchdog.record_answer();
                    got_stop = true;
                    break;
                }
                _ => {}
            }
        }

        if prompt_tokens > 0 || completion_tokens > 0 || billed_usd.is_some() {
            metrics::histogram!("llm.tokens.prompt").record(prompt_tokens as f64);
            metrics::histogram!("llm.tokens.completion").record(completion_tokens as f64);
            metrics::histogram!("llm.tokens.total").record((prompt_tokens + completion_tokens) as f64);
            yield Ok(StreamEvent::Usage(TokenUsage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                cache_read_tokens,
                cache_creation_tokens,
                cache_creation_1h_tokens,
                billed_usd,
                response_model,
                provider: None,
                // Anthropic counts thinking in output_tokens without a breakdown.
                reasoning_tokens: 0,
            }));
        }

        if !got_stop {
            timer.failed();
            let error = LlmError::new(
                LlmErrorKind::StreamError,
                "Anthropic stream ended before message_stop",
            );
            yield Err(match transport_error {
                Some(source) => source.context(error),
                None => error.into(),
            });
            return;
        }

        metrics::counter!("llm.finish_reason", "reason" => finish_reason.to_string()).increment(1);
        timer.completed();

        if let Some(error) = content_filter_error(finish_reason) {
            yield Err(error.into());
            return;
        }
        if native_complete && tool_inputs.is_empty() && open_blocks.is_empty()
            && blocks.values().all(|block| block.get("type").and_then(Value::as_str) != Some("thinking")
                || block.get("signature").and_then(Value::as_str).is_some_and(|signature| !signature.is_empty()))
            && blocks.values().any(|block| matches!(block.get("type").and_then(Value::as_str), Some("thinking" | "redacted_thinking")))
        {
            yield Ok(StreamEvent::ReasoningDetailsDelta(ReasoningDetails::native(
                NativeReasoningFormat::Anthropic, blocks.into_values().map(Value::Object).collect(),
            )));
        }
        yield Ok(StreamEvent::Finished(finish_reason));
    };
    futures_util::StreamExt::inspect(events, crate::http::renew_on_error)
}

fn append_block_text(
    blocks: &mut BTreeMap<usize, Map<String, Value>>,
    index: usize,
    key: &str,
    text: &str,
) {
    if let Some(block) = blocks.get_mut(&index) {
        let value = block
            .entry(key.to_owned())
            .or_insert_with(|| Value::String(String::new()));
        if let Value::String(value) = value {
            value.push_str(text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{refused_url, serve_one};
    use flashmind_types::ToolDefinition;
    use flashmind_types::message::{ContentPart, ToolCall};

    const CONTENT: &str = "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n";
    const FINISH: &str = "event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":3}}\n\n";

    #[test]
    fn openrouter_slugs_use_the_same_adaptive_thinking_rule() {
        let generation = ClaudeGeneration::of;
        assert_eq!(
            generation("anthropic/claude-opus-5.5"),
            ClaudeGeneration::Adaptive
        );
        assert_eq!(
            generation("~anthropic/claude-sonnet-4.6"),
            ClaudeGeneration::Adaptive46
        );
        assert_eq!(
            generation("anthropic/claude-sonnet-4.5"),
            ClaudeGeneration::Manual
        );
        assert_eq!(
            generation("openai/claude-opus-5.5"),
            ClaudeGeneration::Manual
        );
    }

    #[test]
    fn current_claude_models_use_adaptive_thinking_and_effort() {
        for model in [
            "claude-opus-4-6",
            "claude-opus-4-7",
            "claude-sonnet-4-6",
            "claude-opus-5-5",
            "claude-fable-5-2",
            "claude-mythos-preview",
        ] {
            let xhigh = if model.contains("-4-6") {
                "high"
            } else {
                "xhigh"
            };
            for (level, effort) in [
                (ReasoningLevel::Minimal, "low"),
                (ReasoningLevel::Low, "low"),
                (ReasoningLevel::Medium, "medium"),
                (ReasoningLevel::High, "high"),
                (ReasoningLevel::XHigh, xhigh),
                (ReasoningLevel::Max, "max"),
            ] {
                let mut request = CompletionRequest::new(
                    format!("anthropic:{model}").parse().unwrap(),
                    vec![Message::user("task")],
                );
                request.reasoning = level;
                let body = serde_json::to_value(build_api_request(&request)).unwrap();
                assert_eq!(
                    body["thinking"],
                    serde_json::json!({"type":"adaptive"}),
                    "{model}"
                );
                assert_eq!(body["output_config"]["effort"], effort, "{model} {level}");
            }
        }
    }

    #[test]
    fn manual_thinking_budgets_stay_below_the_output_limit() {
        use ReasoningLevel::{High, Low, Max, Medium, Minimal, XHigh};
        for (model, level, max_tokens, budget, limit) in [
            ("claude-opus-4-5", Minimal, None, Some(1024), 16_000),
            ("claude-opus-4-5", Low, None, Some(4000), 16_000),
            ("claude-opus-4-5", Medium, None, Some(16_000), 64_000),
            (
                "claude-haiku-4-5-20251001",
                High,
                None,
                Some(51_200),
                64_000,
            ),
            ("claude-opus-4-5", XHigh, None, Some(51_200), 64_000),
            ("claude-opus-4-5", Max, None, Some(51_200), 64_000),
            ("claude-opus-4-1-20250805", High, None, Some(25_600), 32_000),
            ("claude-opus-4-5", Medium, Some(4096), Some(3276), 4096),
            ("claude-opus-4-5", Low, Some(1000), None, 1000),
        ] {
            let mut request = CompletionRequest::new(
                format!("anthropic:{model}").parse().unwrap(),
                vec![Message::user("task")],
            );
            request.reasoning = level;
            request.max_tokens = max_tokens;
            let body = serde_json::to_value(build_api_request(&request)).unwrap();
            assert_eq!(
                body["thinking"]["budget_tokens"].as_u64(),
                budget,
                "{model} {level} {max_tokens:?}"
            );
            assert_eq!(body["max_tokens"], limit, "{model} {level} {max_tokens:?}");
            assert!(body.get("output_config").is_none());
        }
    }

    #[tokio::test]
    async fn a_model_new_to_this_crate_gets_its_window_from_the_api() {
        let body = r#"{"data":[{"type":"model","id":"claude-example-9","display_name":"Example","max_input_tokens":500000}]}"#;
        let server = serve_one(200, "application/json", body.into()).await;
        let mut provider = AnthropicProvider::new("example-key".into());
        provider.models_url = format!("{}/v1/models", server.url);
        let model = "anthropic:claude-example-9".parse().unwrap();

        assert_eq!(provider.context_window(&model).await, Some(500_000));
        // The second answer comes from the cache: the server takes one request.
        assert_eq!(provider.context_window(&model).await, Some(500_000));
        assert!(server.request().await.line.starts_with("GET /v1/models?"));
    }

    #[tokio::test]
    async fn each_claude_model_has_its_own_price_and_context_window() {
        let mut provider = AnthropicProvider::new("example-key".into());
        // Unlisted models ask the API, which is out of reach here.
        provider.models_url = format!("{}/v1/models", refused_url().await);
        // Input, output, cache read and five-minute cache write, per million.
        for (id, prices, window) in [
            (
                "claude-fable-5-2",
                Some(["8", "40", "0.2", "10"]),
                1_000_000,
            ),
            (
                "claude-mythos-5-1",
                Some(["10", "50", "0.25", "12.5"]),
                1_000_000,
            ),
            ("claude-fable-5", Some(["10", "50", "1", "12.5"]), 1_000_000),
            ("claude-opus-5-6", Some(["4", "20", "0.2", "5"]), 1_000_000),
            ("claude-opus-5", Some(["5", "25", "0.5", "6.25"]), 1_000_000),
            (
                "claude-opus-4-8",
                Some(["5", "25", "0.5", "6.25"]),
                1_000_000,
            ),
            (
                "claude-opus-4-5-20251101",
                Some(["5", "25", "0.5", "6.25"]),
                200_000,
            ),
            (
                "claude-opus-4-1-20250805",
                Some(["15", "75", "1.5", "18.75"]),
                200_000,
            ),
            (
                "claude-opus-4-20250514",
                Some(["15", "75", "1.5", "18.75"]),
                200_000,
            ),
            (
                "claude-sonnet-5-5",
                Some(["2", "10", "0.1", "2.5"]),
                1_000_000,
            ),
            (
                "claude-sonnet-5",
                Some(["2", "10", "0.2", "2.5"]),
                1_000_000,
            ),
            (
                "claude-sonnet-4-6",
                Some(["3", "15", "0.3", "3.75"]),
                1_000_000,
            ),
            (
                "claude-sonnet-4-5-20250929",
                Some(["3", "15", "0.3", "3.75"]),
                200_000,
            ),
            (
                "claude-haiku-5-5",
                Some(["0.1", "0.5", "0.01", "0.125"]),
                1_000_000,
            ),
            (
                "claude-haiku-4-5-20251001",
                Some(["1", "5", "0.1", "1.25"]),
                200_000,
            ),
            // A price that is not known must not come from a similar name.
            ("claude-opus-4-9", None, 200_000),
            ("claude-opus-5-7", None, 200_000),
            ("claude-haiku-6", None, 200_000),
            ("claude-mythos-preview", None, 200_000),
        ] {
            let pricing = anthropic_pricing(id);
            let per_million = |price: Option<Decimal>| price.map(|p| p * Decimal::from(1_000_000));
            let expected: [Option<Decimal>; 4] = match prices {
                Some(prices) => prices.map(|price| Some(price.parse().unwrap())),
                None => [None; 4],
            };
            assert_eq!(
                [
                    per_million(pricing.prompt),
                    per_million(pricing.completion),
                    per_million(pricing.cache_read),
                    per_million(pricing.cache_write),
                ],
                expected,
                "{id}"
            );
            let model = format!("anthropic:{id}").parse().unwrap();
            assert_eq!(provider.context_window(&model).await, Some(window), "{id}");
        }
    }

    #[test]
    fn listed_models_report_reasoning_and_limits() {
        let thinking = |supported| serde_json::json!({"thinking": {"supported": supported}});
        for (id, limits, capabilities, expected) in [
            // The API knows best, also about a model that is new to this crate.
            (
                "claude-example-9",
                serde_json::json!(500_000),
                thinking(true),
                (true, 500_000, Some(500_000)),
            ),
            (
                "claude-opus-5-6",
                serde_json::json!(900_000),
                thinking(false),
                (false, 900_000, Some(900_000)),
            ),
            (
                "claude-opus-5-6",
                Value::Null,
                Value::Null,
                (true, 1_000_000, Some(128_000)),
            ),
            (
                "claude-haiku-4-5-20251001",
                Value::Null,
                Value::Null,
                (true, 200_000, Some(64_000)),
            ),
            (
                "claude-example-9",
                Value::Null,
                Value::Null,
                (false, 200_000, None),
            ),
        ] {
            let entry: AnthropicModelEntry = serde_json::from_value(serde_json::json!({
                "type": "model",
                "id": id,
                "display_name": "Example",
                "created_at": "2026-01-01T00:00:00Z",
                "max_input_tokens": limits,
                "max_tokens": limits,
                "capabilities": capabilities,
            }))
            .unwrap();
            let info = entry.into_info();
            let (reasoning, context, output) = expected;
            assert_eq!(info.capabilities.reasoning, reasoning, "{id}");
            assert_eq!(info.context_length, Some(context), "{id}");
            assert_eq!(info.max_completion_tokens, output, "{id}");
        }
    }

    #[test]
    fn older_claude_models_keep_manual_thinking() {
        for model in [
            "claude-opus-4-20250514",
            "claude-sonnet-4-20250514",
            "claude-opus-4-5",
            "claude-haiku-4-5",
            "claude-3-7-sonnet-20250219",
        ] {
            let mut request = CompletionRequest::new(
                format!("anthropic:{model}").parse().unwrap(),
                vec![Message::user("task")],
            );
            request.reasoning = ReasoningLevel::Low;
            let body = serde_json::to_value(build_api_request(&request)).unwrap();
            assert_eq!(
                body["thinking"],
                serde_json::json!({"type":"enabled","budget_tokens":4000})
            );
            assert!(body.get("output_config").is_none());
        }
    }

    #[tokio::test]
    async fn native_compaction_uses_adaptive_thinking_on_current_claude() {
        let blocks = serde_json::json!([{"type":"compaction","content":"Retain task.","signature":"signed"}]);
        let endpoint = crate::test_server::serve_one(
            200,
            "application/json",
            serde_json::json!({"stop_reason":"compaction","content":blocks} ).to_string(),
        )
        .await;
        let mut provider = AnthropicProvider::new("example-key".into());
        provider.api_url = endpoint.url.clone();
        let mut request = CompletionRequest::new(
            "anthropic:claude-opus-4-7".parse().unwrap(),
            vec![Message::user("task")],
        );
        request.reasoning = ReasoningLevel::High;
        request.max_tokens = Some(4096);
        assert!(
            provider
                .compact(request, "retain work")
                .await
                .unwrap()
                .is_some()
        );
        let captured = endpoint.request().await;
        assert_eq!(
            captured.body["thinking"],
            serde_json::json!({"type":"adaptive"})
        );
        assert_eq!(captured.body["output_config"]["effort"], "high");
        assert_eq!(captured.body["max_tokens"], 4096);
    }

    #[tokio::test]
    async fn native_compaction_preserves_system_tools_thinking_and_the_signed_result() {
        use serde_json::json;
        let blocks = json!([{"type":"compaction","content":"Retain task and evidence.","signature":"signed-summary","extra":"keep"}]);
        let endpoint = crate::test_server::serve_one(200, "application/json", json!({
            "stop_reason":"compaction","content":blocks,
            "usage":{"input_tokens":0,"output_tokens":0,"iterations":[
                {"type":"compaction","input_tokens":10,"output_tokens":5,"cache_read_input_tokens":4,"cache_creation_input_tokens":2},
                {"type":"compaction","input_tokens":3,"output_tokens":2}
            ]}
        }).to_string()).await;
        let mut provider = AnthropicProvider::new("example-key".into());
        provider.api_url = endpoint.url.clone();
        let original_blocks = vec![
            json!({"type":"thinking","thinking":"Plan","signature":"original-signature"}),
            json!({"type":"tool_use","id":"call_example","name":"lookup","input":{}}),
        ];
        let mut assistant = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_example".into(),
                name: "lookup".into(),
                arguments: json!({}),
            }],
        );
        assistant.reasoning_details =
            ReasoningDetails::native(NativeReasoningFormat::Anthropic, original_blocks.clone());
        let mut request = CompletionRequest::new(
            "anthropic:example-model".parse().unwrap(),
            vec![
                Message::system("original instructions"),
                Message::user("task"),
                assistant,
                Message::tool_result("call_example", "evidence"),
            ],
        );
        request.reasoning = ReasoningLevel::High;
        request.max_tokens = Some(16_384);
        request.tools.push(ToolDefinition {
            name: "lookup".into(),
            description: "Find evidence".into(),
            parameters: json!({"type":"object"}),
            deferred: false,
            namespace: None,
        });
        let compacted = provider
            .compact(request, "retain pending work")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(compacted.usage.prompt_tokens, 19);
        assert_eq!(compacted.usage.total_tokens, 26);
        let captured = endpoint.request().await;
        assert!(
            captured
                .headers
                .to_ascii_lowercase()
                .contains(&format!("anthropic-beta: {COMPACTION_BETA}"))
        );
        assert_eq!(captured.body["system"][0]["text"], "original instructions");
        assert_eq!(captured.body["tools"][0]["name"], "lookup");
        // The budget of a normal turn, inside the most the model can write.
        assert_eq!(captured.body["thinking"]["budget_tokens"], 51_200);
        assert_eq!(captured.body["max_tokens"], 64_000);
        assert_eq!(
            captured.body["messages"][1]["content"],
            json!(original_blocks)
        );
        assert_eq!(
            captured.body["compaction"],
            json!({"type":"summarize","instructions":"retain pending work"})
        );
        assert_eq!(captured.body["stream"], false);
        let stream = concat!(
            "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"continued\"}}\n\n",
            "event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\ndata: {}\n\n"
        );
        let endpoint = crate::test_server::serve_one(200, "text/event-stream", stream.into()).await;
        provider.api_url = endpoint.url.clone();
        let mut checkpoint = Message::assistant("");
        checkpoint.reasoning_details = compacted.context;
        let request = CompletionRequest::new(
            "anthropic:example-model".parse().unwrap(),
            vec![
                Message::system("original instructions"),
                checkpoint,
                Message::user("next"),
            ],
        );
        let events = provider.complete(request).collect::<Vec<_>>().await;
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));
        let captured = endpoint.request().await;
        assert_eq!(captured.body["messages"][0]["content"], blocks);
        assert!(
            captured
                .headers
                .to_ascii_lowercase()
                .contains(&format!("anthropic-beta: {COMPACTION_BETA}"))
        );
    }

    #[tokio::test]
    async fn native_compaction_declines_unsupported_models_without_hiding_failures() {
        for status in [400, 404, 501, 401, 500] {
            let endpoint =
                crate::test_server::serve_one(status, "application/json", "{}".into()).await;
            let mut provider = AnthropicProvider::new("example-key".into());
            provider.api_url = endpoint.url.clone();
            let result = provider
                .compact(
                    CompletionRequest::new(
                        "anthropic:example-model".parse().unwrap(),
                        vec![Message::user("task")],
                    ),
                    "retain state",
                )
                .await;
            if matches!(status, 400 | 404 | 501) {
                assert!(result.unwrap().is_none());
            } else {
                assert!(result.is_err());
            }
            endpoint.request().await;
        }
        assert!(
            parse_compaction(serde_json::json!({"stop_reason":"refusal","content":[]}))
                .unwrap()
                .is_none()
        );
        assert!(parse_compaction(serde_json::json!({"stop_reason":"compaction","content":[{"type":"compaction","content":"summary"}]})).is_err());
    }

    #[tokio::test]
    async fn signed_and_redacted_thinking_round_trip_with_native_block_order() {
        use serde_json::json;
        let mut body = String::new();
        let mut event =
            |name: &str, data: Value| body.push_str(&format!("event: {name}\ndata: {data}\n\n"));
        event(
            "content_block_start",
            json!({"index":0,"content_block":{"type":"thinking","thinking":"","signature":"","extra":"keep"}}),
        );
        event(
            "content_block_delta",
            json!({"index":0,"delta":{"type":"thinking_delta","thinking":"Plan"}}),
        );
        for signature in ["sig-", "end"] {
            event(
                "content_block_delta",
                json!({"index":0,"delta":{"type":"signature_delta","signature":signature}}),
            );
        }
        event("content_block_stop", json!({"index":0}));
        event(
            "content_block_start",
            json!({"index":1,"content_block":{"type":"redacted_thinking","data":"opaque"}}),
        );
        event("content_block_stop", json!({"index":1}));
        event(
            "content_block_start",
            json!({"index":2,"content_block":{"type":"text","text":""}}),
        );
        event(
            "content_block_delta",
            json!({"index":2,"delta":{"type":"text_delta","text":"Checking"}}),
        );
        event(
            "content_block_delta",
            json!({"index":2,"delta":{"type":"citations_delta","citation":{
                "type":"char_location","document_index":0,"document_title":"Example","start_char_index":0,"end_char_index":1,"cited_text":"x"
            }}}),
        );
        event("content_block_stop", json!({"index":2}));
        event(
            "content_block_start",
            json!({"index":3,"content_block":{"type":"tool_use","id":"call_example","name":"lookup","input":{}}}),
        );
        event(
            "content_block_delta",
            json!({"index":3,"delta":{"type":"input_json_delta","partial_json":"{\"key\":\"value\"}"}}),
        );
        event("content_block_stop", json!({"index":3}));
        event(
            "message_delta",
            json!({"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":10}}),
        );
        event("message_stop", json!({}));
        let events = completion_events(body, false).await;
        let mut details = ReasoningDetails::default();
        for event in events {
            if let StreamEvent::ReasoningDetailsDelta(delta) = event.unwrap() {
                details.append(delta);
            }
        }
        let expected = json!([
            {"type":"thinking","thinking":"Plan","signature":"sig-end","extra":"keep"},
            {"type":"redacted_thinking","data":"opaque"},
            {"type":"text","text":"Checking","citations":[{"type":"char_location","document_index":0,"document_title":"Example","start_char_index":0,"end_char_index":1,"cited_text":"x"}]},
            {"type":"tool_use","id":"call_example","name":"lookup","input":{"key":"value"}}
        ]);
        assert_eq!(
            details
                .native_items(NativeReasoningFormat::Anthropic)
                .unwrap(),
            expected.as_array().unwrap()
        );
        let mut assistant = Message::assistant_with_tool_calls(
            "Checking",
            vec![ToolCall {
                id: "call_example".into(),
                name: "lookup".into(),
                arguments: json!({"key":"value"}),
            }],
        );
        assistant.reasoning_details = details;
        let (_, messages) = convert_messages(
            &[assistant, Message::tool_result("call_example", "evidence")],
            &[],
        );
        let messages = serde_json::to_value(messages).unwrap();
        assert_eq!(messages[0]["content"], expected);
        assert_eq!(messages[1]["content"][0]["tool_use_id"], "call_example");
    }

    #[tokio::test]
    async fn thinking_without_a_complete_signature_is_never_replayed() {
        let body = concat!(
            "event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"partial\"}}\n\n",
            "event: content_block_stop\ndata: {\"index\":0}\n\n",
            "event: message_stop\ndata: {}\n\n",
        );
        let events = completion_events(body.into(), false).await;
        assert!(
            events
                .iter()
                .all(|event| !matches!(event, Ok(StreamEvent::ReasoningDetailsDelta(_))))
        );
    }

    async fn completion_events(
        body: String,
        transport_failure: bool,
    ) -> Vec<anyhow::Result<StreamEvent>> {
        use crate::sse::{DEFAULT_STREAM_IDLE_TIMEOUT, DEFAULT_STREAM_START_TIMEOUT};
        let response = crate::sse::tests::response(body, transport_failure).await;
        process_sse_stream(
            response,
            RequestTimer::start(),
            DEFAULT_STREAM_START_TIMEOUT,
            DEFAULT_STREAM_IDLE_TIMEOUT,
        )
        .collect()
        .await
    }

    #[tokio::test]
    async fn truncated_completion_is_a_stream_error() {
        for body in [String::new(), CONTENT.into(), format!("{CONTENT}{FINISH}")] {
            let events = completion_events(body, false).await;
            crate::sse::tests::assert_stream_error(&events);
        }
    }

    #[tokio::test]
    async fn transport_failure_after_content_is_a_stream_error() {
        use reqwest::Error as RequestError;
        let events = completion_events(CONTENT.into(), true).await;
        assert!(
            matches!(events.first(), Some(Ok(StreamEvent::ContentDelta(content))) if content == "partial")
        );
        crate::sse::tests::assert_stream_error(&events);
        assert!(
            events
                .iter()
                .filter_map(|event| event.as_ref().err())
                .any(|error| { error.chain().any(|cause| cause.is::<RequestError>()) })
        );
    }

    #[tokio::test]
    async fn terminal_message_preserves_usage_and_finish_reason() {
        let body = format!(
            "event: message_start\ndata: {{\"message\":{{\"usage\":{{\"input_tokens\":7}}}}}}\n\n{CONTENT}{FINISH}event: message_stop\ndata: {{}}\n\n"
        );
        let events = completion_events(body, false).await;
        assert_eq!(events.len(), 3);
        assert!(
            matches!(&events[1], Ok(StreamEvent::Usage(usage)) if usage.prompt_tokens == 7 && usage.completion_tokens == 3)
        );
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Length)))
        ));
    }

    #[tokio::test]
    async fn cached_input_is_included_in_token_totals_and_cost() {
        let body = format!(
            "event: message_start\ndata: {{\"message\":{{\"usage\":{{\"input_tokens\":7,\"cache_read_input_tokens\":100,\"cache_creation_input_tokens\":20}}}}}}\n\n{FINISH}event: message_stop\ndata: {{}}\n\n"
        );
        let events = completion_events(body, false).await;
        let usage = match &events[0] {
            Ok(StreamEvent::Usage(usage)) => usage,
            event => panic!("expected usage, got {event:?}"),
        };
        assert_eq!(usage.prompt_tokens, 127);
        assert_eq!(usage.completion_tokens, 3);
        assert_eq!(usage.total_tokens, 130);
        assert_eq!(usage.cache_read_tokens, 100);
        assert_eq!(usage.cache_creation_tokens, 20);

        let pricing = ModelPricing {
            prompt: Some(Decimal::ONE),
            completion: Some(Decimal::from(2)),
            cache_read: Some(Decimal::new(1, 1)),
            cache_write: Some(Decimal::new(125, 2)),
            ..Default::default()
        };
        assert_eq!(usage.cost(&pricing), Some(Decimal::from(48)));
    }

    #[tokio::test]
    async fn one_hour_cache_writes_are_counted_apart() {
        let usage = serde_json::json!({
            "input_tokens": 7,
            "cache_creation_input_tokens": 30,
            "cache_creation": {"ephemeral_5m_input_tokens": 10, "ephemeral_1h_input_tokens": 20},
        });
        let start = serde_json::json!({"message": {"usage": usage}});
        let body = format!(
            "event: message_start\ndata: {start}\n\n{FINISH}event: message_stop\ndata: {{}}\n\n"
        );
        let events = completion_events(body, false).await;
        let Ok(StreamEvent::Usage(streamed)) = &events[0] else {
            panic!("expected usage, got {:?}", events[0]);
        };
        assert_eq!(streamed.cache_creation_tokens, 30);
        assert_eq!(streamed.cache_creation_1h_tokens, 20);

        let compacted = parse_compaction(serde_json::json!({
            "stop_reason": "compaction",
            "content": [{"type": "compaction", "content": "summary", "signature": "sig"}],
            "usage": {"iterations": [usage.clone(), usage]},
        }))
        .unwrap()
        .unwrap();
        assert_eq!(compacted.usage.cache_creation_tokens, 60);
        assert_eq!(compacted.usage.cache_creation_1h_tokens, 40);
    }

    #[test]
    fn claude_prices_cover_one_hour_writes_and_long_haiku_prompts() {
        let million = Decimal::from(1_000_000);
        let haiku = anthropic_pricing("claude-haiku-5-5");
        assert_eq!(haiku.cache_write_1h, Some(Decimal::new(2, 1) / million));
        assert_eq!(
            haiku.long_prompt,
            Some(LongPromptPricing {
                max_normal_tokens: 100_000,
                multiplier: Decimal::from(5),
            })
        );
        let opus = anthropic_pricing("claude-opus-5-6");
        assert_eq!(opus.cache_write_1h, Some(Decimal::from(8) / million));
        assert_eq!(opus.long_prompt, None);
    }

    #[tokio::test]
    async fn entirely_cached_input_still_emits_usage_without_output() {
        for (read, written) in [(100, 0), (0, 100)] {
            let start = serde_json::json!({
                "message": {
                    "usage": {
                        "input_tokens": 0,
                        "cache_read_input_tokens": read,
                        "cache_creation_input_tokens": written,
                    }
                }
            });
            let body = format!(
                "event: message_start\ndata: {start}\n\nevent: message_stop\ndata: {{}}\n\n"
            );
            let events = completion_events(body, false).await;
            assert_eq!(events.len(), 2);
            assert!(matches!(
                &events[0], Ok(StreamEvent::Usage(usage))
                    if usage.prompt_tokens == 100 && usage.total_tokens == 100
                        && usage.completion_tokens == 0 && usage.cache_read_tokens == read
                        && usage.cache_creation_tokens == written
            ));
        }
    }

    #[test]
    fn automatic_caching_preserves_the_prefix_across_tool_turns() {
        let mut request = CompletionRequest::new(
            "anthropic:claude-sonnet-4".parse().unwrap(),
            vec![
                Message::system("You are helpful"),
                Message::user("Read the file"),
            ],
        );
        request.tools = vec![ToolDefinition {
            name: "file_read".into(),
            description: "Read a file".into(),
            parameters: serde_json::json!({"type": "object"}),
            deferred: false,
            namespace: None,
        }];
        let first = serde_json::to_value(build_api_request(&request)).unwrap();
        assert!(first.get("cache_control").is_none());
        assert_eq!(
            first["system"],
            serde_json::json!([{
                "type": "text",
                "text": "You are helpful",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }])
        );
        assert_eq!(
            first["messages"][0]["content"],
            serde_json::json!([{
                "type": "text",
                "text": "Read the file",
                "cache_control": {"type": "ephemeral"},
            }])
        );
        assert_eq!(first["tools"][0]["name"], "file_read");

        request.messages.push(Message::assistant_with_tool_calls(
            "Reading the file",
            vec![ToolCall {
                id: "call-1".into(),
                name: "file_read".into(),
                arguments: serde_json::json!({"path": "/path/to/file"}),
            }],
        ));
        request
            .messages
            .push(Message::tool_result("call-1", "File contents"));
        let next = serde_json::to_value(build_api_request(&request)).unwrap();
        assert!(next.get("cache_control").is_none());
        assert_eq!(next["system"], first["system"]);
        assert_eq!(next["tools"], first["tools"]);
        // The turn's start keeps its breakpoint, and the newest tool result gets the rolling tail.
        assert_eq!(
            next["messages"][0]["content"],
            first["messages"][0]["content"]
        );
        assert!(next["messages"][1].get("cache_control").is_none());
        assert_eq!(next["messages"][2]["content"][0]["type"], "tool_result");
        assert_eq!(next["messages"][2]["content"][0]["tool_use_id"], "call-1");
        assert_eq!(
            next["messages"][2]["content"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn image_after_tool_results_is_sent_as_image_block() {
        let request = CompletionRequest::new(
            "anthropic:example-model".parse().unwrap(),
            vec![
                Message::assistant_with_tool_calls(
                    "",
                    vec![
                        ToolCall {
                            id: "call-1".into(),
                            name: "image_read".into(),
                            arguments: serde_json::json!({}),
                        },
                        ToolCall {
                            id: "call-2".into(),
                            name: "read".into(),
                            arguments: serde_json::json!({}),
                        },
                    ],
                ),
                Message::tool_result("call-1", "Image loaded"),
                Message::tool_result("call-2", "File contents"),
                Message::user_with_parts(
                    "Images returned by the preceding tools:",
                    vec![ContentPart::Image {
                        media_type: "image/png".into(),
                        data: "aW1hZ2U=".into(),
                    }],
                ),
            ],
        );
        let body = serde_json::to_value(build_api_request(&request)).unwrap();
        assert_eq!(body["messages"][1]["content"][0]["tool_use_id"], "call-1");
        assert_eq!(body["messages"][2]["content"][0]["tool_use_id"], "call-2");
        assert_eq!(body["messages"][3]["role"], "user");
        assert_eq!(
            body["messages"][3]["content"][1],
            serde_json::json!({
                "type": "image",
                "source": { "type": "base64", "media_type": "image/png", "data": "aW1hZ2U=" },
                "cache_control": { "type": "ephemeral" }
            })
        );
    }

    /// Prompt caching compares bytes, so the order of the fields matters.
    #[test]
    fn every_block_kind_keeps_its_serialized_form() {
        let mut request = deferred_tool_request("anthropic:claude-haiku-4-5");
        let part = |kind: &str| {
            let (media_type, filename, data) = (kind.into(), "a.bin".into(), "YQ==".into());
            match kind {
                "image/png" => ContentPart::Image { media_type, data },
                "application/pdf" => ContentPart::Document {
                    media_type,
                    filename,
                    data,
                },
                "video/mp4" => ContentPart::Video {
                    media_type,
                    filename,
                    data,
                },
                _ => ContentPart::Audio {
                    media_type,
                    filename,
                    data,
                },
            }
        };
        let mut parts: Vec<_> = ["video/mp4", "audio/wav", "application/pdf", "image/png"]
            .map(part)
            .into();
        parts.extend([
            ContentPart::VideoUrl {
                url: "https://example.com/v".into(),
            },
            ContentPart::ToolReference {
                tool_name: "docs".into(),
            },
            ContentPart::ImageUrl {
                url: "https://example.com/i".into(),
            },
            ContentPart::Text {
                text: String::new(),
            },
        ]);
        request
            .messages
            .push(Message::user_with_parts("look", parts));
        request
            .messages
            .push(Message::tool_result("call_x", "text"));
        let document = vec![part("application/pdf")];
        request
            .messages
            .push(Message::user_with_parts("", document));
        request.messages.push(Message::user(""));
        let mut api_request = build_api_request(&request);
        let unmarked = serde_json::to_string(&api_request.messages[3]).unwrap();
        for message in &mut api_request.messages {
            mark_message(message, ApiCacheControl::ONE_HOUR);
        }
        let marked = serde_json::to_string(&api_request.messages).unwrap();
        assert_eq!(
            unmarked,
            concat!(
                r#"{"role":"user","content":[{"type":"text","text":"look"},"#,
                r#"{"type":"text","text":"[Video: a.bin (video/mp4)]"},"#,
                r#"{"type":"text","text":"[Audio: a.bin (audio/wav)]"},"#,
                r#"{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"YQ=="}},"#,
                r#"{"type":"image","source":{"type":"base64","media_type":"image/png","data":"YQ=="}},"#,
                r#"{"type":"text","text":"[Video: https://example.com/v]"},"#,
                r#"{"type":"text","text":"[Loaded tool: docs]"},"#,
                r#"{"type":"image","source":{"type":"url","url":"https://example.com/i"}},"#,
                r#"{"type":"text","text":""}]}"#,
            )
        );
        assert_eq!(
            marked,
            concat!(
                r#"[{"role":"user","content":[{"type":"text","text":"find the page","cache_control":{"type":"ephemeral","ttl":"1h"}}]},"#,
                r#"{"role":"assistant","content":[{"type":"tool_use","id":"call_search","name":"tool_search","input":{"query":"docs"},"cache_control":{"type":"ephemeral","ttl":"1h"}}]},"#,
                r#"{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_search","content":[{"type":"tool_reference","tool_name":"mcp__docs__search"}],"cache_control":{"type":"ephemeral","ttl":"1h"}}]},"#,
                r#"{"role":"user","content":[{"type":"text","text":"look"},"#,
                r#"{"type":"text","text":"[Video: a.bin (video/mp4)]"},"#,
                r#"{"type":"text","text":"[Audio: a.bin (audio/wav)]"},"#,
                r#"{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"YQ=="}},"#,
                r#"{"type":"image","source":{"type":"base64","media_type":"image/png","data":"YQ=="}},"#,
                r#"{"type":"text","text":"[Video: https://example.com/v]"},"#,
                r#"{"type":"text","text":"[Loaded tool: docs]"},"#,
                r#"{"type":"image","source":{"type":"url","url":"https://example.com/i"},"cache_control":{"type":"ephemeral","ttl":"1h"}},"#,
                r#"{"type":"text","text":""}]},"#,
                r#"{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_x","content":"text","cache_control":{"type":"ephemeral","ttl":"1h"}}]},"#,
                r#"{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"YQ=="},"cache_control":{"type":"ephemeral","ttl":"1h"}}]},"#,
                r#"{"role":"user","content":""}]"#,
            )
        );
    }

    #[test]
    fn test_provider_name() {
        let provider = AnthropicProvider::with_rate_limit("test-key".into(), 50);
        assert_eq!(provider.name(), "anthropic");
    }

    #[test]
    fn test_convert_messages_system() {
        let messages = vec![Message::system("You are helpful"), Message::user("Hello")];
        let (system, api_msgs) = convert_messages(&messages, &[]);
        assert_eq!(system.as_deref(), Some("You are helpful"));
        assert_eq!(api_msgs.len(), 1);
        assert_eq!(api_msgs[0].role, "user");
    }

    #[test]
    fn test_convert_messages_tool_calls() {
        let messages = vec![Message::assistant_with_tool_calls(
            "Let me check",
            vec![ToolCall {
                id: "tc-1".into(),
                name: "file_read".into(),
                arguments: serde_json::json!({"path": "/tmp"}),
            }],
        )];
        let (_, api_msgs) = convert_messages(&messages, &[]);
        assert_eq!(api_msgs.len(), 1);
        assert_eq!(api_msgs[0].role, "assistant");
    }

    #[test]
    fn test_convert_messages_multimodal() {
        let messages = vec![Message::user_with_parts(
            "What's in this image?",
            vec![
                ContentPart::Text {
                    text: "What's in this image?".into(),
                },
                ContentPart::Image {
                    media_type: "image/jpeg".into(),
                    data: "abc123base64".into(),
                },
            ],
        )];
        let (_, api_msgs) = convert_messages(&messages, &[]);
        assert_eq!(api_msgs.len(), 1);
        match &api_msgs[0].content {
            AnthropicContent::Blocks(blocks) => {
                // msg.content produces one Text block, then parts add Text + Image = 3 total
                assert_eq!(blocks.len(), 3);
            }
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn test_convert_tools_empty() {
        assert!(convert_tools(&[], true).is_none());
    }

    #[test]
    fn test_convert_tools() {
        let tools = vec![flashmind_types::ToolDefinition {
            name: "bash".into(),
            description: "Run command".into(),
            parameters: serde_json::json!({"type": "object"}),
            deferred: false,
            namespace: None,
        }];
        let result = convert_tools(&tools, true).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].name, "bash");
    }

    fn deferred_tool_request(model: &str) -> CompletionRequest {
        let mut loaded = Message::tool_result("call_search", "Loaded: mcp__docs__search");
        loaded.parts = Some(vec![ContentPart::ToolReference {
            tool_name: "mcp__docs__search".into(),
        }]);
        let mut request = CompletionRequest::new(
            model.parse().unwrap(),
            vec![
                Message::user("find the page"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![flashmind_types::ToolCall {
                        id: "call_search".into(),
                        name: "tool_search".into(),
                        arguments: serde_json::json!({"query": "docs"}),
                    }],
                ),
                loaded,
            ],
        );
        request.tools = vec![
            ToolDefinition {
                name: "tool_search".into(),
                description: "Load deferred tools".into(),
                parameters: serde_json::json!({"type": "object"}),
                deferred: false,
                namespace: None,
            },
            ToolDefinition {
                name: "mcp__docs__search".into(),
                description: "Search the docs".into(),
                parameters: serde_json::json!({"type": "object"}),
                deferred: true,
                namespace: None,
            },
        ];
        request
    }

    #[test]
    fn deferred_tools_load_through_tool_references() {
        let request = deferred_tool_request("anthropic:claude-opus-5-5");
        let body = serde_json::to_value(build_api_request(&request)).unwrap();

        assert!(body["tools"][0].get("defer_loading").is_none());
        assert_eq!(body["tools"][1]["defer_loading"], true);
        assert_eq!(
            body["messages"][2]["content"][0]["content"],
            serde_json::json!([{"type": "tool_reference", "tool_name": "mcp__docs__search"}])
        );
    }

    #[test]
    fn references_to_missing_tools_are_left_out() {
        let request = crate::deferred::tests::request("anthropic:claude-opus-5-5");
        let body = serde_json::to_value(build_api_request(&request)).unwrap();

        assert_eq!(body["tools"].as_array().unwrap().len(), 5);
        assert_eq!(
            body["messages"][2]["content"][0]["content"],
            serde_json::json!([{"type": "tool_reference", "tool_name": "docs"}])
        );
    }

    #[test]
    fn older_models_get_loaded_tools_in_the_list_and_plain_results() {
        for model in [
            "anthropic:claude-sonnet-4-20250514",
            "anthropic:claude-3-5-haiku",
        ] {
            let request = deferred_tool_request(model);
            let body = serde_json::to_value(build_api_request(&request)).unwrap();

            assert!(body["tools"][1].get("defer_loading").is_none(), "{model}");
            assert_eq!(
                body["messages"][2]["content"][0]["content"], "Loaded: mcp__docs__search",
                "{model}"
            );
        }
    }

    #[test]
    fn deferred_loading_needs_one_loaded_tool() {
        let mut request = deferred_tool_request("anthropic:claude-opus-5-5");
        request.tools.remove(0);
        let body = serde_json::to_value(build_api_request(&request)).unwrap();

        assert!(body["tools"][0].get("defer_loading").is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn an_unreachable_provider_can_be_tried_again() {
        let mut provider = AnthropicProvider::new("example-key".into());
        provider.api_url = crate::test_server::refused_url().await;
        crate::test_server::assert_unreachable(&provider, "anthropic:example-model").await;
    }
}
