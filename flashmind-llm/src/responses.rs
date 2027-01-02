//! Responses API support for API keys and ChatGPT plan usage.

use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use flashmind_types::llm::ImageModelCapabilities;
use flashmind_types::{
    CompletionRequest, CompletionStream, ContentPart, FinishReason, ImageEditRequest,
    ImageGenRequest, LlmError, LlmErrorKind, LlmProvider, Message, Model, ModelCapabilities,
    ModelInfo, ModelPricing, NativeCompaction, NativeReasoningFormat, Provider, ReasoningDetails,
    ReasoningSummary, Role, SessionId, StreamEvent, SttRequest, TokenUsage, ToolDefinition,
    ToolNamespace, TtsRequest, VideoGenRequest, Voice,
};
use futures_util::{Stream, StreamExt};
use reqwest::header::HeaderMap;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};
use tokio::time::Instant;

use crate::ContextWindowCache;
use crate::deferred::Native;
use crate::http::{error_body, error_stream, send_stream_with_retry};
use crate::sse::{
    StreamWatchdog, completion_request_error, server_events, stream_timeouts_for_model,
};

const SESSION_ID_HEADER: &str = "session-id";
const TURN_STATE_HEADER: &str = "x-codex-turn-state";
const MAX_TURN_STATES: usize = 256;
const TURN_STATE_TTL: Duration = Duration::from_secs(15 * 60);
const RETRY_TURN_STATE_TTL: Duration = Duration::from_secs(3 * 60);

/// Supplies an authorization token, refreshing it when necessary.
#[async_trait]
pub trait AccessTokenSource: Send + Sync {
    async fn access_token(&self) -> Result<SecretString>;
}

/// OpenAI Responses API provider for API keys and ChatGPT plans.
pub struct ResponsesProvider {
    client: reqwest::Client,
    tokens: Arc<dyn AccessTokenSource>,
    base_url: String,
    /// Extra headers for every request to `base_url`.
    headers: HeaderMap,
    api_provider: Option<Arc<dyn LlmProvider>>,
    /// Windows of the plan's models, from the model list.
    windows: ContextWindowCache,
    /// Per-turn sticky worker routing tokens (`x-codex-turn-state`), cleared when a turn stops.
    turn_states: Arc<Mutex<TurnStates>>,
}

/// What every model of a ChatGPT plan can do.
fn plan_capabilities() -> ModelCapabilities {
    ModelCapabilities {
        tool_calling: true,
        images: true,
        documents: true,
        reasoning: true,
        ..Default::default()
    }
}

struct ApiKeyToken(SecretString);

#[async_trait]
impl AccessTokenSource for ApiKeyToken {
    async fn access_token(&self) -> Result<SecretString> {
        Ok(self.0.clone())
    }
}

impl ResponsesProvider {
    /// Create a provider using a source of plan-authorized OAuth tokens.
    pub fn new(tokens: Arc<dyn AccessTokenSource>) -> Self {
        Self {
            client: crate::http::streaming_http_client(),
            tokens,
            base_url: "https://api.openai.com/v1".into(),
            headers: HeaderMap::new(),
            api_provider: None,
            windows: ContextWindowCache::new(),
            turn_states: Arc::new(Mutex::new(TurnStates::default())),
        }
    }

    /// Use Responses for API-key chat and retain the existing provider for other operations.
    pub fn with_api_key(key: impl Into<SecretString>, provider: Arc<dyn LlmProvider>) -> Self {
        let mut result = Self::new(Arc::new(ApiKeyToken(key.into())));
        result.api_provider = Some(provider);
        result
    }

    /// Send requests to another service's Responses API at `base_url`, with
    /// `headers` on each of them. Work handed to the provider given to
    /// [`with_api_key`](Self::with_api_key) does not use either.
    pub fn with_endpoint(mut self, base_url: impl Into<String>, headers: HeaderMap) -> Self {
        self.base_url = base_url.into();
        self.headers = headers;
        self
    }
}

#[async_trait]
impl LlmProvider for ResponsesProvider {
    fn name(&self) -> &str {
        "openai"
    }
    fn provider(&self) -> Provider {
        Provider::OpenAi
    }

    async fn context_window(&self, model: &Model) -> Option<u32> {
        if let Some(provider) = &self.api_provider {
            return provider.context_window(model).await;
        }

        let name = model.capability_name();

        if let Some(window) = self.windows.get(name) {
            return Some(window);
        }

        self.list_models().await?;
        self.windows.get(name)
    }

    async fn capabilities(&self, model: &Model) -> ModelCapabilities {
        match &self.api_provider {
            Some(provider) => provider.capabilities(model).await,
            None => plan_capabilities(),
        }
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        if let Some(provider) = &self.api_provider {
            return provider.list_models().await;
        }
        let token = self.tokens.access_token().await.ok()?;
        let response: Value = self
            .client
            .get(format!("{}/models", self.base_url))
            .bearer_auth(token.expose_secret())
            .headers(self.headers.clone())
            .send()
            .await
            .ok()?
            .error_for_status()
            .ok()?
            .json()
            .await
            .ok()?;
        let capabilities = plan_capabilities();
        Some(
            response
                .get("models")?
                .as_array()?
                .iter()
                .filter_map(|entry| {
                    if entry.get("visibility")?.as_str()? != "list" {
                        return None;
                    }
                    let id = entry.get("slug")?.as_str()?.to_owned();
                    let context_length = plan_window(entry);

                    if let Some(window) = context_length {
                        self.windows.set(&id, window);
                    }

                    Some(ModelInfo {
                        video: Default::default(),
                        id,
                        name: entry
                            .get("display_name")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        created_at: None,
                        context_length,
                        max_completion_tokens: None,
                        capabilities,
                        categories: capabilities.categories(),
                        pricing: ModelPricing::default(),
                        image: ImageModelCapabilities::default(),
                    })
                })
                .collect(),
        )
    }

    fn supports_native_context(&self, request: &CompletionRequest) -> bool {
        self.api_provider.is_none() || !requires_chat_completions(request)
    }

    fn complete(&self, mut request: CompletionRequest) -> CompletionStream {
        if let Some(provider) = &self.api_provider
            && requires_chat_completions(&request)
        {
            if has_compaction_checkpoint(&request) {
                return error_stream(anyhow::anyhow!(
                    "Chat Completions cannot replay a Responses checkpoint; restore the original transcript"
                ));
            }
            return provider.complete(request);
        }
        // Responses takes no audio.
        request.leave_out_audio();
        let client = crate::http::streaming_http_client();
        let (start_timeout, idle_timeout) = stream_timeouts_for_model(&request.model, None, None);
        let tokens = self.tokens.clone();
        let url = format!("{}/responses", self.base_url);
        let headers = self.headers.clone();
        let api_key_mode = self.api_provider.is_some();
        let turn_states = self.turn_states.clone();
        let session = request.session_id.clone();
        let model_name = request.model.capability_name().to_owned();
        let retry_fingerprint = RetryFingerprint::from_messages(&request.messages);
        let turn_header = session.as_ref().and_then(|id| {
            turn_states
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .header_for_request(id, &request)
        });
        Box::pin(async_stream::try_stream! {
            let mut body = build_request(&request)?;
            if api_key_mode {
                apply_api_options(&mut body, &request);
            }
            let token = tokens.access_token().await?;
            let response = send_stream_with_retry(|| {
                let mut builder = client
                    .post(&url)
                    .bearer_auth(token.expose_secret());
                if let Some(id) = &session {
                    builder = builder.header(SESSION_ID_HEADER, id.as_str());
                }
                if let Some(state) = &turn_header {
                    builder = builder.header(TURN_STATE_HEADER, state.as_str());
                }
                builder.headers(headers.clone()).json(&body)
            })
            .await
            .map_err(|error| completion_request_error("openai", error))?;
            let status = response.status();
            if !status.is_success() {
                let text = error_body(response, idle_timeout).await.unwrap_or_default();
                Err(LlmError::classify(format!("openai error: OpenAI Responses API error {}: {text}", status.as_u16())))?;
                return;
            }
            // Keep the turn's first sticky routing token unchanged across all steps of the turn.
            let active_header = turn_header.or_else(|| {
                response
                    .headers()
                    .get(TURN_STATE_HEADER)
                    .and_then(|value| value.to_str().ok())
                    .filter(|value| !value.is_empty())
                    .map(str::to_owned)
            });
            let mut turn_guard = session.zip(active_header).map(|(session_id, header)| {
                TurnStateGuard::new(
                    turn_states,
                    session_id,
                    model_name,
                    header,
                    retry_fingerprint,
                )
            });
            let mut stream = process_response_with_timeouts(response, start_timeout, idle_timeout);
            while let Some(event) = stream.next().await {
                match &event {
                    Ok(StreamEvent::Finished(FinishReason::ToolCalls)) => {
                        if let Some(guard) = &mut turn_guard {
                            guard.finish(TurnContinuation::ToolCalls);
                        }
                    }
                    Ok(StreamEvent::Finished(FinishReason::Length)) => {
                        if let Some(guard) = &mut turn_guard {
                            guard.finish(TurnContinuation::Length);
                        }
                    }
                    Ok(StreamEvent::Finished(FinishReason::Stop | FinishReason::ContentFilter)) => {
                        if let Some(guard) = &mut turn_guard {
                            guard.clear();
                        }
                    }
                    Err(error)
                        if error
                            .downcast_ref::<LlmError>()
                            .is_some_and(|err| err.kind == LlmErrorKind::ContentFiltered) =>
                    {
                        if let Some(guard) = &mut turn_guard {
                            guard.clear();
                        }
                    }
                    _ => {}
                }
                yield event?;
            }
        })
    }

    async fn compact(
        &self,
        mut request: CompletionRequest,
        instructions: &str,
    ) -> Result<Option<NativeCompaction>> {
        if requires_chat_completions(&request) {
            return Ok(None);
        }
        let session = request.session_id.clone();
        let system = request
            .messages
            .iter()
            .filter(|message| message.role == Role::System)
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        request
            .messages
            .retain(|message| message.role != Role::System);
        let input = compaction_input(&request)?;
        let instructions = if system.is_empty() {
            instructions.to_owned()
        } else {
            format!("{system}\n\n{instructions}")
        };
        let compact_body = json!({"model":request.model.capability_name(),"input":input,"instructions":instructions});
        tracing::debug!(model = %request.model, input_items = input.len(), "Requesting native Responses compaction");
        let (compaction_timeout, _) = stream_timeouts_for_model(&request.model, None, None);
        let token = self.tokens.access_token().await?;
        let mut builder = self
            .client
            .post(format!("{}/responses/compact", self.base_url))
            .bearer_auth(token.expose_secret())
            .timeout(compaction_timeout);
        if let Some(id) = &session {
            builder = builder.header(SESSION_ID_HEADER, id.as_str());
        }
        let response = builder
            .headers(self.headers.clone())
            .json(&compact_body)
            .send()
            .await
            .context("Native Responses compaction request failed")?;
        let status = response.status();
        if matches!(status.as_u16(), 400 | 404 | 405 | 422 | 501) {
            tracing::warn!(model = %request.model, status = status.as_u16(), "Native Responses compaction unavailable; using local summarization");
            return Ok(None);
        }
        let body: Value = response
            .error_for_status()
            .context("Native Responses compaction failed")?
            .json()
            .await?;
        parse_compaction(body).map(Some)
    }

    fn text_to_speech(&self, request: TtsRequest) -> CompletionStream {
        self.api_provider.as_ref().map_or_else(
            || unsupported("text-to-speech"),
            |provider| provider.text_to_speech(request),
        )
    }

    fn transcribe(&self, request: SttRequest) -> CompletionStream {
        self.api_provider.as_ref().map_or_else(
            || unsupported("transcription"),
            |provider| provider.transcribe(request),
        )
    }

    async fn list_voices(&self, model: &str) -> Option<Vec<Voice>> {
        match &self.api_provider {
            Some(provider) => provider.list_voices(model).await,
            None => None,
        }
    }

    fn generate_image(&self, request: ImageGenRequest) -> CompletionStream {
        self.api_provider.as_ref().map_or_else(
            || unsupported("image generation"),
            |provider| provider.generate_image(request),
        )
    }

    fn edit_image(&self, request: ImageEditRequest) -> CompletionStream {
        self.api_provider.as_ref().map_or_else(
            || unsupported("image editing"),
            |provider| provider.edit_image(request),
        )
    }

    fn generate_video(&self, request: VideoGenRequest) -> CompletionStream {
        self.api_provider.as_ref().map_or_else(
            || unsupported("video generation"),
            |provider| provider.generate_video(request),
        )
    }
}

/// The most tokens a plan model takes. `context_window` is only what OpenAI's own
/// apps default to; a request may fill `max_context_window`.
fn plan_window(entry: &Value) -> Option<u32> {
    ["max_context_window", "context_window"]
        .into_iter()
        .filter_map(|field| u32::try_from(entry.get(field)?.as_u64()?).ok())
        .find(|window| *window > 0)
}

pub(crate) fn parse_compaction(body: Value) -> Result<NativeCompaction> {
    let output = body
        .get("output")
        .and_then(Value::as_array)
        .context("Native Responses compaction returned no output window")?;
    anyhow::ensure!(
        output.iter().any(
            |item| item.get("type").and_then(Value::as_str) == Some("compaction")
                && item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty())
        ),
        "Native Responses compaction returned no encrypted checkpoint"
    );
    let context = ReasoningDetails::native(NativeReasoningFormat::Responses, output.clone());
    let usage = response_usage(&json!({"response":body}))?.unwrap_or_default();
    Ok(NativeCompaction {
        context,
        summary: "Context compacted with native OpenAI state.".into(),
        usage,
    })
}

#[cfg(test)]
fn process_response(response: reqwest::Response) -> CompletionStream {
    use crate::sse::{DEFAULT_STREAM_IDLE_TIMEOUT, DEFAULT_STREAM_START_TIMEOUT};
    process_response_with_timeouts(
        response,
        DEFAULT_STREAM_START_TIMEOUT,
        DEFAULT_STREAM_IDLE_TIMEOUT,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ReasoningSegment {
    output_index: u64,
    summary: bool,
    part_index: Option<u64>,
}

/// Inserts a paragraph break between distinct reasoning summary parts or items
/// so headline summaries do not glue together while avoiding trailing newlines.
#[derive(Default)]
struct ReasoningSegmentTracker {
    emitted_any: bool,
    trailing_newlines: u8,
    current_segment: Option<ReasoningSegment>,
    need_separator: bool,
}

impl ReasoningSegmentTracker {
    fn mark_boundary(&mut self, next_segment: Option<ReasoningSegment>) {
        if !self.emitted_any {
            return;
        }
        if next_segment.is_none() || next_segment != self.current_segment {
            self.need_separator = true;
        }
    }

    fn push(&mut self, segment: Option<ReasoningSegment>, delta: &str) -> Option<String> {
        if delta.is_empty() {
            return None;
        }
        if self.emitted_any
            && segment.is_some()
            && self.current_segment.is_some()
            && segment != self.current_segment
        {
            self.need_separator = true;
        }
        let emitted = if self.need_separator {
            let leading = delta.bytes().take_while(|&b| b == b'\n').count().min(2) as u8;
            let needed = 2u8.saturating_sub(self.trailing_newlines.saturating_add(leading));
            self.need_separator = false;
            format!("{}{delta}", "\n".repeat(needed.into()))
        } else {
            delta.to_owned()
        };
        self.emitted_any = true;
        if segment.is_some() {
            self.current_segment = segment;
        }
        let trailing = delta.bytes().rev().take_while(|&b| b == b'\n').count();
        if trailing == delta.len() {
            self.trailing_newlines = self
                .trailing_newlines
                .saturating_add(trailing.min(2) as u8)
                .min(2);
        } else {
            self.trailing_newlines = trailing.min(2) as u8;
        }
        Some(emitted)
    }
}

pub(crate) fn process_response_with_timeouts(
    response: reqwest::Response,
    start_timeout: Duration,
    idle_timeout: Duration,
) -> CompletionStream {
    Box::pin(async_stream::stream! {
        let mut generation_id = None;
        let stream = tracked_response_stream(response, &mut generation_id, start_timeout, idle_timeout);
        futures_util::pin_mut!(stream);
        while let Some(event) = stream.next().await {
            yield event;
        }
    })
}

pub(crate) fn tracked_response_stream<'a>(
    response: reqwest::Response,
    generation_id: &'a mut Option<String>,
    start_timeout: Duration,
    idle_timeout: Duration,
) -> impl Stream<Item = Result<StreamEvent>> + 'a {
    *generation_id = response
        .headers()
        .get("x-generation-id")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    async_stream::try_stream! {
        let stream = server_events(response.bytes_stream());
        futures_util::pin_mut!(stream);
        let mut watchdog = StreamWatchdog::new(start_timeout, idle_timeout);
        let mut reasoning = ReasoningSegmentTracker::default();
        let mut complete = false;
        let mut called_tool = false;
        let mut tool_indices = std::collections::HashMap::new();
        let mut output_items = BTreeMap::new();
        while let Some(event) = watchdog.next(&mut stream).await? {
            let event = event.context("OpenAI Responses stream failed")?;
            let event: Value = serde_json::from_str(&event.data).context("invalid Responses event")?;
            if let Some(id) = event.pointer("/response/id").and_then(Value::as_str)
                && !id.is_empty()
            {
                *generation_id = Some(id.to_owned());
            }
            match event.get("type").and_then(Value::as_str).unwrap_or("") {
                "response.reasoning_summary_part.added" => {
                    let segment = event.get("output_index").and_then(Value::as_u64).map(|output_index| {
                        ReasoningSegment {
                            output_index,
                            summary: true,
                            part_index: event.get("summary_index").and_then(Value::as_u64),
                        }
                    });
                    reasoning.mark_boundary(segment);
                }
                "response.reasoning_summary_part.done"
                | "response.reasoning_summary_text.done"
                | "response.reasoning_text.done" => {
                    reasoning.mark_boundary(None);
                }
                kind @ ("response.reasoning_summary_text.delta" | "response.reasoning_text.delta") => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        let summary = kind == "response.reasoning_summary_text.delta";
                        let part_key = if summary { "summary_index" } else { "content_index" };
                        let segment = event.get("output_index").and_then(Value::as_u64).map(|output_index| {
                            ReasoningSegment {
                                output_index,
                                summary,
                                part_index: event.get(part_key).and_then(Value::as_u64),
                            }
                        });
                        if let Some(emitted) = reasoning.push(segment, delta) {
                            watchdog.record_reasoning();
                            yield StreamEvent::ReasoningDelta(emitted);
                        }
                    }
                }
                "response.output_item.done" => {
                    let index = event.get("output_index").and_then(Value::as_u64).context("missing output item index")?;
                    let item = event.get("item").context("missing completed output item")?;
                    if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                        watchdog.record_reasoning();
                        reasoning.mark_boundary(None);
                    } else {
                        watchdog.record_answer();
                    }
                    output_items.insert(index, item.clone());
                }
                "response.output_text.delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        if !delta.is_empty() {
                            watchdog.record_answer();
                        }
                        yield StreamEvent::ContentDelta(delta.to_owned());
                    }
                }
                "response.output_item.added" if event.pointer("/item/type").and_then(Value::as_str) == Some("function_call") => {
                    watchdog.record_answer();
                    let output_index = event.get("output_index").and_then(Value::as_u64).context("missing tool index")?;
                    let index = tool_indices.len();
                    if tool_indices.insert(output_index, index).is_some() {
                        Err(anyhow::anyhow!("duplicate tool index"))?;
                    }
                    let id = event.pointer("/item/call_id").and_then(Value::as_str).context("missing tool call ID")?;
                    let name = event.pointer("/item/name").and_then(Value::as_str).context("missing tool name")?;
                    called_tool = true;
                    yield StreamEvent::ToolCallStart { index, id: id.to_owned(), name: name.to_owned() };
                }
                "response.output_item.added" if event.pointer("/item/type").and_then(Value::as_str) == Some("reasoning") => {
                    watchdog.record_reasoning();
                }
                "response.function_call_arguments.delta" => {
                    watchdog.record_answer();
                    let output_index = event.get("output_index").and_then(Value::as_u64).context("missing tool index")?;
                    let index = *tool_indices.get(&output_index).context("unannounced tool call")?;
                    let arguments = event.get("delta").and_then(Value::as_str).context("missing tool arguments")?;
                    yield StreamEvent::ToolCallDelta { index, arguments: arguments.to_owned() };
                }
                "response.completed" => {
                    watchdog.record_answer();
                    complete = true;
                    if let Some(details) = completed_reasoning(&event, &output_items) {
                        yield StreamEvent::ReasoningDetailsDelta(details);
                    }
                    if let Some(usage) = response_usage(&event)? { yield StreamEvent::Usage(usage); }
                    yield StreamEvent::Finished(if called_tool { FinishReason::ToolCalls } else { FinishReason::Stop });
                    break;
                }
                "response.incomplete" if event.pointer("/response/incomplete_details/reason").and_then(Value::as_str) == Some("max_output_tokens") => {
                    watchdog.record_answer();
                    complete = true;
                    if let Some(details) = completed_reasoning(&event, &output_items) {
                        yield StreamEvent::ReasoningDetailsDelta(details);
                    }
                    if let Some(usage) = response_usage(&event)? { yield StreamEvent::Usage(usage); }
                    yield StreamEvent::Finished(FinishReason::Length);
                    break;
                }
                "response.incomplete" if event.pointer("/response/incomplete_details/reason").and_then(Value::as_str) == Some("content_filter") => {
                    Err(LlmError::new(
                        LlmErrorKind::ContentFiltered,
                        "OpenAI Responses request filtered by content policy",
                    ))?;
                }
                "response.failed" | "response.incomplete" | "error" => {
                    let code = event
                        .pointer("/response/error/code")
                        .or_else(|| event.get("code"))
                        .or_else(|| event.pointer("/response/incomplete_details/reason"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown error");
                    let message = event
                        .pointer("/response/error/message")
                        .or_else(|| event.get("message"))
                        .and_then(Value::as_str);
                    let detail = match message {
                        Some(message) if !message.is_empty() => format!("{code}: {message}"),
                        _ => code.to_owned(),
                    };
                    Err(LlmError::classify(format!(
                        "OpenAI Responses request did not complete: {detail}"
                    )))?;
                }
                _ => {}
            }
        }
        if !complete {
            Err(LlmError::new(
                LlmErrorKind::StreamError,
                "OpenAI Responses stream ended before completion",
            ))?;
        }
    }.inspect(crate::http::renew_on_error)
}

fn response_usage(event: &Value) -> Result<Option<TokenUsage>> {
    let Some(usage) = event.pointer("/response/usage") else {
        return Ok(None);
    };
    let count = |key: &str| -> Result<u32> {
        Ok(u32::try_from(
            usage.get(key).and_then(Value::as_u64).unwrap_or(0),
        )?)
    };
    let prompt_tokens = count("input_tokens")?;
    let completion_tokens = count("output_tokens")?;
    let total_tokens = match usage.get("total_tokens").and_then(Value::as_u64) {
        Some(total) => u32::try_from(total)?,
        None => prompt_tokens.saturating_add(completion_tokens),
    };
    let provider = event
        .pointer("/response/provider")
        .and_then(Value::as_str)
        .or_else(|| {
            event
                .pointer("/response/openrouter_metadata/endpoints/available")
                .and_then(Value::as_array)?
                .iter()
                .find(|entry| entry.get("selected").and_then(Value::as_bool) == Some(true))?
                .get("provider")
                .and_then(Value::as_str)
        })
        .map(str::to_owned);
    Ok(Some(TokenUsage {
        response_model: event
            .pointer("/response/model")
            .and_then(Value::as_str)
            .map(str::to_owned),
        provider,
        billed_usd: usage
            .get("cost")
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .flatten(),
        prompt_tokens,
        completion_tokens,
        total_tokens,
        cache_read_tokens: u32::try_from(
            usage
                .pointer("/input_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        )?,
        // The Responses API does not report the cache lifetime.
        cache_creation_1h_tokens: 0,
        cache_creation_tokens: u32::try_from(
            usage
                .pointer("/input_tokens_details/cache_write_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        )?,
        reasoning_tokens: u32::try_from(
            usage
                .pointer("/output_tokens_details/reasoning_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        )?,
    }))
}

fn completed_reasoning(event: &Value, items: &BTreeMap<u64, Value>) -> Option<ReasoningDetails> {
    let output = event
        .pointer("/response/output")
        .and_then(Value::as_array)
        .filter(|output| !output.is_empty())
        .cloned()
        .unwrap_or_else(|| items.values().cloned().collect());
    // A hosted tool search must be replayed, or the tools it loaded are gone.
    output
        .iter()
        .any(|item| {
            matches!(
                item.get("type").and_then(Value::as_str),
                Some("reasoning" | "tool_search_call" | "tool_search_output")
            )
        })
        .then(|| ReasoningDetails::native(NativeReasoningFormat::Responses, output))
}

fn unsupported(operation: &str) -> CompletionStream {
    error_stream(anyhow::anyhow!(
        "ChatGPT plan provider does not support {operation}"
    ))
}

/// Sampling and limit fields that API-key routes accept but plan routes reject.
pub(crate) fn apply_api_options(body: &mut Value, request: &CompletionRequest) {
    if let Some(max_tokens) = request.max_tokens {
        body["max_output_tokens"] = json!(max_tokens);
    }
    if let Some(temperature) = request.sampling.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(top_p) = request.sampling.top_p {
        body["top_p"] = json!(top_p);
    }
    if let Some(user) = &request.user {
        body["user"] = json!(user);
    }
}

pub(crate) fn has_compaction_checkpoint(request: &CompletionRequest) -> bool {
    request.messages.iter().any(message_has_compaction)
}

fn message_has_compaction(message: &Message) -> bool {
    message
        .reasoning_details
        .native_items(NativeReasoningFormat::Responses)
        .is_some_and(|items| items.iter().any(|item| item["type"] == "compaction"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RetryFingerprint {
    message_count: usize,
    tail_digest: u64,
}

impl RetryFingerprint {
    fn from_messages(messages: &[Message]) -> Self {
        let mut hasher = DefaultHasher::new();
        if let Some(last) = messages.last() {
            last.role.to_string().hash(&mut hasher);
            last.content.hash(&mut hasher);
            last.tool_call_id.hash(&mut hasher);
        }
        Self {
            message_count: messages.len(),
            tail_digest: hasher.finish(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TurnContinuation {
    ToolCalls,
    Length,
    Retry(RetryFingerprint),
}

struct ActiveTurnState {
    model: String,
    header: String,
    continuation: TurnContinuation,
    updated_at: Instant,
    sequence: u64,
}

impl ActiveTurnState {
    fn ttl(&self) -> Duration {
        match self.continuation {
            TurnContinuation::ToolCalls | TurnContinuation::Length => TURN_STATE_TTL,
            TurnContinuation::Retry(_) => RETRY_TURN_STATE_TTL,
        }
    }

    fn continues(&self, request: &CompletionRequest) -> bool {
        if self.model != request.model.capability_name() {
            return false;
        }
        match self.continuation {
            TurnContinuation::ToolCalls => continues_tool_round(&request.messages),
            TurnContinuation::Length => request
                .messages
                .last()
                .is_some_and(|message| message.role == Role::Developer),
            TurnContinuation::Retry(expected) => {
                let current = RetryFingerprint::from_messages(&request.messages);
                current == expected
                    || (request.messages.len() <= expected.message_count
                        && request
                            .messages
                            .last()
                            .is_some_and(|message| message.role == Role::Developer))
            }
        }
    }
}

/// True when `messages` continues an active tool round or mid-turn compaction,
/// rather than starting a new user turn after a finished or interrupted turn.
fn continues_tool_round(messages: &[Message]) -> bool {
    if messages
        .last()
        .is_some_and(|message| matches!(message.role, Role::Tool | Role::Developer))
    {
        return true;
    }
    messages
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant)
        .is_some_and(|assistant| {
            assistant
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty())
                || message_has_compaction(assistant)
        })
}

#[derive(Default)]
struct TurnStates {
    entries: HashMap<SessionId, ActiveTurnState>,
    next_sequence: u64,
}

impl TurnStates {
    fn prune_expired(&mut self, now: Instant) {
        self.entries
            .retain(|_, state| now.duration_since(state.updated_at) <= state.ttl());
    }

    fn header_for_request(
        &mut self,
        session: &SessionId,
        request: &CompletionRequest,
    ) -> Option<String> {
        let now = Instant::now();
        self.prune_expired(now);
        match self.entries.get(session) {
            Some(state) if state.continues(request) => Some(state.header.clone()),
            Some(_) => {
                self.entries.remove(session);
                None
            }
            None => None,
        }
    }

    fn store(
        &mut self,
        session: SessionId,
        model: String,
        header: String,
        continuation: TurnContinuation,
    ) {
        let now = Instant::now();
        self.prune_expired(now);
        if !self.entries.contains_key(&session) && self.entries.len() >= MAX_TURN_STATES {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, state)| state.sequence)
                .map(|(key, _)| key.clone());
            if let Some(oldest) = oldest {
                self.entries.remove(&oldest);
            }
        }
        self.next_sequence = self.next_sequence.wrapping_add(1);
        self.entries.insert(
            session,
            ActiveTurnState {
                model,
                header,
                continuation,
                updated_at: now,
                sequence: self.next_sequence,
            },
        );
    }

    fn remove(&mut self, session: &SessionId) {
        self.entries.remove(session);
    }
}

/// Records how a response stream ended so intra-turn steps and retries keep sticky routing
/// while completed turns immediately drop it.
struct TurnStateGuard {
    turn_states: Arc<Mutex<TurnStates>>,
    session: Option<SessionId>,
    model: String,
    header: String,
    retry_fingerprint: RetryFingerprint,
}

impl TurnStateGuard {
    fn new(
        turn_states: Arc<Mutex<TurnStates>>,
        session: SessionId,
        model: String,
        header: String,
        retry_fingerprint: RetryFingerprint,
    ) -> Self {
        Self {
            turn_states,
            session: Some(session),
            model,
            header,
            retry_fingerprint,
        }
    }

    fn finish(&mut self, continuation: TurnContinuation) {
        let Some(session) = self.session.take() else {
            return;
        };
        self.turn_states
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .store(
                session,
                std::mem::take(&mut self.model),
                std::mem::take(&mut self.header),
                continuation,
            );
    }

    fn clear(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };
        self.turn_states
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&session);
    }
}

impl Drop for TurnStateGuard {
    fn drop(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };
        self.turn_states
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .store(
                session,
                std::mem::take(&mut self.model),
                std::mem::take(&mut self.header),
                TurnContinuation::Retry(self.retry_fingerprint),
            );
    }
}

pub(crate) fn requires_chat_completions(request: &CompletionRequest) -> bool {
    !request.modalities.is_empty()
        || request.audio_config.is_some()
        || request.image_config.is_some()
        || request.sampling.top_k.is_some()
        || request.sampling.min_p.is_some()
        || request.sampling.presence_penalty.is_some()
        || request.sampling.repetition_penalty.is_some()
        || request
            .messages
            .iter()
            .flat_map(|message| message.parts.iter().flatten())
            .any(|part| {
                matches!(
                    part,
                    ContentPart::Audio { .. }
                        | ContentPart::Video { .. }
                        | ContentPart::VideoUrl { .. }
                )
            })
}

/// The history to compact.
pub(crate) fn compaction_input(request: &CompletionRequest) -> Result<Vec<Value>> {
    let Value::Array(input) = build_request(request)?["input"].take() else {
        bail!("Responses input is not a list");
    };
    Ok(input)
}

/// The request's tool list. Tools of a namespace go in it. With `hosted`,
/// deferred tools are marked to load through the API's own tool search, which
/// shows the model a namespace's name and description until it loads it.
fn tool_list<'a>(tools: impl IntoIterator<Item = &'a ToolDefinition>, hosted: bool) -> Vec<Value> {
    let mut list = Vec::new();
    let mut namespaces: Vec<(&ToolNamespace, Vec<Value>)> = Vec::new();
    for tool in tools {
        let mut function = json!({"type":"function","name":tool.name,"description":tool.description,"parameters":tool.parameters,"strict":false});
        if hosted && tool.deferred {
            function["defer_loading"] = json!(true);
        }
        match tool.namespace.as_ref().filter(|_| hosted) {
            None => list.push(function),
            Some(namespace) => match namespaces
                .iter_mut()
                .find(|(known, _)| known.name == namespace.name)
            {
                Some((_, members)) => members.push(function),
                None => namespaces.push((namespace, vec![function])),
            },
        }
    }
    list.extend(namespaces.into_iter().map(|(namespace, tools)| {
        json!({"type":"namespace","name":namespace.name,"description":namespace.description,"tools":tools})
    }));
    if hosted {
        list.push(json!({"type":"tool_search"}));
    }
    list
}

/// Gives a replayed or rebuilt function call the namespace its tool has now.
/// Calls saved before namespaces carry one the request no longer has.
fn set_namespace(call: &mut Value, tools: &[ToolDefinition], hosted: bool) {
    let namespace = tools
        .iter()
        .find(|tool| call["name"] == tool.name.as_str())
        .and_then(|tool| tool.namespace.as_ref())
        .filter(|_| hosted);
    let Some(fields) = call.as_object_mut() else {
        return;
    };
    match namespace {
        Some(namespace) => fields.insert("namespace".into(), json!(namespace.name)),
        None => fields.remove("namespace"),
    };
}

/// Convert a completion request to a streaming Responses API request.
///
/// Models known to have it load deferred tools through the API's hosted tool
/// search, in place of the request's own `tool_search`. It adds found tools at
/// the end of the context, so the cached prefix stays valid.
pub fn build_request(request: &CompletionRequest) -> Result<Value> {
    build_request_with_summary(request, ReasoningSummary::Auto)
}

/// Convert a completion request to a streaming Responses API request, using
/// `default_summary` when the request does not set [`CompletionRequest::reasoning_summary`].
pub(crate) fn build_request_with_summary(
    request: &CompletionRequest,
    default_summary: ReasoningSummary,
) -> Result<Value> {
    let hosted = crate::deferred::can_hide(&request.tools)
        && Native::of(request.model.capability_name()) == Some(Native::HostedSearch);
    let mut input = Vec::new();
    for message in &request.messages {
        if message.role == Role::Assistant
            && let Some(items) = message
                .reasoning_details
                .native_items(NativeReasoningFormat::Responses)
        {
            for item in items {
                let mut item = item.clone();
                if item["type"] == "function_call" {
                    set_namespace(&mut item, &request.tools, hosted);
                }
                input.push(item);
            }
            continue;
        }
        if message.role == Role::Tool {
            let call_id = message
                .tool_call_id
                .as_deref()
                .context("tool result has no call ID")?;
            input.push(
                json!({"type":"function_call_output", "call_id":call_id, "output":message.content}),
            );
            continue;
        }
        let mut content = Vec::new();
        if !message.content.is_empty() {
            let kind = if message.role == Role::Assistant {
                "output_text"
            } else {
                "input_text"
            };
            content.push(json!({"type":kind,"text":message.content}));
        }
        if let Some(parts) = &message.parts {
            for part in parts {
                content.push(match part {
                    ContentPart::Text { text } => json!({"type":"input_text","text":text}),
                    ContentPart::Image { media_type, data } => json!({"type":"input_image","image_url":format!("data:{media_type};base64,{data}")}),
                    ContentPart::ImageUrl { url } => json!({"type":"input_image","image_url":url}),
                    ContentPart::Document { filename, media_type, data } => json!({"type":"input_file","filename":filename,"file_data":format!("data:{media_type};base64,{data}")}),
                    _ => bail!("This attachment type is not supported by the Responses API provider"),
                });
            }
        }
        if !content.is_empty() {
            let role = if message.role == Role::System {
                "developer".to_owned()
            } else {
                message.role.to_string()
            };
            input.push(json!({"role":role,"content":content}));
        }
        if let Some(calls) = &message.tool_calls {
            for call in calls {
                let mut item = json!({"type":"function_call","call_id":call.id,"name":call.name,"arguments":serde_json::to_string(&call.arguments)?});
                set_namespace(&mut item, &request.tools, hosted);
                input.push(item);
            }
        }
    }
    let tools = if hosted {
        tool_list(
            request
                .tools
                .iter()
                .filter(|tool| tool.name != crate::deferred::TOOL_SEARCH),
            true,
        )
    } else {
        tool_list(
            crate::deferred::visible(&request.messages, &request.tools),
            false,
        )
    };
    let mut body =
        json!({"model":request.model.capability_name(),"input":input,"stream":true,"store":false});
    body["include"] = json!(["reasoning.encrypted_content"]);
    if !tools.is_empty() {
        body["tools"] = json!(tools);
    }
    if request.reasoning.is_on() {
        let summary = request.reasoning_summary.unwrap_or(default_summary);
        body["reasoning"] = json!({
            "effort": request.reasoning.to_string(),
            "summary": summary.to_string(),
        });
    }
    // Routes requests that share a prefix to the same cache.
    if let Some(session) = &request.session_id {
        body["prompt_cache_key"] = json!(session.as_str());
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::serve_one;
    use flashmind_types::{CompletionRequest, Message, ToolCall, ToolDefinition};
    use reqwest::header::{HeaderName, HeaderValue};

    fn example_headers() -> HeaderMap {
        HeaderMap::from_iter([(
            HeaderName::from_static("x-example-client"),
            HeaderValue::from_static("example"),
        )])
    }

    #[test]
    fn usage_reports_reasoning_tokens() {
        let event = json!({"response": {"usage": {
            "input_tokens": 12, "output_tokens": 30, "total_tokens": 42,
            "output_tokens_details": {"reasoning_tokens": 24}
        }}});
        let usage = response_usage(&event).unwrap().unwrap();
        assert_eq!(usage.completion_tokens, 30);
        assert_eq!(usage.reasoning_tokens, 24);
    }

    struct TestToken;

    struct Fallback;

    #[async_trait]
    impl LlmProvider for Fallback {
        fn name(&self) -> &str {
            "openai"
        }
        fn provider(&self) -> Provider {
            Provider::OpenAi
        }
        fn complete(&self, _request: CompletionRequest) -> CompletionStream {
            Box::pin(futures_util::stream::iter(vec![
                Ok(StreamEvent::ContentDelta("fallback".into())),
                Ok(StreamEvent::Finished(FinishReason::Stop)),
            ]))
        }
        fn generate_image(&self, _request: ImageGenRequest) -> CompletionStream {
            Box::pin(futures_util::stream::once(async {
                Ok(StreamEvent::ContentDelta("image".into()))
            }))
        }
    }

    #[async_trait]
    impl AccessTokenSource for TestToken {
        async fn access_token(&self) -> Result<SecretString> {
            Ok("example-token".into())
        }
    }

    #[tokio::test]
    async fn chat_fallback_rejects_opaque_responses_context() {
        let provider = ResponsesProvider::with_api_key("example-key", Arc::new(Fallback));
        let mut snapshot = Message::assistant("");
        snapshot.reasoning_details = ReasoningDetails::native(
            NativeReasoningFormat::Responses,
            vec![json!({"type":"compaction","encrypted_content":"opaque"})],
        );
        let mut request =
            CompletionRequest::new("openai:example-model".parse().unwrap(), vec![snapshot]);
        request.sampling.top_k = Some(5);
        let events = provider.complete(request).collect::<Vec<_>>().await;
        assert!(events[0].is_err());
    }

    #[tokio::test]
    async fn native_compaction_replays_the_entire_canonical_window() {
        let output = json!([
            {"type":"message","role":"user","content":[{"type":"input_text","text":"original task"}]},
            {"type":"compaction","id":"cmp_example","encrypted_content":"opaque","extra":"keep"},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"retained answer","annotations":[]}]}
        ]);
        let endpoint = serve_one(
            200,
            "application/json",
            json!({
                "output":output,"usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}
            })
            .to_string(),
        )
        .await;
        let provider = ResponsesProvider::new(Arc::new(TestToken))
            .with_endpoint(endpoint.url.clone(), example_headers());
        let request = CompletionRequest::new(
            "openai:example-model".parse().unwrap(),
            vec![
                Message::system("original instructions"),
                Message::user("original task"),
                Message::assistant("original answer"),
            ],
        );
        let compacted = provider
            .compact(request, "retain pending work")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(compacted.usage.total_tokens, 15);
        let captured = endpoint.request().await;
        assert!(captured.line.starts_with("POST /responses/compact "));
        assert!(
            captured
                .headers
                .contains("\r\nx-example-client: example\r\n")
        );
        assert_eq!(
            captured.body["instructions"],
            "original instructions\n\nretain pending work"
        );
        assert!(captured.body.get("stream").is_none());
        assert_eq!(captured.body["input"].as_array().unwrap().len(), 2);
        let mut checkpoint = Message::assistant("");
        checkpoint.reasoning_details = compacted.context;
        let request = CompletionRequest::new(
            "openai:example-model".parse().unwrap(),
            vec![
                Message::system("original instructions"),
                checkpoint,
                Message::user("next task"),
            ],
        );
        let body = build_request(&request).unwrap();
        assert_eq!(
            &body["input"].as_array().unwrap()[1..4],
            output.as_array().unwrap()
        );
        assert_eq!(body["input"][4]["content"][0]["text"], "next task");
    }

    #[tokio::test]
    async fn native_compaction_declines_unsupported_routes_and_preserves_real_errors() {
        for status in [400, 404, 501, 401, 500] {
            let endpoint = serve_one(status, "application/json", "{}".into()).await;
            let mut provider = ResponsesProvider::new(Arc::new(TestToken));
            provider.base_url = endpoint.url.clone();
            let request = CompletionRequest::new(
                "openai:example-model".parse().unwrap(),
                vec![Message::user("task")],
            );
            let result = provider.compact(request, "retain state").await;
            if matches!(status, 400 | 404 | 501) {
                assert!(result.unwrap().is_none());
            } else {
                assert!(result.is_err());
            }
            endpoint.request().await;
        }
        assert!(
            parse_compaction(json!({"output":[{"type":"compaction","encrypted_content":""}]}))
                .is_err()
        );
    }

    #[tokio::test]
    async fn encrypted_reasoning_uses_completed_items_and_replays_the_exact_output_order() {
        let output = json!([
            {"type":"reasoning","id":"rs_first","summary":[{"type":"summary_text","text":"Plan"}],"encrypted_content":"opaque-final","extra":"keep"},
            {"type":"message","id":"msg_example","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Checking","annotations":[]}]},
            {"type":"reasoning","id":"rs_second","summary":[],"encrypted_content":"opaque-second"},
            {"type":"function_call","id":"fc_example","call_id":"call_example","name":"lookup","arguments":"{}","status":"completed"}
        ]);
        for snapshot in [false, true] {
            let mut body = String::new();
            let mut event = |data: Value| body.push_str(&format!("data: {data}\n\n"));
            event(
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_first","encrypted_content":"incomplete"}}),
            );
            event(json!({"type":"response.reasoning_summary_text.delta","delta":"Plan"}));
            for index in [0, 1, 2] {
                event(
                    json!({"type":"response.output_item.done","output_index":index,"item":output[index]}),
                );
            }
            event(json!({"type":"response.output_item.added","output_index":3,"item":output[3]}));
            event(
                json!({"type":"response.function_call_arguments.delta","output_index":3,"delta":"{}"}),
            );
            event(json!({"type":"response.output_item.done","output_index":3,"item":output[3]}));
            let mut completed = json!({"type":"response.completed","response":{}});
            if snapshot {
                completed["response"]["output"] = output.clone();
            }
            event(completed);
            let response = crate::sse::tests::response(body, false).await;
            let events = process_response(response).collect::<Vec<_>>().await;
            let mut details = ReasoningDetails::default();
            let mut reasoning = String::new();
            for event in events {
                match event.unwrap() {
                    StreamEvent::ReasoningDetailsDelta(delta) => details.append(delta),
                    StreamEvent::ReasoningDelta(text) => reasoning.push_str(&text),
                    _ => {}
                }
            }
            assert_eq!(reasoning, "Plan");
            assert_eq!(
                details
                    .native_items(NativeReasoningFormat::Responses)
                    .unwrap(),
                output.as_array().unwrap()
            );
            let mut assistant = Message::assistant_with_tool_calls(
                "Checking",
                vec![ToolCall {
                    id: "call_example".into(),
                    name: "lookup".into(),
                    arguments: json!({}),
                }],
            );
            assistant.reasoning_details = details;
            let request = CompletionRequest::new(
                "openai:example-model".parse().unwrap(),
                vec![
                    Message::user("question"),
                    assistant,
                    Message::tool_result("call_example", "evidence"),
                ],
            );
            let body = build_request(&request).unwrap();
            assert_eq!(
                &body["input"].as_array().unwrap()[1..5],
                output.as_array().unwrap()
            );
            assert_eq!(body["input"][5]["call_id"], "call_example");
            assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
        }
    }

    #[tokio::test]
    async fn output_limit_keeps_reasoning_and_usage_when_thinking_consumes_the_budget() {
        let output = json!([{ "type":"reasoning","id":"rs_example","summary":[],"encrypted_content":"opaque" }]);
        let event = json!({"type":"response.incomplete","response":{
            "output":output,"incomplete_details":{"reason":"max_output_tokens"},
            "usage":{"input_tokens":10,"output_tokens":20,"total_tokens":30}
        }});
        let response = crate::sse::tests::response(format!("data: {event}\n\n"), false).await;
        let events = process_response(response).collect::<Vec<_>>().await;
        assert!(events.iter().any(|event| matches!(event, Ok(StreamEvent::ReasoningDetailsDelta(details)) if details.native_items(NativeReasoningFormat::Responses).unwrap() == output.as_array().unwrap())));
        assert!(events.iter().any(|event| matches!(event, Ok(StreamEvent::Usage(usage)) if usage.prompt_tokens == 10 && usage.completion_tokens == 20)));
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Length)))
        ));
    }

    #[tokio::test]
    async fn interrupted_responses_do_not_return_partial_replay_state() {
        let body = "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"id\":\"rs_example\",\"encrypted_content\":\"opaque\"}}\n\n";
        let response = crate::sse::tests::response(body.into(), false).await;
        let events = process_response(response).collect::<Vec<_>>().await;
        assert!(events.last().unwrap().is_err());
        assert!(
            events
                .iter()
                .all(|event| !matches!(event, Ok(StreamEvent::ReasoningDetailsDelta(_))))
        );
    }

    #[test]
    fn request_preserves_tool_calls_and_results() {
        let mut request = CompletionRequest::new(
            "openai:example-model".parse().unwrap(),
            vec![
                Message::user("hello"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![ToolCall {
                        id: "call-1".into(),
                        name: "search".into(),
                        arguments: json!({"q":"test"}),
                    }],
                ),
                Message::tool_result("call-1", "found"),
            ],
        );
        request.tools.push(ToolDefinition {
            name: "search".into(),
            description: "Search".into(),
            parameters: json!({"type":"object"}),
            deferred: false,
            namespace: None,
        });
        let body = build_request(&request).unwrap();
        assert_eq!(body["stream"], true);
        assert_eq!(body["store"], false);
        assert_eq!(body["input"][1]["call_id"], "call-1");
        assert_eq!(body["input"][2]["output"], "found");
        assert_eq!(body["tools"][0]["name"], "search");
    }

    #[test]
    fn hosted_search_loads_namespaced_tools_and_other_models_list_loaded_ones() {
        let mut request = crate::deferred::tests::request("openai:gpt-6-luna");
        let mail = ToolNamespace {
            name: "mail".into(),
            description: "Read and send email".into(),
        };
        request.tools[2].namespace = Some(mail.clone());
        let mut legacy = request.messages[5].clone();
        legacy.reasoning_details = ReasoningDetails::native(
            NativeReasoningFormat::Responses,
            vec![
                json!({"type":"reasoning","id":"rs_1","encrypted_content":"opaque"}),
                json!({"type":"function_call","call_id":"c3","namespace":"flsh","name":"mail","arguments":"{}"}),
            ],
        );
        request.messages[5] = legacy;
        let body = build_request(&request).unwrap();
        assert_eq!(
            body["tools"],
            json!([
                {"type":"function","name":"docs","description":"About docs","parameters":{"type":"object"},"strict":false,"defer_loading":true},
                {"type":"function","name":"hidden","description":"About hidden","parameters":{"type":"object"},"strict":false,"defer_loading":true},
                {"type":"function","name":"read","description":"About read","parameters":{"type":"object"},"strict":false},
                {"type":"namespace","name":"mail","description":"Read and send email","tools":[
                    {"type":"function","name":"mail","description":"About mail","parameters":{"type":"object"},"strict":false,"defer_loading":true}
                ]},
                {"type":"tool_search"},
            ])
        );
        let input = body["input"].as_array().unwrap();
        assert!(input.iter().all(|item| item["type"] != "additional_tools"));
        let replayed = input
            .iter()
            .find(|item| item["call_id"] == "c3" && item["type"] == "function_call")
            .unwrap();
        assert_eq!(replayed["namespace"], "mail");

        let unknown = crate::deferred::tests::request("openai:example-model");
        let unknown = build_request(&unknown).unwrap();
        let names: Vec<_> = unknown["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["read", "tool_search", "docs", "mail"]);
        assert!(!unknown.to_string().contains("defer_loading"));
    }

    #[tokio::test]
    async fn a_hosted_search_without_reasoning_is_kept_for_replay() {
        let output = json!([
            {"type":"tool_search_call","execution":"server","call_id":null,"status":"completed","arguments":{"paths":["mail"]}},
            {"type":"tool_search_output","execution":"server","call_id":null,"status":"completed","tools":[]},
        ]);
        let event = json!({"type":"response.completed","response":{"output":output}});
        let response = crate::sse::tests::response(format!("data: {event}\n\n"), false).await;
        let events = process_response(response).collect::<Vec<_>>().await;
        assert!(events.iter().any(|event| matches!(event, Ok(StreamEvent::ReasoningDetailsDelta(details)) if details.native_items(NativeReasoningFormat::Responses).unwrap() == output.as_array().unwrap())));
    }

    #[test]
    fn image_after_tool_results_is_sent_as_image_input() {
        let request = CompletionRequest::new(
            "openai:example-model".parse().unwrap(),
            vec![
                Message::assistant_with_tool_calls(
                    "",
                    vec![
                        ToolCall {
                            id: "call-1".into(),
                            name: "image_read".into(),
                            arguments: json!({}),
                        },
                        ToolCall {
                            id: "call-2".into(),
                            name: "read".into(),
                            arguments: json!({}),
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
        let body = build_request(&request).unwrap();
        assert_eq!(body["input"][2]["call_id"], "call-1");
        assert_eq!(body["input"][3]["call_id"], "call-2");
        assert_eq!(body["input"][4]["role"], "user");
        assert_eq!(
            body["input"][4]["content"][1],
            json!({
                "type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="
            })
        );
    }

    #[tokio::test]
    async fn lists_visible_models_for_the_plan() {
        let body = r#"{"models":[
            {"slug":"example-model","display_name":"Example","visibility":"list","context_window":272000,"max_context_window":872000},
            {"slug":"small-model","visibility":"list","context_window":128000},
            {"slug":"unknown-model","visibility":"list"},
            {"slug":"hidden-model","visibility":"hide"}
        ]}"#;
        let server = serve_one(200, "application/json", body.into()).await;
        let mut provider = ResponsesProvider::new(Arc::new(TestToken))
            .with_endpoint(format!("{}/v1", server.url), example_headers());
        // Asking for a window fetches the list once and keeps it for the next model.
        let window = async |id: &str| {
            let model = format!("openai:{id}").parse().unwrap();
            provider.context_window(&model).await
        };
        assert_eq!(window("example-model").await, Some(872_000));
        assert_eq!(window("small-model").await, Some(128_000));
        let sent = server.request().await;
        assert!(sent.line.starts_with("GET /v1/models "));
        assert!(sent.headers.contains("authorization: bearer example-token"));
        assert!(sent.headers.contains("\r\nx-example-client: example\r\n"));

        let server = serve_one(200, "application/json", body.into()).await;
        provider.base_url = format!("{}/v1", server.url);
        let models = provider.list_models().await.unwrap();
        let listed: Vec<_> = models
            .iter()
            .map(|model| (model.id.as_str(), model.context_length))
            .collect();
        assert_eq!(
            listed,
            [
                ("example-model", Some(872_000)),
                ("small-model", Some(128_000)),
                ("unknown-model", None),
            ]
        );
    }

    #[tokio::test]
    async fn api_key_chat_uses_responses_and_preserves_generation_options() {
        let data = "data: {\"type\":\"response.completed\"}\n\n";
        let server = serve_one(200, "text/event-stream", data.into()).await;
        let provider = ResponsesProvider::with_api_key("example-api-key", Arc::new(Fallback))
            .with_endpoint(format!("{}/v1", server.url), example_headers());
        let mut request = CompletionRequest::new(
            "openai:example-model".parse().unwrap(),
            vec![Message::user("hello")],
        );
        request.max_tokens = Some(64);
        request.sampling.temperature = Some(rust_decimal::Decimal::new(5, 1));
        let events = provider.complete(request).collect::<Vec<_>>().await;
        let sent = server.request().await;
        assert!(sent.line.starts_with("POST /v1/responses "));
        assert!(
            sent.headers
                .contains("authorization: bearer example-api-key")
        );
        assert!(sent.headers.contains("\r\nx-example-client: example\r\n"));
        assert_eq!(sent.body["max_output_tokens"], 64);
        assert_eq!(sent.body["temperature"], 0.5);
        assert!(matches!(
            &events[0],
            Ok(StreamEvent::Finished(FinishReason::Stop))
        ));
    }

    #[tokio::test]
    async fn unsupported_chat_options_use_existing_provider() {
        let provider = ResponsesProvider::with_api_key("example-api-key", Arc::new(Fallback));
        let mut request = CompletionRequest::new(
            "openai:example-model".parse().unwrap(),
            vec![Message::user("hello")],
        );
        request.sampling.top_k = Some(5);
        let events = provider.complete(request).collect::<Vec<_>>().await;
        assert!(
            matches!(&events[0], Ok(StreamEvent::ContentDelta(content)) if content == "fallback")
        );
        let image = ImageGenRequest {
            model: "example-image".into(),
            prompt: "draw".into(),
            size: None,
            aspect_ratio: None,
            quality: None,
            style: None,
            n: None,
            input_references: Vec::new(),
            output_format: None,
        };
        let events = provider.generate_image(image).collect::<Vec<_>>().await;
        assert!(matches!(&events[0], Ok(StreamEvent::ContentDelta(content)) if content == "image"));
    }

    #[test]
    fn session_id_becomes_prompt_cache_key() {
        let request = CompletionRequest::new(
            "openai:example-model".parse().unwrap(),
            vec![Message::user("hello")],
        );
        assert!(
            build_request(&request)
                .unwrap()
                .get("prompt_cache_key")
                .is_none()
        );
        let request = request.with_session_id(
            "example-session"
                .parse::<flashmind_types::SessionId>()
                .unwrap(),
        );
        assert_eq!(
            build_request(&request).unwrap()["prompt_cache_key"],
            "example-session"
        );
    }

    #[tokio::test]
    async fn streaming_requires_completed_event() {
        for completed in [false, true] {
            let mut data =
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n"
                    .to_string();
            if completed {
                data.push_str("data: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"type\":\"function_call\",\"call_id\":\"call-1\",\"name\":\"search\"}}\n\n");
                data.push_str("data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":2,\"delta\":\"{}\"}\n\n");
                data.push_str("data: {\"type\":\"response.completed\"}\n\n");
            }
            let server = serve_one(200, "text/event-stream", data).await;
            let mut provider = ResponsesProvider::new(Arc::new(TestToken));
            provider.base_url = format!("{}/v1", server.url);
            let request = CompletionRequest::new(
                "openai:example-model".parse().unwrap(),
                vec![Message::system("instructions"), Message::user("hello")],
            );
            let events = provider.complete(request).collect::<Vec<_>>().await;
            let sent = server.request().await;
            assert!(sent.line.starts_with("POST /v1/responses "));
            assert!(sent.headers.contains("authorization: bearer example-token"));
            assert_eq!(sent.body["input"][0]["role"], "developer");
            assert!(sent.body.get("max_output_tokens").is_none());
            assert!(matches!(&events[0], Ok(StreamEvent::ContentDelta(text)) if text == "hello"));
            assert_eq!(events.last().unwrap().is_ok(), completed);
            if completed {
                assert!(matches!(
                    &events[1],
                    Ok(StreamEvent::ToolCallStart { index: 0, .. })
                ));
                assert!(matches!(
                    &events[2],
                    Ok(StreamEvent::ToolCallDelta { index: 0, .. })
                ));
            }
        }
    }

    #[test]
    fn reasoning_summary_uses_request_override_or_provider_default() {
        let mut request = CompletionRequest::new(
            "openai:example-model".parse().unwrap(),
            vec![Message::user("hello")],
        );
        request.reasoning = flashmind_types::ReasoningLevel::High;
        assert_eq!(
            build_request(&request).unwrap()["reasoning"],
            json!({"effort": "high", "summary": "auto"})
        );
        assert_eq!(
            build_request_with_summary(&request, ReasoningSummary::Concise).unwrap()["reasoning"],
            json!({"effort": "high", "summary": "concise"})
        );

        let detailed = request.with_reasoning_summary(ReasoningSummary::Detailed);
        assert_eq!(
            build_request(&detailed).unwrap()["reasoning"],
            json!({"effort": "high", "summary": "detailed"})
        );
        assert_eq!(
            build_request_with_summary(&detailed, ReasoningSummary::Concise).unwrap()["reasoning"],
            json!({"effort": "high", "summary": "detailed"})
        );
    }

    #[tokio::test]
    async fn multiple_reasoning_summary_parts_and_items_separate_without_gluing() {
        let mut body = String::new();
        let mut event = |data: Value| body.push_str(&format!("data: {data}\n\n"));
        event(
            json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1"}}),
        );
        event(
            json!({"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":""}}),
        );
        event(
            json!({"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"**Step "}),
        );
        event(
            json!({"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"one**"}),
        );
        event(
            json!({"type":"response.reasoning_summary_text.done","output_index":0,"summary_index":0,"text":"**Step one**"}),
        );
        event(
            json!({"type":"response.reasoning_summary_part.done","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":"**Step one**"}}),
        );
        event(
            json!({"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":1,"part":{"type":"summary_text","text":""}}),
        );
        event(
            json!({"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":1,"delta":"**Step two**\n"}),
        );
        event(
            json!({"type":"response.reasoning_summary_part.done","output_index":0,"summary_index":1,"part":{"type":"summary_text","text":"**Step two**\n"}}),
        );
        event(
            json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque1"}}),
        );
        event(
            json!({"type":"response.output_item.added","output_index":1,"item":{"type":"reasoning","id":"rs_2"}}),
        );
        event(
            json!({"type":"response.reasoning_summary_part.added","output_index":1,"summary_index":0,"part":{"type":"summary_text","text":""}}),
        );
        event(
            json!({"type":"response.reasoning_summary_text.delta","output_index":1,"summary_index":0,"delta":"**Step three**"}),
        );
        event(
            json!({"type":"response.reasoning_summary_part.done","output_index":1,"summary_index":0,"part":{"type":"summary_text","text":"**Step three**"}}),
        );
        event(
            json!({"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","id":"rs_2","summary":[],"encrypted_content":"opaque2"}}),
        );
        event(json!({"type":"response.completed","response":{"id":"gen-example","output":[]}}));

        let response = crate::sse::tests::response(body, false).await;
        let mut generation_id = None;
        let mut reasoning = String::new();
        {
            let stream = tracked_response_stream(
                response,
                &mut generation_id,
                crate::sse::DEFAULT_STREAM_START_TIMEOUT,
                crate::sse::DEFAULT_STREAM_IDLE_TIMEOUT,
            );
            futures_util::pin_mut!(stream);
            while let Some(event) = stream.next().await {
                if let StreamEvent::ReasoningDelta(delta) = event.unwrap() {
                    reasoning.push_str(&delta);
                }
            }
        }
        assert_eq!(reasoning, "**Step one**\n\n**Step two**\n\n**Step three**");
        assert_eq!(generation_id.as_deref(), Some("gen-example"));
    }

    #[test]
    fn usage_reads_openrouter_metadata_provider_cost_and_cache_writes() {
        let event = json!({"response": {
            "model": "openai/example-model",
            "openrouter_metadata": {
                "endpoints": {
                    "available": [
                        {"provider": "Azure", "selected": false},
                        {"provider": "OpenAI", "selected": true}
                    ]
                }
            },
            "usage": {
                "input_tokens": 100,
                "output_tokens": 40,
                "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20},
                "output_tokens_details": {"reasoning_tokens": 25},
                "cost": 0.00125
            }
        }});
        let usage = response_usage(&event).unwrap().unwrap();
        assert_eq!(
            usage.response_model.as_deref(),
            Some("openai/example-model")
        );
        assert_eq!(usage.provider.as_deref(), Some("OpenAI"));
        assert_eq!(usage.billed_usd, Some("0.00125".parse().unwrap()));
        assert_eq!(usage.total_tokens, 140);
        assert_eq!(usage.cache_read_tokens, 30);
        assert_eq!(usage.cache_creation_tokens, 20);
        assert_eq!(usage.reasoning_tokens, 25);
    }

    #[tokio::test]
    async fn content_filter_incomplete_maps_to_content_filtered_error() {
        let body = "data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"content_filter\"}}}\n\n";
        let response = crate::sse::tests::response(body.into(), false).await;
        let events = process_response(response).collect::<Vec<_>>().await;
        let error = events.last().unwrap().as_ref().unwrap_err();
        assert_eq!(
            error.downcast_ref::<LlmError>().unwrap().kind,
            LlmErrorKind::ContentFiltered
        );
    }

    #[tokio::test(start_paused = true)]
    async fn an_unreachable_provider_can_be_tried_again() {
        let mut provider = ResponsesProvider::new(Arc::new(TestToken));
        provider.base_url = crate::test_server::refused_url().await;
        crate::test_server::assert_unreachable(&provider, "openai:example-model").await;
    }

    #[tokio::test]
    async fn sticky_turn_headers_stay_within_one_turn_and_reset_between_turns() {
        let tool_reply = concat!(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,",
            "\"item\":{\"type\":\"function_call\",\"call_id\":\"call-1\",\"name\":\"lookup\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{}\"}\n\n",
            "data: {\"type\":\"response.completed\"}\n\n"
        )
        .to_owned();
        let stop_reply = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"done\"}\n\n",
            "data: {\"type\":\"response.completed\"}\n\n"
        )
        .to_owned();
        let server = crate::test_server::serve(vec![
            (
                200,
                "text/event-stream",
                vec![("x-codex-turn-state", "turn-one-token")],
                tool_reply,
            ),
            (
                200,
                "text/event-stream",
                vec![("x-codex-turn-state", "ignored-replacement")],
                stop_reply.clone(),
            ),
            (
                200,
                "text/event-stream",
                vec![("x-codex-turn-state", "turn-two-token")],
                stop_reply,
            ),
        ])
        .await;

        let mut provider = ResponsesProvider::new(Arc::new(TestToken));
        provider.base_url = format!("{}/v1", server.url);
        let model: Model = "openai:example-model".parse().unwrap();
        let session: SessionId = "chat-alpha".parse().unwrap();

        let step_one = CompletionRequest::new(model.clone(), vec![Message::user("check status")])
            .with_session_id(session.clone());
        let events = provider.complete(step_one).collect::<Vec<_>>().await;
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::ToolCalls)))
        ));

        let step_two = CompletionRequest::new(
            model.clone(),
            vec![
                Message::user("check status"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![ToolCall {
                        id: "call-1".into(),
                        name: "lookup".into(),
                        arguments: json!({}),
                    }],
                ),
                Message::tool_result("call-1", "all green"),
            ],
        )
        .with_session_id(session.clone());
        let events = provider.complete(step_two).collect::<Vec<_>>().await;
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        let next_turn = CompletionRequest::new(
            model,
            vec![
                Message::user("check status"),
                Message::assistant("done"),
                Message::user("next question"),
            ],
        )
        .with_session_id(session);
        let events = provider.complete(next_turn).collect::<Vec<_>>().await;
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        let requests = server.requests().await;
        assert_eq!(requests.len(), 3);
        for sent in &requests {
            assert!(sent.headers.contains("\r\nsession-id: chat-alpha\r\n"));
            assert_eq!(sent.body["prompt_cache_key"], "chat-alpha");
        }
        assert!(!requests[0].headers.contains("x-codex-turn-state:"));
        assert!(
            requests[1]
                .headers
                .contains("\r\nx-codex-turn-state: turn-one-token\r\n")
        );
        assert!(!requests[2].headers.contains("x-codex-turn-state:"));
    }

    #[tokio::test]
    async fn sticky_turn_headers_clear_on_cancelled_tool_turn_or_model_switch_and_keep_retries() {
        let tool_reply = concat!(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,",
            "\"item\":{\"type\":\"function_call\",\"call_id\":\"call-1\",\"name\":\"lookup\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{}\"}\n\n",
            "data: {\"type\":\"response.completed\"}\n\n"
        )
        .to_owned();
        let broken_reply =
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"part\"}\n\n".to_owned();
        let stop_reply = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n",
            "data: {\"type\":\"response.completed\"}\n\n"
        )
        .to_owned();
        let server = crate::test_server::serve(vec![
            (
                200,
                "text/event-stream",
                vec![("x-codex-turn-state", "cancelled-turn-token")],
                tool_reply.clone(),
            ),
            (
                200,
                "text/event-stream",
                vec![("x-codex-turn-state", "retry-turn-token")],
                broken_reply,
            ),
            (200, "text/event-stream", Vec::new(), stop_reply.clone()),
            (
                200,
                "text/event-stream",
                vec![("x-codex-turn-state", "switch-model-token")],
                tool_reply,
            ),
            (200, "text/event-stream", Vec::new(), stop_reply),
        ])
        .await;

        let mut provider = ResponsesProvider::new(Arc::new(TestToken));
        provider.base_url = format!("{}/v1", server.url);
        let model_a: Model = "openai:model-a".parse().unwrap();
        let model_b: Model = "openai:model-b".parse().unwrap();
        let session: SessionId = "chat-beta".parse().unwrap();

        // 1. Start a tool turn, then cancel it and start a fresh user turn.
        let _ = provider
            .complete(
                CompletionRequest::new(model_a.clone(), vec![Message::user("first")])
                    .with_session_id(session.clone()),
            )
            .collect::<Vec<_>>()
            .await;

        // 2. Fresh turn after cancellation must NOT send cancelled-turn-token;
        //    this response breaks mid-stream so the immediate retry DOES reuse retry-turn-token.
        let fresh_prompt = vec![
            Message::user("first"),
            Message::assistant("User interrupted the task"),
            Message::user("second"),
        ];
        let broken = provider
            .complete(
                CompletionRequest::new(model_a.clone(), fresh_prompt.clone())
                    .with_session_id(session.clone()),
            )
            .collect::<Vec<_>>()
            .await;
        assert!(broken.last().unwrap().is_err());

        // 3. Retry of the exact broken turn reuses retry-turn-token and finishes with Stop.
        let retried = provider
            .complete(
                CompletionRequest::new(model_a.clone(), fresh_prompt)
                    .with_session_id(session.clone()),
            )
            .collect::<Vec<_>>()
            .await;
        assert!(matches!(
            retried.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        // 4. Start a tool turn on model-a, then switch to model-b mid-turn: model-b gets no stale token.
        let _ = provider
            .complete(
                CompletionRequest::new(model_a, vec![Message::user("third")])
                    .with_session_id(session.clone()),
            )
            .collect::<Vec<_>>()
            .await;
        let switched = provider
            .complete(
                CompletionRequest::new(
                    model_b,
                    vec![
                        Message::user("third"),
                        Message::assistant_with_tool_calls(
                            "",
                            vec![ToolCall {
                                id: "call-1".into(),
                                name: "lookup".into(),
                                arguments: json!({}),
                            }],
                        ),
                        Message::tool_result("call-1", "done"),
                    ],
                )
                .with_session_id(session),
            )
            .collect::<Vec<_>>()
            .await;
        assert!(matches!(
            switched.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        let requests = server.requests().await;
        assert_eq!(requests.len(), 5);
        assert!(!requests[0].headers.contains("x-codex-turn-state:"));
        assert!(!requests[1].headers.contains("x-codex-turn-state:"));
        assert!(
            requests[2]
                .headers
                .contains("\r\nx-codex-turn-state: retry-turn-token\r\n")
        );
        assert!(!requests[3].headers.contains("x-codex-turn-state:"));
        assert!(!requests[4].headers.contains("x-codex-turn-state:"));
    }
}
