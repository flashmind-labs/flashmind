//! Shared SSE (Server-Sent Events) stream processing logic for OpenAI-compatible
//! providers, including **OpenRouter**, **OpenAI**, **vLLM**, and **LiteLLM**.
//!
//! These providers all speak the same streaming wire protocol: each SSE event carries
//! a JSON [`StreamChunk`] whose fields may be partial deltas rather than complete
//! values. This module parses those chunks into provider-agnostic [`StreamEvent`]
//! enums that downstream code can handle uniformly.
//!
//! **Note:** Anthropic and Ollama use entirely different streaming formats and each
//! has its own dedicated parser; this module is *only* for the OpenAI-compatible
//! protocol family.

use std::time::Duration;

use async_stream::stream;
use bytes::Bytes;
use eventsource_stream::{Event, EventStreamError, Eventsource};
use futures_util::{Stream, StreamExt};

use crate::wire_types::{StreamChunk, StreamToolCallDelta};
use flashmind_types::{
    FinishReason, LlmError, LlmErrorKind, Model, ProviderUnreachable, StreamEvent, TokenUsage,
};
use url::{Host, Url};

/// How long a stream may wait before answer or tool output begins (reset by reasoning chunks).
pub(crate) const DEFAULT_STREAM_START_TIMEOUT: Duration = Duration::from_secs(600);
/// How long a stream may go quiet once answer or tool output has started.
pub(crate) const DEFAULT_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(180);
/// How long a Gemini stream may wait before answer or tool output begins (reset by reasoning chunks).
pub(crate) const GEMINI_STREAM_START_TIMEOUT: Duration = Duration::from_secs(1_200);
/// How long a Gemini stream may go quiet once answer or tool output has started.
pub(crate) const GEMINI_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(600);

/// Resolve `(start_timeout, idle_timeout)` for `model` with optional explicit overrides.
pub(crate) fn stream_timeouts_for_model(
    model: &Model,
    start_override: Option<Duration>,
    idle_override: Option<Duration>,
) -> (Duration, Duration) {
    let (default_start, default_idle) = if model.is_gemini() {
        (GEMINI_STREAM_START_TIMEOUT, GEMINI_STREAM_IDLE_TIMEOUT)
    } else {
        (DEFAULT_STREAM_START_TIMEOUT, DEFAULT_STREAM_IDLE_TIMEOUT)
    };
    let idle = idle_override.unwrap_or(default_idle);
    let start = start_override.unwrap_or_else(|| default_start.max(idle));
    (start, idle)
}

/// Tracks stream liveness across reasoning bursts and answer streaming.
///
/// Reasoning deltas reset `last_progress` while keeping the `start` deadline,
/// so bursty thinking traces do not drop to the shorter `idle` deadline before
/// content or tool output begins.
pub(crate) struct StreamWatchdog {
    start: Duration,
    idle: Duration,
    last_progress: tokio::time::Instant,
    answer_started: bool,
}

impl StreamWatchdog {
    pub(crate) fn new(start: Duration, idle: Duration) -> Self {
        Self {
            start,
            idle,
            last_progress: tokio::time::Instant::now(),
            answer_started: false,
        }
    }

    pub(crate) fn answer_started(&self) -> bool {
        self.answer_started
    }

    pub(crate) fn current_timeout(&self) -> Duration {
        if self.answer_started {
            self.idle
        } else {
            self.start
        }
    }

    pub(crate) fn record_reasoning(&mut self) {
        self.last_progress = tokio::time::Instant::now();
    }

    pub(crate) fn record_answer(&mut self) {
        self.last_progress = tokio::time::Instant::now();
        self.answer_started = true;
    }

    pub(crate) fn record_event(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::Usage(_) => {}
            StreamEvent::ReasoningDelta(_) | StreamEvent::ReasoningDetailsDelta(_) => {
                self.record_reasoning();
            }
            _ => self.record_answer(),
        }
    }

    pub(crate) async fn timeout<T>(
        &self,
        fut: impl std::future::Future<Output = T>,
    ) -> Result<T, LlmError> {
        let timeout = self.current_timeout();
        let Some(deadline) = self.last_progress.checked_add(timeout) else {
            return Err(LlmError::new(
                LlmErrorKind::Other,
                "LLM stream timeout is too large",
            ));
        };
        match tokio::time::timeout_at(deadline, fut).await {
            Ok(item) => Ok(item),
            Err(_) => {
                let phase = if self.answer_started {
                    "idle"
                } else {
                    "startup"
                };
                Err(LlmError::new(
                    LlmErrorKind::StreamError,
                    format!(
                        "LLM stream {phase} timeout: no output for {} seconds",
                        timeout.as_secs_f64()
                    ),
                ))
            }
        }
    }

    pub(crate) async fn next<T, S: Stream<Item = T> + Unpin>(
        &self,
        stream: &mut S,
    ) -> Result<Option<T>, LlmError> {
        self.timeout(stream.next()).await
    }
}

pub(crate) fn chunk_error(chunk: &StreamChunk) -> Option<LlmError> {
    let Some(error) = chunk.error.as_ref() else {
        return chunk
            .choices
            .iter()
            .any(|choice| choice.finish_reason.as_deref() == Some("error"))
            .then(|| {
                LlmError::new(
                    LlmErrorKind::StreamError,
                    "Provider ended stream with finish_reason=error",
                )
            });
    };
    let raw = error
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get("raw"))
        .map(|raw| match raw {
            serde_json::Value::String(raw) => format!(" ({raw})"),
            raw => format!(" ({raw})"),
        })
        .unwrap_or_default();
    let mut classified = LlmError::classify(format!(
        "LLM provider stream error ({}): {}{raw}",
        error.code.as_ref().unwrap_or(&serde_json::Value::Null),
        error.message,
    ));
    // Without a status the failure is the stream's; HTTP retries cannot see
    // rate limits delivered inside a successful response.
    if matches!(
        classified.kind,
        LlmErrorKind::Other | LlmErrorKind::RateLimited
    ) {
        classified.kind = LlmErrorKind::StreamError;
    }
    Some(classified)
}

pub(crate) fn stream_error_code(chunk: &StreamChunk) -> Option<&str> {
    let code = chunk.error.as_ref()?.code.as_ref()?.as_str()?;
    // Provider messages and arbitrary metadata may contain request data or credentials.
    Some(match code {
        "server_error"
        | "rate_limit_exceeded"
        | "rate_limit_error"
        | "context_length_exceeded"
        | "invalid_request_error"
        | "insufficient_quota" => code,
        _ => "other",
    })
}

pub(crate) fn stream_error_kind<E>(error: &EventStreamError<E>) -> &'static str {
    match error {
        EventStreamError::Transport(_) => "transport",
        EventStreamError::Parser(_) => "parser",
        EventStreamError::Utf8(_) => "utf8",
    }
}

/// A stream chunk that carries a policy refusal instead of an answer.
///
/// Anthropic-backed routes return the refusal text in `delta.refusal` with
/// `finish_reason = "content_filter"` and no usage block, which otherwise looks
/// exactly like an empty response. Classifying it separately keeps it out of the
/// interrupted-stream retry path, where it would repeat until the retry budget
/// ran out.
pub(crate) fn chunk_refusal(chunk: &StreamChunk) -> Option<LlmError> {
    let refusal = chunk
        .choices
        .iter()
        .find_map(|choice| choice.delta.refusal.as_deref())?;
    Some(LlmError::new(
        LlmErrorKind::ContentFiltered,
        format!("Provider refused the request: {refusal}"),
    ))
}

/// A stream that ended on `finish_reason = "content_filter"` without saying why.
pub(crate) fn content_filter_error(finish_reason: FinishReason) -> Option<LlmError> {
    (finish_reason == FinishReason::ContentFilter).then(|| {
        LlmError::new(
            LlmErrorKind::ContentFiltered,
            "Provider filtered the response (finish_reason=content_filter)",
        )
    })
}

/// Tracks streaming tool call state across multiple SSE deltas so that the caller
/// receives structured, deduplicated events.
///
/// In the OpenAI streaming protocol, a single logical tool call is delivered across
/// several chunks: one delta may carry the `id`, another the `name`, and subsequent
/// ones carry incremental `arguments`.  This tracker accumulates those fragments so
/// we can emit a proper [`StreamEvent::ToolCallStart`] exactly once, followed by
/// argument-delta events as they arrive.
///
/// # Internal representation
///
/// The `calls` vector holds one entry per tool-call index, where each entry is the
/// tuple `(id: String, name: String, start_emitted: bool)`.  The `start_emitted`
/// flag guards against duplicate [`StreamEvent::ToolCallStart`] events — it is set
/// to `true` immediately after the first such event is emitted for that index.
#[derive(Default)]
pub struct ToolCallTracker {
    /// (id, name, start_emitted) for each tool call index.
    calls: Vec<(String, String, bool)>,
}

impl ToolCallTracker {
    /// Process a single tool-call delta and return the [`StreamEvent`]s to yield.
    ///
    /// The `delta` argument is one entry from `choice.delta.tool_calls` inside an SSE
    /// chunk.  Because fields arrive piecemeal, this method accumulates `id`, `name`,
    /// and `arguments` across calls before emitting events.
    ///
    /// # Returns
    ///
    /// A (possibly empty) list of [`StreamEvent`] variants:
    /// - **0** — if no new arguments arrived and the start event was already emitted
    /// - **1** — typically just a [`StreamEvent::ToolCallDelta`] with arguments, or
    ///   only a [`StreamEvent::ToolCallStart`] if we just received both `id` and
    ///   `name` but no arguments yet
    /// - **2+** — a start event *and* one or more argument deltas in the same call
    ///
    /// # Index handling
    ///
    /// The delta's `index` field defaults to `0` when absent (single-tool-call
    /// requests often omit it).
    pub fn process_delta(&mut self, delta: &StreamToolCallDelta) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        let idx = delta.index.unwrap_or(0);

        // Grow state tracker as needed
        while self.calls.len() <= idx {
            self.calls.push((String::new(), String::new(), false));
        }

        // Update id and name
        if let Some(ref id) = delta.id {
            self.calls[idx].0.clone_from(id);
        }
        if let Some(ref func) = delta.function
            && let Some(ref name) = func.name
        {
            self.calls[idx].1.clone_from(name);
        }

        // Emit start event once we have both id and name
        let (ref id, ref name, ref mut emitted) = self.calls[idx];
        if !*emitted && !id.is_empty() && !name.is_empty() {
            events.push(StreamEvent::ToolCallStart {
                index: idx,
                id: id.clone(),
                name: name.clone(),
            });
            *emitted = true;
        }

        // Emit argument deltas
        if let Some(ref func) = delta.function
            && let Some(ref args) = func.arguments
            && !args.is_empty()
        {
            events.push(StreamEvent::ToolCallDelta {
                index: idx,
                arguments: args.clone(),
            });
        }

        events
    }
}

/// Process a single SSE JSON chunk into provider-agnostic [`StreamEvent`]s.
///
/// Parses every field in the [`StreamChunk`] — content deltas, reasoning deltas,
/// tool-call deltas, and usage information — and converts them into a uniform list
/// of [`StreamEvent`] variants that downstream code can handle regardless of which
/// OpenAI-compatible provider produced the stream.
///
/// # Arguments
///
/// * `chunk` — The deserialized SSE chunk from the wire.
/// * `tracker` — A **mutable** reference to a [`ToolCallTracker`].  It is mutable
///   because tool-call state must persist across chunks (the `id`, `name`, and
///   incremental arguments arrive separately), so the tracker mutates its internal
///   buffers as each new delta flows through.
///
/// # Returns
///
/// `(events, finish_reason)` where:
/// - `events` is a `Vec<StreamEvent>` containing everything emitted from this chunk
/// - `finish_reason` is `Some` only on the final chunk; the raw string from the API
///   is parsed via [`str::parse`] with a fallback to [`FinishReason::Stop`] for any
///   unrecognized value
pub(crate) fn process_chunk(
    chunk: &StreamChunk,
    tracker: &mut ToolCallTracker,
) -> (Vec<StreamEvent>, Option<FinishReason>) {
    let mut events = Vec::new();
    let mut finish = None;

    // Yield usage if present
    if let Some(ref u) = chunk.usage {
        tracing::debug!(
            prompt_tokens = u.prompt_tokens,
            completion_tokens = u.completion_tokens,
            "SSE chunk: usage"
        );
        let details = u.prompt_tokens_details.as_ref();
        let cached = details
            .and_then(|d| d.cached_tokens)
            .or(u.prompt_cache_hit_tokens)
            .or(u.cached_tokens)
            .unwrap_or(0);
        let written = details
            .and_then(|d| d.cache_write_tokens.or(d.cache_creation_input_tokens))
            .unwrap_or(0);
        events.push(StreamEvent::Usage(TokenUsage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
            cache_read_tokens: cached,
            cache_creation_tokens: written,
            // These APIs do not report the cache lifetime.
            cache_creation_1h_tokens: 0,
            reasoning_tokens: u
                .completion_tokens_details
                .as_ref()
                .and_then(|d| d.reasoning_tokens)
                .unwrap_or(0),
            billed_usd: u.cost,
            response_model: chunk.model.clone(),
            provider: chunk.provider.clone(),
        }));
    }

    for choice in chunk.choices.iter() {
        // Reasoning delta
        if let Some(ref reasoning) = choice.delta.reasoning
            && !reasoning.is_empty()
        {
            events.push(StreamEvent::ReasoningDelta(reasoning.clone()));
        }
        if !choice.delta.reasoning_details.is_empty() {
            if choice.delta.reasoning.as_ref().is_none_or(String::is_empty) {
                let text = choice.delta.reasoning_details.text();
                if !text.is_empty() {
                    events.push(StreamEvent::ReasoningDelta(text));
                }
            }
            events.push(StreamEvent::ReasoningDetailsDelta(
                choice.delta.reasoning_details.clone(),
            ));
        }

        // Content delta
        if let Some(ref content) = choice.delta.content
            && !content.is_empty()
        {
            events.push(StreamEvent::ContentDelta(content.clone()));
        }

        // Tool call deltas
        if let Some(ref tc_deltas) = choice.delta.tool_calls {
            for tc_delta in tc_deltas {
                events.extend(tracker.process_delta(tc_delta));
            }
        }

        // Audio output delta
        if let Some(ref audio) = choice.delta.audio
            && let Some(ref data) = audio.data
            && !data.is_empty()
        {
            use base64::Engine;
            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(data) {
                events.push(StreamEvent::AudioDelta {
                    data: bytes,
                    format: audio.format.clone().unwrap_or_else(|| "pcm16".into()),
                });
            }
        }

        // Generated images inside delta (OpenAI image models)
        if let Some(ref images) = choice.delta.images {
            extract_images(images, &mut events);
        }

        // Capture finish reason
        if let Some(ref reason) = choice.finish_reason {
            finish = Some(reason.parse().unwrap_or(FinishReason::Stop));
        }
    }

    // Generated images at top level
    if let Some(ref images) = chunk.images {
        extract_images(images, &mut events);
    }

    (events, finish)
}

/// Extract generated images from a slice of [`StreamImage`]s, pushing
/// [`StreamEvent::FileAttachment`] events for each valid data URL found.
fn extract_images(images: &[crate::wire_types::StreamImage], events: &mut Vec<StreamEvent>) {
    for img in images {
        if let Some(url) = img.data_url()
            && let Some((media_type, data)) = parse_data_url(url)
        {
            events.push(StreamEvent::FileAttachment {
                filename: String::new(),
                media_type,
                data,
            });
        }
    }
}

/// Parse a `data:<media_type>;base64,<data>` URL into `(media_type, decoded_bytes)`.
fn parse_data_url(url: &str) -> Option<(String, Vec<u8>)> {
    use base64::Engine;
    let url = url.strip_prefix("data:")?;
    let (meta, b64) = url.split_once(',')?;
    let media_type = meta.strip_suffix(";base64")?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
    Some((media_type.to_string(), bytes))
}

/// Process SSE stream and yield events.
pub(crate) fn process_sse_stream(
    response: reqwest::Response,
    start_timeout: Duration,
    idle_timeout: Duration,
) -> impl Stream<Item = anyhow::Result<StreamEvent>> {
    stream! {
        let mut generation_id = None;
        for await event in tracked_sse_stream(response, &mut generation_id, start_timeout, idle_timeout) {
            yield event;
        }
    }
}

pub(crate) fn tracked_sse_stream(
    response: reqwest::Response,
    generation_id: &mut Option<String>,
    start_timeout: Duration,
    idle_timeout: Duration,
) -> impl Stream<Item = anyhow::Result<StreamEvent>> {
    *generation_id = response
        .headers()
        .get("x-generation-id")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    tracing::debug!(
        status = %response.status(),
        content_type = ?response.headers().get("content-type"),
        "Starting SSE stream processing"
    );
    process_sse_events(
        server_events(response.bytes_stream()),
        generation_id,
        start_timeout,
        idle_timeout,
    )
}

/// The events of an SSE body. Passes the body on without its byte order mark,
/// at which `eventsource_stream` 0.2.3 panics (RUSTSEC-2026-0733).
pub(crate) fn server_events<E>(
    body: impl Stream<Item = Result<Bytes, E>>,
) -> impl Stream<Item = Result<Event, EventStreamError<E>>> {
    const MARK: &[u8] = "\u{feff}".as_bytes();
    stream! {
        futures_util::pin_mut!(body);
        // The start of the body, while it can still be part of a mark.
        let mut start = Some(Vec::new());
        while let Some(chunk) = body.next().await {
            let (Some(held), Ok(bytes)) = (&mut start, &chunk) else {
                yield chunk;
                continue;
            };
            held.extend_from_slice(bytes);
            while held.starts_with(MARK) {
                held.drain(..MARK.len());
            }
            if !MARK.starts_with(held) {
                yield Ok(Bytes::from(std::mem::take(held)));
                start = None;
            }
        }
    }
    .eventsource()
}

pub(crate) fn process_sse_events(
    sse_stream: impl Stream<Item = Result<Event, EventStreamError<reqwest::Error>>>,
    generation_id: &mut Option<String>,
    start_timeout: Duration,
    idle_timeout: Duration,
) -> impl Stream<Item = anyhow::Result<StreamEvent>> {
    stream! {
        let started = tokio::time::Instant::now();
        futures_util::pin_mut!(sse_stream);
        let mut tracker = ToolCallTracker::default();
        let mut finish_reason = FinishReason::Stop;
        let mut response_model = None;
        let mut upstream = None;
        let mut event_count: u32 = 0;
        let mut error_count: u32 = 0;
        let mut json_errors: u32 = 0;
        let mut got_done = false;
        let mut finish_received = false;
        let mut output_events: usize = 0;
        let mut transport_error = None;
        let mut watchdog = StreamWatchdog::new(start_timeout, idle_timeout);

        loop {
            let event_result = match watchdog.next(&mut sse_stream).await {
                Ok(Some(event)) => event,
                Ok(None) => break,
                Err(error) => {
                    tracing::warn!(
                        event_count,
                        output_events,
                        generation_id,
                        waiting_for_output = !watchdog.answer_started(),
                        elapsed_ms = started.elapsed().as_millis(),
                        timeout_secs = watchdog.current_timeout().as_secs_f64(),
                        "LLM stream timed out"
                    );
                    crate::http::renew_streaming_connections();
                    yield Err(error.into());
                    return;
                }
            };
            let event = match event_result {
                Ok(e) => e,
                Err(e) => {
                    error_count += 1;
                    // Classify error type for better debugging
                    let error_kind = stream_error_kind(&e);
                    tracing::warn!(
                        kind = error_kind,
                        event_count,
                        error_count,
                        generation_id,
                        elapsed_ms = started.elapsed().as_millis(),
                        "SSE stream error"
                    );
                    // A transport error means the connection is dead.
                    if let EventStreamError::Transport(error) = e {
                        crate::http::renew_streaming_connections();
                        transport_error = Some(anyhow::Error::new(error));
                        break;
                    }
                    continue;
                }
            };

            event_count += 1;

            if event.data == "[DONE]" {
                got_done = true;
                tracing::debug!(event_count, "SSE stream completed normally");
                break;
            }

            let mut chunk: StreamChunk = match serde_json::from_str(&event.data) {
                Ok(c) => c,
                Err(e) => {
                    json_errors += 1;
                    tracing::warn!(
                        kind = ?e.classify(),
                        line = e.line(),
                        column = e.column(),
                        bytes = event.data.len(),
                        event_count,
                        generation_id,
                        "Failed to parse SSE chunk JSON"
                    );
                    continue;
                }
            };

            if let Some(model) = &chunk.model {
                if response_model.as_ref() != Some(model) {
                    response_model = Some(model.clone());
                }
            } else if chunk.usage.is_some() {
                chunk.model.clone_from(&response_model);
            }
            if chunk.provider.is_some() {
                upstream.clone_from(&chunk.provider);
            } else if chunk.usage.is_some() {
                chunk.provider.clone_from(&upstream);
            }
            if chunk.id.is_some() {
                generation_id.clone_from(&chunk.id);
            }
            if let Some(error) = chunk_refusal(&chunk) {
                tracing::warn!(
                    generation_id,
                    event_count,
                    kind = error.kind.as_str(),
                    "Provider refused the request"
                );
                yield Err(error.into());
                return;
            }
            if let Some(error) = chunk_error(&chunk) {
                tracing::warn!(
                    generation_id,
                    event_count,
                    output_events,
                    kind = error.kind.as_str(),
                    code = stream_error_code(&chunk),
                    status = chunk.error.as_ref().and_then(|error| error.code.as_ref()).and_then(serde_json::Value::as_u64),
                    elapsed_ms = started.elapsed().as_millis(),
                    "Provider returned an SSE error"
                );
                crate::http::renew_streaming_connections();
                yield Err(error.into());
                return;
            }

            let (events, finish) = process_chunk(&chunk, &mut tracker);
            output_events += events.iter().filter(|event| !matches!(event, StreamEvent::Usage(_))).count();
            for ev in &events {
                watchdog.record_event(ev);
            }
            if let Some(reason) = finish {
                watchdog.record_answer();
                finish_received = true;
                finish_reason = reason;
            }
            for ev in events {
                yield Ok(ev);
            }
        }

        if !got_done {
            tracing::warn!(
                event_count,
                error_count,
                json_errors,
                generation_id,
                output_events,
                finish_received,
                transport_failed = transport_error.is_some(),
                elapsed_ms = started.elapsed().as_millis(),
                finish_reason = ?finish_reason,
                "SSE stream ended without [DONE] marker"
            );
        } else {
            tracing::debug!(event_count, error_count, "SSE stream completed successfully");
        }

        // Emit SSE-level metrics before yielding the final event
        metrics::counter!("llm.stream.events.total").increment(event_count.into());
        metrics::counter!("llm.stream.parser_errors.total").increment(error_count.into());
        if !got_done {
            let error = LlmError::new(
                LlmErrorKind::StreamError,
                "LLM stream ended before the completion marker",
            );
            yield Err(match transport_error {
                Some(source) => source.context(error),
                None => error.into(),
            });
        } else if let Some(error) = content_filter_error(finish_reason) {
            tracing::warn!(
                generation_id,
                event_count,
                "Provider filtered the response"
            );
            yield Err(error.into());
        } else {
            metrics::counter!("llm.finish_reason", "reason" => finish_reason.to_string()).increment(1);
            yield Ok(StreamEvent::Finished(finish_reason));
        }
    }
}

/// Whether a server answered and the TLS handshake with it failed, for example
/// over its certificate.
fn is_tls_failure(error: &reqwest::Error) -> bool {
    let mut cause = std::error::Error::source(error);
    while let Some(error) = cause {
        if error.is::<rustls::Error>() {
            return true;
        }
        // An I/O error leaves the error it wraps out of its source.
        let wrapped = error
            .downcast_ref::<std::io::Error>()
            .and_then(std::io::Error::get_ref);
        cause = match wrapped {
            Some(error) => Some(error),
            None => error.source(),
        };
    }
    false
}

pub(crate) fn completion_request_error(provider: &str, source: anyhow::Error) -> anyhow::Error {
    let request = source.downcast_ref::<reqwest::Error>();
    let kind = if request.is_some_and(reqwest::Error::is_builder) {
        LlmErrorKind::Other
    } else {
        LlmErrorKind::StreamError
    };
    let unreachable = request
        .filter(|error| error.is_connect() && !is_tls_failure(error))
        .map(|error| ProviderUnreachable {
            local: match error.url().and_then(Url::host) {
                Some(Host::Domain(name)) => name == "localhost",
                Some(Host::Ipv4(ip)) => ip.is_loopback(),
                Some(Host::Ipv6(ip)) => ip.is_loopback(),
                None => false,
            },
        });
    let message = format!("{provider} error: Request failed: {source}");
    match unreachable {
        Some(unreachable) => source.context(unreachable),
        None => source,
    }
    .context(LlmError::new(kind, message))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{chunk_error, chunk_refusal, content_filter_error, stream_error_code};
    use crate::wire_types::StreamChunk;
    use flashmind_types::{FinishReason, LlmError, LlmErrorKind, StreamEvent};
    use reqwest::{Client, Response};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    pub(crate) const CONTENT: &str =
        "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n";
    pub(crate) const FINISH: &str =
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n";
    /// Refusal the way Anthropic-backed routes deliver one: text in `refusal`,
    /// `finish_reason = content_filter`, and no usage block.
    pub(crate) const REFUSAL: &str = "data: {\"id\":\"gen-test\",\"choices\":[{\"delta\":{\"content\":\"\",\"refusal\":\"This request triggered restrictions on violative cyber content.\"},\"finish_reason\":null}]}\n\n";
    pub(crate) const REFUSAL_FINISH: &str = "data: {\"id\":\"gen-test\",\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n";
    pub(crate) const USAGE: &str = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"total_tokens\":10}}\n\n";

    pub(crate) async fn response_url(body: String, transport_failure: bool) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            loop {
                let read = socket.read(&mut buffer).await.unwrap();
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
                let headers = String::from_utf8_lossy(&request);
                if let Some(end) = headers.find("\r\n\r\n") {
                    let length = headers[..end]
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            if name.eq_ignore_ascii_case("content-length") {
                                value.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    if request.len() >= end + 4 + length {
                        break;
                    }
                }
            }
            let declared_length = body.len() + if transport_failure { 64 } else { 0 };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {declared_length}\r\nConnection: close\r\n\r\n{body}"
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        url
    }

    pub(crate) async fn response(body: String, transport_failure: bool) -> Response {
        Client::new()
            .get(response_url(body, transport_failure).await)
            .send()
            .await
            .unwrap()
    }

    pub(crate) fn assert_stream_error(events: &[anyhow::Result<StreamEvent>]) {
        assert!(events.iter().any(|event| {
            event.as_ref().err().is_some_and(|error| {
                error
                    .downcast_ref::<LlmError>()
                    .is_some_and(|error| error.kind == LlmErrorKind::StreamError)
            })
        }));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Finished(_))))
        );
    }

    pub(crate) fn assert_content_filtered(events: &[anyhow::Result<StreamEvent>]) {
        assert!(events.iter().any(|event| {
            event.as_ref().err().is_some_and(|error| {
                error
                    .downcast_ref::<LlmError>()
                    .is_some_and(|error| error.kind == LlmErrorKind::ContentFiltered)
            })
        }));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Finished(_))))
        );
    }

    #[tokio::test]
    async fn a_byte_order_mark_does_not_stop_the_events() {
        use futures_util::StreamExt;
        let chunks: [&[&[u8]]; 4] = [
            &[b"data: one\n\ndata: two\n\n"],
            &[b"\xef\xbb\xbfdata: one\n\n", b"data: two\n\n"],
            &[
                b"\xef",
                b"\xbb",
                b"\xbf",
                b"data: one\n\ndata: ",
                b"two\n\n",
            ],
            &[b"\xef\xbb\xbf\xef\xbb", b"\xbfdata: one\n\ndata: two\n\n"],
        ];
        for chunks in chunks {
            let body = futures_util::stream::iter(
                chunks
                    .iter()
                    .map(|chunk| anyhow::Ok(bytes::Bytes::from_static(chunk))),
            );
            let events: Vec<String> = super::server_events(body)
                .map(|event| event.unwrap().data)
                .collect()
                .await;
            assert_eq!(events, ["one", "two"], "{chunks:?}");
        }
    }

    #[test]
    fn streamed_usage_preserves_billed_cost_even_when_the_request_was_free() {
        use super::{ToolCallTracker, process_chunk};
        for usd in ["0.00012345", "0"] {
            let text = format!(
                r#"{{"model":"served-model","usage":{{"cost":{usd},"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}}}"#
            );
            let chunk = serde_json::from_str(&text).unwrap();
            let (events, _) = process_chunk(&chunk, &mut ToolCallTracker::default());
            let [StreamEvent::Usage(usage)] = events.as_slice() else {
                panic!("expected usage")
            };
            assert_eq!(usage.cost(&Default::default()), Some(usd.parse().unwrap()));
            assert_eq!(usage.response_model.as_deref(), Some("served-model"));
        }
    }

    #[test]
    fn compatible_usage_formats_and_reasoning_are_normalized() {
        use super::{ToolCallTracker, process_chunk};
        use serde_json::json;
        for usage in [
            json!({"prompt_tokens_details": {"cached_tokens": 70, "cache_creation_input_tokens": 10}}),
            json!({"prompt_tokens_details": {"cached_tokens": 70, "cache_write_tokens": 10}}),
        ] {
            let mut full =
                json!({"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105});
            full.as_object_mut()
                .unwrap()
                .extend(usage.as_object().unwrap().clone());
            let chunk: StreamChunk = serde_json::from_value(json!({"usage": full})).unwrap();
            let (events, _) = process_chunk(&chunk, &mut ToolCallTracker::default());
            assert!(
                matches!(&events[0], StreamEvent::Usage(usage) if usage.cache_read_tokens == 70 && usage.cache_creation_tokens == 10)
            );
        }
        for field in ["prompt_cache_hit_tokens", "cached_tokens"] {
            let chunk: StreamChunk = serde_json::from_value(json!({"usage": {
                "prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105, field: 70
            }, "choices": [{"delta": {"reasoning_content": "thinking"}}]}))
            .unwrap();
            let (events, _) = process_chunk(&chunk, &mut ToolCallTracker::default());
            assert!(
                matches!(&events[0], StreamEvent::Usage(usage) if usage.cache_read_tokens == 70)
            );
            assert!(events.iter().any(
                |event| matches!(event, StreamEvent::ReasoningDelta(text) if text == "thinking")
            ));
        }
        let chunk: StreamChunk = serde_json::from_value(json!({"usage": {
            "prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105,
            "cached_tokens": 70, "prompt_tokens_details": {"cached_tokens": 0}
        }}))
        .unwrap();
        let (events, _) = process_chunk(&chunk, &mut ToolCallTracker::default());
        assert!(matches!(&events[0], StreamEvent::Usage(usage) if usage.cache_read_tokens == 0));
    }

    #[test]
    fn completion_reasoning_tokens_are_reported() {
        use super::{ToolCallTracker, process_chunk};
        use serde_json::json;
        let chunk: StreamChunk = serde_json::from_value(json!({"usage": {
            "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
            "completion_tokens_details": {"reasoning_tokens": 40}
        }}))
        .unwrap();
        let (events, _) = process_chunk(&chunk, &mut ToolCallTracker::default());
        assert!(matches!(&events[0], StreamEvent::Usage(usage) if usage.reasoning_tokens == 40));

        let chunk: StreamChunk = serde_json::from_value(json!({"usage": {
            "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
            "completion_tokens_details": {"reasoning_tokens": null}
        }}))
        .unwrap();
        let (events, _) = process_chunk(&chunk, &mut ToolCallTracker::default());
        assert!(matches!(&events[0], StreamEvent::Usage(usage) if usage.reasoning_tokens == 0));
    }

    #[test]
    fn reasoning_details_preserve_opaque_state_without_duplicate_display_text() {
        use super::{ToolCallTracker, process_chunk};
        use serde_json::json;
        for raw_text in [None, Some("Check facts")] {
            let details = json!([
                {"type":"reasoning.text","index":0,"text":"Check facts","signature":"signature"},
                {"type":"reasoning.encrypted","index":1,"data":"opaque"}
            ]);
            let chunk: StreamChunk = serde_json::from_value(json!({"choices":[{"delta":{
                "reasoning":raw_text, "reasoning_details":details
            }}]}))
            .unwrap();
            let (events, _) = process_chunk(&chunk, &mut ToolCallTracker::default());
            let text: String = events
                .iter()
                .filter_map(|event| match event {
                    StreamEvent::ReasoningDelta(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(text, "Check facts");
            assert!(events.iter().any(|event| matches!(event,
                StreamEvent::ReasoningDetailsDelta(blocks) if serde_json::to_value(blocks).unwrap() == details
            )));
        }
    }

    #[test]
    fn a_refusal_is_reported_as_content_filtered_with_its_text() {
        let chunk: StreamChunk = serde_json::from_str(
            "{\"choices\":[{\"delta\":{\"content\":\"\",\"refusal\":\"Blocked by policy.\"}}]}",
        )
        .unwrap();
        let error = chunk_refusal(&chunk).unwrap();
        assert_eq!(error.kind, LlmErrorKind::ContentFiltered);
        assert!(error.message.contains("Blocked by policy."));
        assert!(!error.is_recoverable());
    }

    #[test]
    fn an_empty_content_filter_finish_is_not_a_ghost_response() {
        assert_eq!(
            content_filter_error(FinishReason::ContentFilter)
                .unwrap()
                .kind,
            LlmErrorKind::ContentFiltered
        );
        assert!(content_filter_error(FinishReason::Stop).is_none());
    }

    #[test]
    fn provider_stream_errors_keep_permanent_and_context_failures_distinct() {
        for (code, expected) in [
            (serde_json::json!(502), LlmErrorKind::StreamError),
            (serde_json::json!(429), LlmErrorKind::StreamError),
            (
                serde_json::json!("rate_limit_exceeded"),
                LlmErrorKind::StreamError,
            ),
            (serde_json::json!(401), LlmErrorKind::Configuration),
            (serde_json::json!(400), LlmErrorKind::InvalidRequest),
            (
                serde_json::json!("context_length_exceeded"),
                LlmErrorKind::ContextLengthExceeded,
            ),
        ] {
            let chunk: StreamChunk = serde_json::from_value(serde_json::json!({
                "error": {"code": code, "message": "Request failed"}
            }))
            .unwrap();
            assert_eq!(chunk_error(&chunk).unwrap().kind, expected);
        }
    }

    #[test]
    fn the_upstream_error_in_metadata_classifies_the_failure() {
        let chunk: StreamChunk = serde_json::from_value(serde_json::json!({
            "error": {
                "code": 400,
                "message": "Provider returned error",
                "metadata": {"raw": "This model's maximum context length is 400000 tokens"}
            }
        }))
        .unwrap();
        let error = chunk_error(&chunk).unwrap();
        assert_eq!(error.kind, LlmErrorKind::ContextLengthExceeded);
        assert!(
            error
                .message
                .ends_with("(This model's maximum context length is 400000 tokens)")
        );
    }

    #[test]
    fn finish_reason_error_without_details_is_a_failure() {
        let chunk: StreamChunk = serde_json::from_value(serde_json::json!({
            "choices": [{"delta": {}, "finish_reason": "error"}]
        }))
        .unwrap();
        assert_eq!(chunk_error(&chunk).unwrap().kind, LlmErrorKind::StreamError);
    }

    #[test]
    fn arbitrary_provider_error_codes_are_not_logged() {
        let chunk: StreamChunk = serde_json::from_value(serde_json::json!({
            "error": {"code": "private-request-data", "message": "Request failed"}
        }))
        .unwrap();
        assert_eq!(stream_error_code(&chunk), Some("other"));
    }
}
