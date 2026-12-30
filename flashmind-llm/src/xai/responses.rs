//! xAI `/v1/responses` streaming completion, function calling, reasoning replay, and compaction.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use flashmind_types::{
    CompletionRequest, CompletionStream, ContentPart, FinishReason, LlmError, LlmErrorKind,
    NativeCompaction, NativeReasoningFormat, ReasoningDetails, Role, StreamEvent,
};
use futures_util::StreamExt;
use reqwest::Client;
use secrecy::ExposeSecret;
use serde_json::{Map, Value, json};
use url::Url;

use crate::http::{add_extra_args, error_body, send_stream_with_retry};
use crate::media_download::endpoint;
use crate::responses::AccessTokenSource;
use crate::sse::{
    StreamWatchdog, completion_request_error, server_events, stream_timeouts_for_model,
};

use super::models::{ModelEffortCache, parse_usage, reasoning_effort_for_model};
use super::search::{XaiSearchConfig, extract_citations};

pub(crate) fn build_request_body(
    request: &CompletionRequest,
    search: &XaiSearchConfig,
    efforts: &ModelEffortCache,
    extra: &Map<String, Value>,
) -> Result<Value> {
    if !request.modalities.is_empty() || request.audio_config.is_some() {
        bail!(
            "xAI Responses API supports text output only; use image or video generation APIs for media"
        );
    }
    let mut input = Vec::new();
    for message in &request.messages {
        if message.role == Role::Assistant
            && let Some(items) = message
                .reasoning_details
                .native_items(NativeReasoningFormat::Responses)
        {
            input.extend_from_slice(items);
            continue;
        }
        if message.role == Role::Tool {
            let call_id = message
                .tool_call_id
                .as_deref()
                .context("tool result has no call ID")?;
            input.push(json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": message.content,
            }));
            continue;
        }

        let mut content = Vec::new();
        if !message.content.is_empty() {
            let kind = if message.role == Role::Assistant {
                "output_text"
            } else {
                "input_text"
            };
            content.push(json!({"type": kind, "text": message.content}));
        }
        if let Some(parts) = &message.parts {
            for part in parts {
                content.push(match part {
                    ContentPart::Text { text } => json!({"type": "input_text", "text": text}),
                    ContentPart::Image { media_type, data } => json!({
                        "type": "input_image",
                        "image_url": format!("data:{media_type};base64,{data}"),
                    }),
                    ContentPart::ImageUrl { url } => json!({
                        "type": "input_image",
                        "image_url": url,
                    }),
                    ContentPart::Document {
                        filename,
                        media_type,
                        data,
                    } => json!({
                        "type": "input_file",
                        "filename": filename,
                        "file_data": format!("data:{media_type};base64,{data}"),
                    }),
                    _ => bail!("Attachment type is not supported by xAI Responses API"),
                });
            }
        }
        if !content.is_empty() {
            let role = if message.role == Role::System {
                "developer".to_owned()
            } else {
                message.role.to_string()
            };
            input.push(json!({"role": role, "content": content}));
        }
        if let Some(calls) = &message.tool_calls {
            for call in calls {
                input.push(json!({
                    "type": "function_call",
                    "call_id": call.id,
                    "name": call.name,
                    "arguments": serde_json::to_string(&call.arguments)?,
                }));
            }
        }
    }

    let mut tools = search.server_tools()?;
    for tool in crate::deferred::visible(&request.messages, &request.tools) {
        tools.push(json!({
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        }));
    }

    let model_name = request.model.capability_name();
    let mut body = json!({
        "model": model_name,
        "input": input,
        "stream": true,
        "store": false,
        "include": ["reasoning.encrypted_content"],
    });
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools);
    }
    if let Some(effort) = reasoning_effort_for_model(model_name, request.reasoning, efforts) {
        let mut reasoning = json!({"effort": effort});
        if let Some(summary) = request.reasoning_summary {
            reasoning["summary"] = json!(summary.to_string());
        }
        body["reasoning"] = reasoning;
    }
    if let Some(max_tokens) = request.max_tokens {
        body["max_output_tokens"] = json!(max_tokens);
    }
    if let Some(temperature) = request.sampling.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(top_p) = request.sampling.top_p {
        body["top_p"] = json!(top_p);
    }
    if let Some(top_k) = request.sampling.top_k {
        body["top_k"] = json!(top_k);
    }
    if let Some(min_p) = request.sampling.min_p {
        body["min_p"] = json!(min_p);
    }
    if let Some(user) = &request.user {
        body["user"] = json!(user);
    }
    if let Some(session) = &request.session_id {
        body["prompt_cache_key"] = json!(session.as_str());
    }
    if let Some(max_turns) = search.max_turns {
        body["max_turns"] = json!(max_turns);
    }

    add_extra_args(body, extra)
}

pub(crate) fn complete(
    base_url: Url,
    tokens: Arc<dyn AccessTokenSource>,
    mut request: CompletionRequest,
    search: XaiSearchConfig,
    efforts: Arc<ModelEffortCache>,
    extra: Map<String, Value>,
) -> CompletionStream {
    request.leave_out_audio();
    let client = crate::http::streaming_http_client();
    let (start_timeout, idle_timeout) = stream_timeouts_for_model(&request.model, None, None);
    Box::pin(async_stream::try_stream! {
        let url = endpoint(&base_url, &["responses"])?;
        let body = build_request_body(&request, &search, &efforts, &extra)?;
        let token = tokens.access_token().await?;
        let response = send_stream_with_retry(|| {
            client
                .post(url.clone())
                .bearer_auth(token.expose_secret())
                .json(&body)
        })
        .await
        .map_err(|error| completion_request_error("xai", error))?;

        let status = response.status();
        if !status.is_success() {
            let text = error_body(response, idle_timeout).await.unwrap_or_default();
            Err(LlmError::classify(format!(
                "xai error: xAI Responses API error {}: {text}",
                status.as_u16()
            )))?;
            return;
        }

        let stream = process_stream(response, start_timeout, idle_timeout, search.web_search.is_some() || search.x_search.is_some());
        futures_util::pin_mut!(stream);
        while let Some(event) = stream.next().await {
            yield event?;
        }
    })
}

pub(crate) async fn compact(
    client: &Client,
    base_url: &Url,
    tokens: &dyn AccessTokenSource,
    mut request: CompletionRequest,
    instructions: &str,
    efforts: &ModelEffortCache,
) -> Result<Option<NativeCompaction>> {
    if !request.modalities.is_empty() || request.audio_config.is_some() {
        return Ok(None);
    }
    request.leave_out_audio();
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
    let mut built =
        build_request_body(&request, &XaiSearchConfig::default(), efforts, &Map::new())?;
    let Value::Array(input) = built["input"].take() else {
        bail!("xAI Responses input is not a list");
    };
    let merged_instructions = if system.is_empty() {
        instructions.to_owned()
    } else {
        format!("{system}\n\n{instructions}")
    };
    let mut compact_body = json!({
        "model": request.model.capability_name(),
        "input": input,
    });
    if !merged_instructions.trim().is_empty() {
        compact_body["instructions"] = json!(merged_instructions);
    }
    let (compaction_timeout, _) = stream_timeouts_for_model(&request.model, None, None);
    let url = endpoint(base_url, &["responses", "compact"])?;
    let token = tokens.access_token().await?;
    let response = client
        .post(url)
        .bearer_auth(token.expose_secret())
        .timeout(compaction_timeout)
        .json(&compact_body)
        .send()
        .await
        .context("xAI Responses compaction request failed")?;
    let status = response.status();
    if matches!(status.as_u16(), 400 | 404 | 405 | 422 | 501) {
        tracing::warn!(
            model = %request.model,
            status = status.as_u16(),
            "xAI native Responses compaction unavailable; using local summarization"
        );
        return Ok(None);
    }
    let body: Value = response
        .error_for_status()
        .context("xAI Responses compaction failed")?
        .json()
        .await?;
    parse_xai_compaction(body).map(Some)
}

fn parse_xai_compaction(body: Value) -> Result<NativeCompaction> {
    let output = body
        .get("output")
        .and_then(Value::as_array)
        .context("xAI Responses compaction returned no output window")?;
    anyhow::ensure!(
        output.iter().any(
            |item| item.get("type").and_then(Value::as_str) == Some("compaction")
                && item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty())
        ),
        "xAI Responses compaction returned no encrypted checkpoint"
    );
    let context = ReasoningDetails::native(NativeReasoningFormat::Responses, output.clone());
    let response_model = body.get("model").and_then(Value::as_str).map(str::to_owned);
    let usage = body
        .get("usage")
        .map(|u| parse_usage(u, response_model))
        .transpose()?
        .unwrap_or_default();
    Ok(NativeCompaction {
        context,
        summary: "Context compacted with native xAI state.".into(),
        usage,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ReasoningSegment {
    output_index: u64,
    summary: bool,
    part_index: Option<u64>,
}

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

struct TrackedToolCall {
    index: usize,
    emitted_args: bool,
}

fn completed_reasoning(event: &Value, items: &BTreeMap<u64, Value>) -> Option<ReasoningDetails> {
    let output = event
        .pointer("/response/output")
        .and_then(Value::as_array)
        .filter(|output| !output.is_empty())
        .cloned()
        .unwrap_or_else(|| items.values().cloned().collect());
    output
        .iter()
        .any(|item| item.get("type").and_then(Value::as_str) == Some("reasoning"))
        .then(|| ReasoningDetails::native(NativeReasoningFormat::Responses, output))
}

fn process_stream(
    response: reqwest::Response,
    start_timeout: Duration,
    idle_timeout: Duration,
    append_unreferenced_citations: bool,
) -> CompletionStream {
    let stream = async_stream::try_stream! {
        let stream = server_events(response.bytes_stream());
        futures_util::pin_mut!(stream);
        let mut watchdog = StreamWatchdog::new(start_timeout, idle_timeout);
        let mut reasoning = ReasoningSegmentTracker::default();
        let mut complete = false;
        let mut called_tool = false;
        let mut tool_calls: HashMap<u64, TrackedToolCall> = HashMap::new();
        let mut output_items: BTreeMap<u64, Value> = BTreeMap::new();
        let mut streamed_text = String::new();

        while let Some(event) = watchdog.next(&mut stream).await? {
            let event = event.context("xAI Responses stream failed")?;
            let event: Value =
                serde_json::from_str(&event.data).context("invalid xAI Responses SSE event")?;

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
                "response.output_text.delta" => {
                    if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                        if !delta.is_empty() {
                            watchdog.record_answer();
                            streamed_text.push_str(delta);
                        }
                        yield StreamEvent::ContentDelta(delta.to_owned());
                    }
                }
                "response.output_item.added" => {
                    match event.pointer("/item/type").and_then(Value::as_str) {
                        Some("function_call") => {
                            watchdog.record_answer();
                            let output_index = event
                                .get("output_index")
                                .and_then(Value::as_u64)
                                .context("missing tool output_index")?;
                            let id = event
                                .pointer("/item/call_id")
                                .or_else(|| event.pointer("/item/id"))
                                .and_then(Value::as_str)
                                .context("missing tool call ID")?;
                            let name = event
                                .pointer("/item/name")
                                .and_then(Value::as_str)
                                .context("missing tool name")?;
                            let index = tool_calls.len();
                            if tool_calls
                                .insert(
                                    output_index,
                                    TrackedToolCall {
                                        index,
                                        emitted_args: false,
                                    },
                                )
                                .is_some()
                            {
                                Err(anyhow::anyhow!("duplicate xAI tool output_index"))?;
                            }
                            called_tool = true;
                            yield StreamEvent::ToolCallStart {
                                index,
                                id: id.to_owned(),
                                name: name.to_owned(),
                            };
                            // xAI can deliver the entire function_call arguments in a single chunk.
                            if let Some(args) = event.pointer("/item/arguments").and_then(Value::as_str)
                                && !args.is_empty()
                            {
                                if let Some(tracked) = tool_calls.get_mut(&output_index) {
                                    tracked.emitted_args = true;
                                }
                                yield StreamEvent::ToolCallDelta {
                                    index,
                                    arguments: args.to_owned(),
                                };
                            }
                        }
                        Some("reasoning" | "web_search_call" | "custom_tool_call") => {
                            watchdog.record_reasoning();
                        }
                        _ => {}
                    }
                }
                "response.function_call_arguments.delta" => {
                    watchdog.record_answer();
                    let output_index = event
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .context("missing tool output_index")?;
                    let tracked = tool_calls
                        .get_mut(&output_index)
                        .context("unannounced xAI tool call")?;
                    let arguments = event
                        .get("delta")
                        .and_then(Value::as_str)
                        .context("missing tool arguments delta")?;
                    if !tracked.emitted_args && !arguments.is_empty() {
                        yield StreamEvent::ToolCallDelta {
                            index: tracked.index,
                            arguments: arguments.to_owned(),
                        };
                    }
                }
                "response.function_call_arguments.done" => {
                    let output_index = event
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .context("missing tool output_index")?;
                    if let Some(tracked) = tool_calls.get_mut(&output_index)
                        && !tracked.emitted_args
                        && let Some(args) = event.get("arguments").and_then(Value::as_str)
                        && !args.is_empty()
                    {
                        tracked.emitted_args = true;
                        yield StreamEvent::ToolCallDelta {
                            index: tracked.index,
                            arguments: args.to_owned(),
                        };
                    } else if let Some(tracked) = tool_calls.get_mut(&output_index) {
                        tracked.emitted_args = true;
                    }
                }
                "response.output_item.done" => {
                    let output_index = event
                        .get("output_index")
                        .and_then(Value::as_u64)
                        .context("missing output item index")?;
                    let item = event
                        .get("item")
                        .context("missing completed output item")?;
                    match item.get("type").and_then(Value::as_str) {
                        Some("reasoning") => {
                            watchdog.record_reasoning();
                            reasoning.mark_boundary(None);
                        }
                        Some("function_call") => {
                            watchdog.record_answer();
                            let index = match tool_calls.get(&output_index) {
                                Some(tracked) => tracked.index,
                                None => {
                                    let id = item
                                        .get("call_id")
                                        .or_else(|| item.get("id"))
                                        .and_then(Value::as_str)
                                        .context("missing tool call ID")?;
                                    let name = item
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .context("missing tool name")?;
                                    let next = tool_calls.len();
                                    tool_calls.insert(
                                        output_index,
                                        TrackedToolCall {
                                            index: next,
                                            emitted_args: false,
                                        },
                                    );
                                    called_tool = true;
                                    yield StreamEvent::ToolCallStart {
                                        index: next,
                                        id: id.to_owned(),
                                        name: name.to_owned(),
                                    };
                                    next
                                }
                            };
                            if let Some(tracked) = tool_calls.get_mut(&output_index)
                                && !tracked.emitted_args
                                && let Some(args) = item.get("arguments").and_then(Value::as_str)
                                && !args.is_empty()
                            {
                                tracked.emitted_args = true;
                                yield StreamEvent::ToolCallDelta {
                                    index,
                                    arguments: args.to_owned(),
                                };
                            }
                        }
                        _ => watchdog.record_answer(),
                    }
                    output_items.insert(output_index, item.clone());
                }
                "response.completed" => {
                    watchdog.record_answer();
                    complete = true;
                    if append_unreferenced_citations
                        && let Some(resp_obj) = event.get("response")
                    {
                        let citations = extract_citations(resp_obj);
                        let missing: Vec<&String> = citations
                            .iter()
                            .filter(|url| !streamed_text.contains(url.as_str()))
                            .collect();
                        if !missing.is_empty() && !called_tool {
                            let mut footer = String::from("\n\nSources:\n");
                            for url in missing {
                                footer.push_str("- ");
                                footer.push_str(url);
                                footer.push('\n');
                            }
                            yield StreamEvent::ContentDelta(footer);
                        }
                    }
                    if let Some(details) = completed_reasoning(&event, &output_items) {
                        yield StreamEvent::ReasoningDetailsDelta(details);
                    }
                    if let Some(usage_val) = event.pointer("/response/usage") {
                        let model = event
                            .pointer("/response/model")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                        yield StreamEvent::Usage(parse_usage(usage_val, model)?);
                    }
                    yield StreamEvent::Finished(if called_tool {
                        FinishReason::ToolCalls
                    } else {
                        FinishReason::Stop
                    });
                    break;
                }
                "response.incomplete"
                    if event
                        .pointer("/response/incomplete_details/reason")
                        .and_then(Value::as_str)
                        == Some("max_output_tokens") =>
                {
                    watchdog.record_answer();
                    complete = true;
                    if let Some(details) = completed_reasoning(&event, &output_items) {
                        yield StreamEvent::ReasoningDetailsDelta(details);
                    }
                    if let Some(usage_val) = event.pointer("/response/usage") {
                        let model = event
                            .pointer("/response/model")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                        yield StreamEvent::Usage(parse_usage(usage_val, model)?);
                    }
                    yield StreamEvent::Finished(FinishReason::Length);
                    break;
                }
                "response.incomplete"
                    if event
                        .pointer("/response/incomplete_details/reason")
                        .and_then(Value::as_str)
                        == Some("content_filter") =>
                {
                    Err(LlmError::new(
                        LlmErrorKind::ContentFiltered,
                        "xAI Responses request filtered by content policy",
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
                        "xAI Responses request did not complete: {detail}"
                    )))?;
                }
                _ => {}
            }
        }

        if !complete {
            Err(LlmError::new(
                LlmErrorKind::StreamError,
                "xAI Responses stream ended before completion",
            ))?;
        }
    }
    .inspect(crate::http::renew_on_error);

    Box::pin(stream)
}
