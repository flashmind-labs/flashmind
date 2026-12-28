//! Provider-native endpoints through OpenRouter.
//!
//! OpenAI models route through OpenRouter's Responses endpoint when supported,
//! falling back to Chat Completions for options Responses does not carry.
//! Anthropic models use Chat Completions for ordinary turns, and OpenRouter's
//! Messages endpoint for deferred tools and for native compaction and replay.

use std::sync::Arc;

use anyhow::Context;
use flashmind_types::{
    CompletionRequest, CompletionStream, LlmError, LlmErrorKind, LlmProvider, Model,
    NativeCompaction, NativeReasoningFormat, ProviderPreferences, ReasoningSummary, StreamEvent,
};
use serde_json::{Value, json};

use super::{
    AppAttribution, OpenRouterProvider, generation_usage, is_mandatory_reasoning_error,
    model_routing_preferences,
};
use crate::http::{send_stream_with_retry, streaming_http_client, wait_for_rate_limit};
use crate::sse::completion_request_error;
use crate::{anthropic, responses};

pub(super) const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";

/// A low characters-per-token bound. Dense text such as numbers and code can
/// approach two, so this only skips histories that are clearly too short.
/// Overestimating costs one ordinary reply before local summarization.
const MIN_CHARS_PER_TOKEN: usize = 2;

/// An OpenRouter endpoint that speaks a vendor's native format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NativeApi {
    Messages,
    Responses,
}

impl NativeApi {
    /// The native endpoint that serves this model's vendor, if it compacts.
    pub(super) fn for_model(model: &Model) -> Option<Self> {
        let slug = model.capability_name().trim_start_matches('~');
        if slug.starts_with("anthropic/") {
            Some(Self::Messages)
        } else if slug.starts_with("openai/") {
            Some(Self::Responses)
        } else {
            None
        }
    }

    /// The native endpoint whose blocks this request replays.
    pub(super) fn replayed_by(request: &CompletionRequest) -> Option<Self> {
        request.messages.iter().find_map(|message| {
            let details = &message.reasoning_details;
            if details
                .native_items(NativeReasoningFormat::Anthropic)
                .is_some()
            {
                Some(Self::Messages)
            } else if details
                .native_items(NativeReasoningFormat::Responses)
                .is_some()
            {
                Some(Self::Responses)
            } else {
                None
            }
        })
    }

    /// Whether this request can be sent to the native endpoint.
    pub(super) fn accepts(self, request: &CompletionRequest) -> bool {
        self == Self::Messages || !responses::requires_chat_completions(request)
    }

    /// Select the native endpoint for a completion, or `None` for Chat Completions.
    pub(super) fn for_completion(request: &CompletionRequest) -> anyhow::Result<Option<Self>> {
        match Self::replayed_by(request) {
            Some(Self::Messages) => Ok(Some(Self::Messages)),
            Some(Self::Responses) => {
                if Self::Responses.accepts(request) {
                    Ok(Some(Self::Responses))
                } else if responses::has_compaction_checkpoint(request) {
                    anyhow::bail!(
                        "Chat Completions cannot replay a Responses checkpoint; restore the original transcript"
                    );
                } else {
                    Ok(None)
                }
            }
            None => {
                if Self::for_model(&request.model) == Some(Self::Responses)
                    && Self::Responses.accepts(request)
                {
                    Ok(Some(Self::Responses))
                } else if anthropic::defers_natively(request) {
                    // Chat Completions drops the references that load tools.
                    Ok(Some(Self::Messages))
                } else {
                    Ok(None)
                }
            }
        }
    }

    fn path(self) -> &'static str {
        match self {
            Self::Messages => "messages",
            Self::Responses => "responses",
        }
    }
}

/// Everything needed to rebuild a native request for each retry.
struct NativeTarget {
    client: reqwest::Client,
    url: String,
    api_key: String,
    app: AppAttribution,
    api: NativeApi,
}

impl NativeTarget {
    fn post(&self, body: &Value) -> reqwest::RequestBuilder {
        let request = self
            .client
            .post(&self.url)
            .bearer_auth(&self.api_key)
            .json(body);
        let request = match self.api {
            NativeApi::Messages => request
                .header("anthropic-version", anthropic::ANTHROPIC_VERSION)
                .header("anthropic-beta", anthropic::OPENROUTER_COMPACTION_BETA),
            NativeApi::Responses => request.header("X-OpenRouter-Metadata", "enabled"),
        };
        self.app.apply(request)
    }
}

impl OpenRouterProvider {
    fn routing(&self, request: &CompletionRequest) -> Option<ProviderPreferences> {
        request.provider_preferences.clone().or_else(|| {
            model_routing_preferences(
                self.provider_preferences.as_ref(),
                &self.model_quantizations,
                &self.model_routing,
                &request.model,
            )
        })
    }

    fn add_routing(&self, body: &mut Value, request: &CompletionRequest) -> anyhow::Result<()> {
        if let Some(routing) = self.routing(request) {
            body["provider"] = serde_json::to_value(routing)?;
        }
        if let Some(session) = &request.session_id {
            body["session_id"] = serde_json::to_value(session)?;
        }
        Ok(())
    }

    fn native_target(&self, api: NativeApi) -> NativeTarget {
        NativeTarget {
            client: streaming_http_client(),
            url: format!("{}/{}", self.native_base_url, api.path()),
            api_key: self.api_key.clone(),
            app: self.app.clone(),
            api,
        }
    }

    /// Compact through the vendor's native endpoint. `None` selects local summarization.
    pub(super) async fn compact_natively(
        &self,
        request: CompletionRequest,
        instructions: &str,
    ) -> anyhow::Result<Option<NativeCompaction>> {
        let Some(api) = NativeApi::for_model(&request.model).filter(|api| api.accepts(&request))
        else {
            return Ok(None);
        };
        let mut body = match api {
            NativeApi::Messages => {
                let body = anthropic::openrouter_request(&request, Some(instructions))?;
                let estimated =
                    serde_json::to_string(&body["messages"])?.len() / MIN_CHARS_PER_TOKEN;
                if estimated < anthropic::MIN_COMPACTION_TRIGGER_TOKENS as usize {
                    tracing::debug!(model = %request.model, estimated, "History too short for native Anthropic compaction");
                    return Ok(None);
                }
                body
            }
            NativeApi::Responses => {
                let mut input = responses::compaction_input(&request)?;
                input.push(json!({"type": "compaction_trigger"}));
                json!({
                    "model": request.model.capability_name(),
                    "input": input,
                    "instructions": instructions,
                    "store": false,
                })
            }
        };
        self.add_routing(&mut body, &request)?;
        tracing::debug!(model = %request.model, ?api, "Requesting native compaction through OpenRouter");
        let (compaction_timeout, _) = self.stream_timeouts(&request.model);
        wait_for_rate_limit(&self.rate_limiter).await;
        let response = self
            .native_target(api)
            .post(&body)
            .timeout(compaction_timeout)
            .send()
            .await
            .context("OpenRouter native compaction request failed")?;
        let status = response.status();
        if matches!(status.as_u16(), 400 | 404 | 405 | 422 | 501) {
            let text = response.text().await.unwrap_or_default();
            tracing::warn!(model = %request.model, status = status.as_u16(), body = %text, "OpenRouter native compaction unavailable; using local summarization");
            return Ok(None);
        }
        let body: Value = response
            .error_for_status()
            .context("OpenRouter native compaction failed")?
            .json()
            .await?;
        match api {
            NativeApi::Messages => anthropic::parse_openrouter_compaction(body),
            NativeApi::Responses => responses::parse_compaction(body).map(Some),
        }
    }

    /// Stream a completion through a vendor's native OpenRouter endpoint.
    pub(super) fn complete_natively(
        &self,
        api: NativeApi,
        request: CompletionRequest,
    ) -> CompletionStream {
        let model_name = request.model.name().to_owned();
        let disable_reasoning = api == NativeApi::Responses
            && !request.reasoning.is_on()
            && !self
                .mandatory_reasoning
                .lock()
                .map(|set| set.contains(&model_name))
                .unwrap_or(false);
        let body = match api {
            NativeApi::Messages => anthropic::openrouter_request(&request, None),
            NativeApi::Responses => {
                responses::build_request_with_summary(&request, ReasoningSummary::Concise).map(
                    |mut body| {
                        responses::apply_api_options(&mut body, &request);
                        if disable_reasoning {
                            body["reasoning"] = json!({"enabled": false});
                        }
                        // Local compaction owns history; avoid silent gateway truncation.
                        body["plugins"] = json!([{"id": "context-compression", "enabled": false}]);
                        body
                    },
                )
            }
        }
        .and_then(|mut body| {
            self.add_routing(&mut body, &request)?;
            crate::http::add_extra_args(body, &self.extra_args)
        });
        let mut body = match body {
            Ok(body) => body,
            Err(error) => return Box::pin(futures_util::stream::once(async { Err(error) })),
        };
        let lists_loaded_tools = Arc::clone(&self.lists_loaded_tools);
        if api == NativeApi::Responses
            && lists_loaded_tools
                .lock()
                .is_ok_and(|models| models.contains(&model_name))
        {
            responses::list_loaded_tools(&mut body);
        }
        let target = self.native_target(api);
        let (start_timeout, idle_timeout) = self.stream_timeouts(&request.model);
        let rate_limiter = self.rate_limiter.clone();
        let provider = self.provider().to_string();
        let generation_url = self.generation_url();
        let mandatory_reasoning = Arc::clone(&self.mandatory_reasoning);
        tracing::debug!(model = %request.model, ?api, "Sending native completion through OpenRouter");
        Box::pin(async_stream::stream! {
            let start = std::time::Instant::now();
            wait_for_rate_limit(&rate_limiter).await;
            let mut response = match send_stream_with_retry(|| target.post(&body)).await {
                Ok(response) => response,
                Err(error) => {
                    metrics::counter!("llm.requests.errors").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                    yield Err(completion_request_error(&provider, error));
                    return;
                }
            };
            if !response.status().is_success() {
                let status = response.status();
                let text = match tokio::time::timeout(idle_timeout, response.text()).await {
                    Ok(result) => result.unwrap_or_default(),
                    Err(_) => {
                        metrics::counter!("llm.requests.errors").increment(1);
                        metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                        yield Err(LlmError::new(LlmErrorKind::StreamError, "LLM error response body timed out").into());
                        return;
                    }
                };
                let retry = if disable_reasoning && is_mandatory_reasoning_error(status, &text) {
                    tracing::debug!(
                        model = %request.model,
                        "Endpoint requires mandatory reasoning; retrying Responses request without reasoning disable"
                    );
                    if let Ok(mut set) = mandatory_reasoning.lock() {
                        set.insert(model_name);
                    }
                    if let Some(obj) = body.as_object_mut() {
                        obj.remove("reasoning");
                    }
                    true
                } else if api == NativeApi::Responses
                    && responses::refuses_loaded_tools(status, &text)
                    && responses::list_loaded_tools(&mut body)
                {
                    tracing::debug!(
                        model = %request.model,
                        "Endpoint takes loaded tools only in the tool list; retrying"
                    );
                    if let Ok(mut models) = lists_loaded_tools.lock() {
                        models.insert(model_name);
                    }
                    true
                } else {
                    false
                };
                if retry {
                    wait_for_rate_limit(&rate_limiter).await;
                    response = match send_stream_with_retry(|| target.post(&body)).await {
                        Ok(response) => response,
                        Err(error) => {
                            metrics::counter!("llm.requests.errors").increment(1);
                            metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                            yield Err(completion_request_error(&provider, error));
                            return;
                        }
                    };
                } else {
                    metrics::counter!("llm.requests.errors").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                    yield Err(LlmError::classify(format!("{provider} error: API error {}: {text}", status.as_u16())).into());
                    return;
                }
            }
            if !response.status().is_success() {
                let status = response.status();
                let text = match tokio::time::timeout(idle_timeout, response.text()).await {
                    Ok(result) => result.unwrap_or_default(),
                    Err(_) => {
                        metrics::counter!("llm.requests.errors").increment(1);
                        metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                        yield Err(LlmError::new(LlmErrorKind::StreamError, "LLM error response body timed out").into());
                        return;
                    }
                };
                metrics::counter!("llm.requests.errors").increment(1);
                metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                yield Err(LlmError::classify(format!("{provider} error: API error {}: {text}", status.as_u16())).into());
                return;
            }
            match api {
                NativeApi::Messages => {
                    let mut events = anthropic::stream_messages(response, start_timeout, idle_timeout);
                    let mut failed = false;
                    while let Some(event) = futures_util::StreamExt::next(&mut events).await {
                        if event.is_err() {
                            failed = true;
                        }
                        yield event;
                    }
                    if failed {
                        metrics::counter!("llm.requests.errors").increment(1);
                    } else {
                        metrics::counter!("llm.requests.completed").increment(1);
                    }
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                }
                NativeApi::Responses => {
                    let mut generation = None;
                    let mut reported = None;
                    let mut terminal = None;
                    {
                        let events = responses::tracked_response_stream(
                            response,
                            &mut generation,
                            start_timeout,
                            idle_timeout,
                        );
                        futures_util::pin_mut!(events);
                        while let Some(event) = futures_util::StreamExt::next(&mut events).await {
                            match event {
                                Ok(StreamEvent::Usage(usage)) => reported = Some(usage),
                                Ok(StreamEvent::Finished(_)) | Err(_) => {
                                    terminal = Some(event);
                                    break;
                                }
                                other => yield other,
                            }
                        }
                    }
                    // An interrupted stream can be billed before its final usage chunk arrives.
                    if reported.as_ref().is_none_or(|usage| usage.billed_usd.is_none())
                        && let Some(id) = generation.as_deref()
                        && let Ok(mut usage) = generation_usage(
                            target.client.get(&generation_url).bearer_auth(&target.api_key),
                            id,
                        )
                        .await
                    {
                        if let Some(prev) = &reported {
                            if usage.reasoning_tokens == 0 {
                                usage.reasoning_tokens = prev.reasoning_tokens;
                            }
                            if usage.cache_creation_tokens == 0 {
                                usage.cache_creation_tokens = prev.cache_creation_tokens;
                            }
                        }
                        reported = Some(usage);
                    }
                    if let Some(usage) = reported {
                        yield Ok(StreamEvent::Usage(usage));
                    }
                    if let Some(event) = terminal {
                        if event.is_err() {
                            metrics::counter!("llm.requests.errors").increment(1);
                            metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                            yield event;
                            return;
                        }
                        yield event;
                    }
                    metrics::counter!("llm.requests.completed").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sse::tests::http_endpoint;
    use flashmind_types::model::ReasoningLevel;
    use flashmind_types::{FinishReason, Message, ReasoningDetails, SessionId, StreamEvent};
    use futures_util::StreamExt;

    fn provider(url: &str) -> OpenRouterProvider {
        let mut provider = OpenRouterProvider::new("example-key".into());
        provider.native_base_url = url.into();
        provider
    }

    fn request(model: &str, messages: Vec<Message>) -> CompletionRequest {
        CompletionRequest::new(format!("openrouter:{model}").parse().unwrap(), messages)
    }

    fn long_history() -> Vec<Message> {
        vec![
            Message::system("original instructions"),
            Message::user("x".repeat(250_000)),
            Message::assistant("noted"),
        ]
    }

    #[test]
    fn routing_overrides_reach_chat_and_native_requests() {
        let mut request = request("example/model", vec![Message::user("question")]);
        let provider = OpenRouterProvider::new("example-key".into())
            .with_provider_preferences(ProviderPreferences {
                zdr: Some(true),
                ..Default::default()
            })
            .with_model_routing(std::collections::HashMap::from([(
                request.model.clone(),
                super::super::RoutingOverride {
                    zdr: Some(false),
                    require_parameters: Some(true),
                    ..Default::default()
                },
            )]));
        for explicit in [false, true] {
            if explicit {
                request.provider_preferences = Some(ProviderPreferences {
                    zdr: Some(true),
                    ..Default::default()
                });
            }
            let routing = provider.routing(&request);
            let chat =
                serde_json::to_value(super::super::build_api_request(&request, routing.as_ref()))
                    .unwrap();
            let mut native = json!({});
            provider.add_routing(&mut native, &request).unwrap();
            assert_eq!(chat["provider"], native["provider"]);
            assert_eq!(native["provider"]["zdr"], explicit);
            if !explicit {
                assert_eq!(native["provider"]["require_parameters"], true);
            }
        }
    }

    #[test]
    fn only_vendors_with_native_compaction_get_a_native_route() {
        let provider = OpenRouterProvider::new("example-key".into());
        for (model, native) in [
            ("anthropic/claude-opus-5.5", true),
            ("~anthropic/claude-sonnet-5", true),
            ("openai/gpt-5.5", true),
            ("z-ai/glm-5", false),
        ] {
            let request = request(model, vec![Message::user("task")]);
            assert_eq!(
                provider.supports_native_context(&request),
                native,
                "{model}"
            );
        }
    }

    #[tokio::test]
    async fn other_vendors_and_short_histories_compact_locally() {
        let provider = provider("http://127.0.0.1:9");
        let other = request("z-ai/glm-5", long_history());
        assert!(provider.compact(other, "retain").await.unwrap().is_none());
        let short = request("anthropic/claude-opus-5.5", vec![Message::user("task")]);
        assert!(provider.compact(short, "retain").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn anthropic_compaction_pauses_and_replays_through_messages() {
        let block = json!({"type":"compaction","content":"summary of the task"});
        let endpoint = http_endpoint(
            200,
            "application/json",
            json!({
                "stop_reason":"compaction",
                "content":[block],
                "usage":{"input_tokens":0,"output_tokens":0,"iterations":[
                    {"type":"compaction","input_tokens":60000,"output_tokens":400}
                ]}
            })
            .to_string(),
        )
        .await;
        let provider = provider(&endpoint.url);
        let mut compaction = request("anthropic/claude-opus-5.5", long_history());
        compaction.reasoning = ReasoningLevel::High;
        compaction.session_id = Some(SessionId::new());
        let compacted = provider
            .compact(compaction, "retain pending work")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(compacted.summary, "summary of the task");
        assert_eq!(compacted.usage.prompt_tokens, 60_000);

        let captured = endpoint.request.await.unwrap();
        let headers = captured.headers.to_lowercase();
        assert!(headers.starts_with("post /messages "));
        assert!(headers.contains("authorization: bearer example-key"));
        assert!(headers.contains("anthropic-beta: compact-2026-01-12"));
        let body = captured.body;
        assert_eq!(body["model"], "anthropic/claude-opus-5.5");
        assert_eq!(body["stream"], false);
        assert!(body.get("thinking").is_none());
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(
            messages.last().unwrap()["role"],
            "user",
            "no assistant prefill"
        );
        assert!(body["session_id"].is_string());
        assert_eq!(
            body["context_management"]["edits"][0],
            json!({
                "type":"compact_20260112",
                "trigger":{"type":"input_tokens","value":50_000},
                "pause_after_compaction":true,
                "instructions":"retain pending work",
            })
        );

        let stream = "event: message_start\ndata: {\"message\":{\"usage\":{\"input_tokens\":7}}}\n\n\
            event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"answer\"}}\n\n\
            event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n\
            event: message_stop\ndata: {}\n\n";
        let endpoint = http_endpoint(200, "text/event-stream", stream.into()).await;
        let provider = super::tests::provider(&endpoint.url);
        let mut checkpoint = Message::assistant("");
        checkpoint.reasoning_details = compacted.context;
        let mut replay = request(
            "anthropic/claude-opus-5.5",
            vec![checkpoint, Message::user("next task")],
        );
        replay.reasoning = ReasoningLevel::High;
        let events = provider.complete(replay).collect::<Vec<_>>().await;
        assert!(
            events.iter().any(
                |event| matches!(event, Ok(StreamEvent::ContentDelta(text)) if text == "answer")
            )
        );
        let body = endpoint.request.await.unwrap().body;
        assert_eq!(body["messages"][0]["content"][0], block);
        assert_eq!(body["thinking"], json!({"type":"adaptive"}));
        assert_eq!(
            body["context_management"]["edits"][0]["trigger"]["value"],
            10_000_000
        );
        assert!(
            body["context_management"]["edits"][0]
                .get("pause_after_compaction")
                .is_none()
        );
    }

    #[tokio::test]
    async fn responses_compaction_appends_a_trigger_and_replays_through_responses() {
        let item = json!({"type":"compaction","id":"cmp_example","encrypted_content":"opaque"});
        let endpoint = http_endpoint(
            200,
            "application/json",
            json!({"output":[item],"usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15}})
                .to_string(),
        )
        .await;
        let provider = provider(&endpoint.url);
        let compacted = provider
            .compact(
                request("openai/gpt-5.5", long_history()),
                "retain pending work",
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(compacted.usage.total_tokens, 15);
        let captured = endpoint.request.await.unwrap();
        assert!(
            captured
                .headers
                .to_lowercase()
                .starts_with("post /responses ")
        );
        let input = captured.body["input"].as_array().unwrap();
        assert_eq!(input.last().unwrap(), &json!({"type":"compaction_trigger"}));
        assert_eq!(captured.body["instructions"], "retain pending work");
        assert_eq!(captured.body["store"], false);

        let stream = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"answer\"}\n\n\
            data: {\"type\":\"response.completed\",\"response\":{\"output\":[],\"usage\":{\"input_tokens\":5,\"output_tokens\":1}}}\n\n";
        let endpoint = http_endpoint(200, "text/event-stream", stream.into()).await;
        let provider = super::tests::provider(&endpoint.url);
        let mut checkpoint = Message::assistant("");
        checkpoint.reasoning_details = compacted.context;
        let mut replay = request("openai/gpt-5.5", vec![checkpoint, Message::user("next")]);
        replay.max_tokens = Some(100);
        let events = provider.complete(replay).collect::<Vec<_>>().await;
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));
        let body = endpoint.request.await.unwrap().body;
        assert_eq!(body["input"][0], item);
        assert_eq!(body["model"], "openai/gpt-5.5");
        assert_eq!(body["max_output_tokens"], 100);
    }

    #[test]
    fn chat_completions_history_does_not_select_a_native_route() {
        let mut assistant = Message::assistant("answer");
        assistant.reasoning_details =
            ReasoningDetails::from_blocks([serde_json::Map::from_iter([
                ("type".into(), json!("reasoning.text")),
                ("text".into(), json!("thinking")),
            ])]);
        let request = request("anthropic/claude-opus-5.5", vec![assistant]);
        assert_eq!(NativeApi::replayed_by(&request), None);
        assert_eq!(NativeApi::for_completion(&request).unwrap(), None);
    }

    #[test]
    fn openai_models_select_responses_when_supported_and_fall_back_otherwise() {
        let plain = request("openai/gpt-6.3-astra", vec![Message::user("hi")]);
        assert_eq!(
            NativeApi::for_completion(&plain).unwrap(),
            Some(NativeApi::Responses)
        );

        let aliased = request("~openai/gpt-6-luna", vec![Message::user("hi")]);
        assert_eq!(
            NativeApi::for_completion(&aliased).unwrap(),
            Some(NativeApi::Responses)
        );

        let mut with_top_k = request("openai/gpt-6.3-astra", vec![Message::user("hi")]);
        with_top_k.sampling.top_k = Some(40);
        assert_eq!(NativeApi::for_completion(&with_top_k).unwrap(), None);

        let mut with_modality = request("openai/gpt-5-image", vec![Message::user("draw")]);
        with_modality.modalities = vec![flashmind_types::Modality::Image];
        assert_eq!(NativeApi::for_completion(&with_modality).unwrap(), None);

        // Non-compaction Responses history still falls back to Chat Completions
        // when the current turn uses an option Responses cannot carry.
        let mut prior = Message::assistant("earlier");
        prior.reasoning_details = ReasoningDetails::native(
            NativeReasoningFormat::Responses,
            vec![json!({"type":"reasoning","id":"rs_1","encrypted_content":"opaque"})],
        );
        let mut fallback = request("openai/gpt-6.3-astra", vec![prior, Message::user("next")]);
        fallback.sampling.top_k = Some(10);
        assert_eq!(NativeApi::for_completion(&fallback).unwrap(), None);

        // A compaction checkpoint cannot be replayed on Chat Completions.
        let mut checkpoint = Message::assistant("");
        checkpoint.reasoning_details = ReasoningDetails::native(
            NativeReasoningFormat::Responses,
            vec![json!({"type":"compaction","encrypted_content":"opaque"})],
        );
        let mut blocked = request(
            "openai/gpt-6.3-astra",
            vec![checkpoint, Message::user("next")],
        );
        blocked.sampling.top_k = Some(10);
        assert!(NativeApi::for_completion(&blocked).is_err());

        // Non-OpenAI models still route to Chat Completions by default.
        let anthropic = request("anthropic/claude-opus-5.5", vec![Message::user("hi")]);
        assert_eq!(NativeApi::for_completion(&anthropic).unwrap(), None);
    }

    #[test]
    fn claude_loads_deferred_tools_through_messages() {
        for (model, budget) in [
            ("claude-haiku-5.5", None),
            ("claude-haiku-4.5", Some(51_200)),
        ] {
            let mut request =
                crate::deferred::tests::request(&format!("openrouter:anthropic/{model}"));
            request.reasoning = ReasoningLevel::High;
            assert_eq!(
                NativeApi::for_completion(&request).unwrap(),
                Some(NativeApi::Messages)
            );

            let body = anthropic::openrouter_request(&request, None).unwrap();
            let deferred: Vec<bool> = body["tools"]
                .as_array()
                .unwrap()
                .iter()
                .map(|tool| tool["defer_loading"] == true)
                .collect();
            assert_eq!(deferred, [true, true, true, false, false]);
            let results: Vec<&Value> = body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|message| message["content"].as_array())
                .flatten()
                .filter(|block| block["type"] == "tool_result")
                .map(|block| &block["content"])
                .collect();
            assert!(results.contains(&&json!([{"type": "tool_reference", "tool_name": "docs"}])));
            // Claude 4.5 refuses the compaction edit and a budget this large.
            assert!(body.get("context_management").is_none());
            assert_eq!(body["max_tokens"], 64_000);
            assert_eq!(body["thinking"]["budget_tokens"].as_u64(), budget);
        }
    }

    #[tokio::test]
    async fn openai_openrouter_completions_use_responses_with_concise_summaries_and_options() {
        let stream = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"gen-example\"}}\n\n",
            "data: {\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":0,\"delta\":\"**Plan**\"}\n\n",
            "data: {\"type\":\"response.reasoning_summary_part.done\",\"output_index\":0,\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":\"**Plan**\"}}\n\n",
            "data: {\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1,\"part\":{\"type\":\"summary_text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":1,\"delta\":\"**Verify**\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"done\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"gen-example\",\"model\":\"openai/gpt-6.3-astra\",\"openrouter_metadata\":{\"endpoints\":{\"available\":[{\"provider\":\"OpenAI\",\"selected\":true}]}},\"output\":[{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":[],\"encrypted_content\":\"opaque\"}],\"usage\":{\"input_tokens\":10,\"output_tokens\":20,\"total_tokens\":30,\"output_tokens_details\":{\"reasoning_tokens\":12},\"cost\":0.0015}}}\n\n",
        );
        let endpoint = http_endpoint(200, "text/event-stream", stream.into()).await;
        let provider = provider(&endpoint.url)
            .with_provider_preferences(ProviderPreferences {
                zdr: Some(true),
                ..Default::default()
            })
            .with_extra_args(serde_json::Map::from_iter([(
                "service_tier".into(),
                json!("priority"),
            )]));
        let mut req = request("openai/gpt-6.3-astra", vec![Message::user("solve")]);
        req.reasoning = ReasoningLevel::High;
        req.session_id = Some("example-session".parse().unwrap());

        let events = provider.complete(req).collect::<Vec<_>>().await;
        let captured = endpoint.request.await.unwrap();
        let headers = captured.headers.to_ascii_lowercase();
        assert!(headers.starts_with("post /responses "), "{headers}");
        assert!(headers.contains("x-openrouter-metadata: enabled"));
        assert_eq!(
            captured.body["reasoning"],
            json!({"effort": "high", "summary": "concise"})
        );
        assert_eq!(captured.body["provider"]["zdr"], true);
        assert_eq!(captured.body["session_id"], "example-session");
        assert_eq!(captured.body["prompt_cache_key"], "example-session");
        assert_eq!(captured.body["service_tier"], "priority");
        assert_eq!(
            captured.body["plugins"],
            json!([{"id": "context-compression", "enabled": false}])
        );

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut usage = None;
        for event in events {
            match event.unwrap() {
                StreamEvent::ReasoningDelta(delta) => reasoning.push_str(&delta),
                StreamEvent::ContentDelta(delta) => content.push_str(&delta),
                StreamEvent::Usage(u) => usage = Some(u),
                _ => {}
            }
        }
        assert_eq!(reasoning, "**Plan**\n\n**Verify**");
        assert_eq!(content, "done");
        let usage = usage.unwrap();
        assert_eq!(usage.provider.as_deref(), Some("OpenAI"));
        assert_eq!(usage.billed_usd, Some("0.0015".parse().unwrap()));
        assert_eq!(usage.reasoning_tokens, 12);
    }

    async fn scripted_server(
        responses: Vec<(u16, &'static str, String)>,
    ) -> (String, tokio::task::JoinHandle<Vec<(String, Value)>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let mut captured = Vec::new();
            for (status, content_type, body) in responses {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut raw = Vec::new();
                while !raw.windows(4).any(|w| w == b"\r\n\r\n") {
                    raw.push(socket.read_u8().await.unwrap());
                }
                let header_end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
                let headers = String::from_utf8(raw[..header_end].to_vec()).unwrap();
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().ok())?
                    })
                    .unwrap_or(0);
                let mut req_body = vec![0; length];
                if length > 0 {
                    socket.read_exact(&mut req_body).await.unwrap();
                }
                let parsed = if req_body.is_empty() {
                    Value::Null
                } else {
                    serde_json::from_slice(&req_body).unwrap()
                };
                captured.push((headers, parsed));
                let reason = match status {
                    200 => "OK",
                    400 => "Bad Request",
                    _ => "Error",
                };
                let reply = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(reply.as_bytes()).await.unwrap();
            }
            captured
        });
        (url, task)
    }

    #[tokio::test]
    async fn responses_off_retries_and_caches_mandatory_reasoning_models() {
        let mandatory_err = r#"{"error":{"message":"Reasoning is mandatory for this endpoint and cannot be disabled."}}"#;
        let ok_stream = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n\
            data: {\"type\":\"response.completed\",\"response\":{\"output\":[]}}\n\n";
        let (url, server) = scripted_server(vec![
            (400, "application/json", mandatory_err.into()),
            (200, "text/event-stream", ok_stream.into()),
            (200, "text/event-stream", ok_stream.into()),
        ])
        .await;
        let provider = provider(&url);

        let first = request("openai/gpt-6.3-astra", vec![Message::user("first")]);
        let events = provider.complete(first).collect::<Vec<_>>().await;
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        let second = request("openai/gpt-6.3-astra", vec![Message::user("second")]);
        let events = provider.complete(second).collect::<Vec<_>>().await;
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        let captured = server.await.unwrap();
        assert_eq!(captured.len(), 3);
        assert_eq!(captured[0].1["reasoning"], json!({"enabled": false}));
        assert!(captured[1].1.get("reasoning").is_none());
        assert!(captured[2].1.get("reasoning").is_none());
    }

    #[tokio::test]
    async fn loaded_tools_move_to_the_tool_list_when_an_endpoint_refuses_them_in_the_input() {
        let refused = r#"{"error":{"message":"Invalid value: 'additional_tools'."}}"#;
        let ok_stream = "data: {\"type\":\"response.completed\",\"response\":{\"output\":[]}}\n\n";
        let (url, server) = scripted_server(vec![
            (400, "application/json", refused.into()),
            (200, "text/event-stream", ok_stream.into()),
            (200, "text/event-stream", ok_stream.into()),
        ])
        .await;
        let provider = provider(&url);

        for _ in 0..2 {
            let request = crate::deferred::tests::request("openrouter:openai/gpt-6.3-astra");
            let events = provider.complete(request).collect::<Vec<_>>().await;
            assert!(matches!(events.last(), Some(Ok(StreamEvent::Finished(_)))));
        }

        let captured = server.await.unwrap();
        let listed = |body: &Value| -> Vec<String> {
            body["tools"][0]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .map(|tool| tool["name"].as_str().unwrap().to_owned())
                .collect()
        };
        assert_eq!(listed(&captured[0].1), ["read", "tool_search"]);
        for (_, body) in &captured[1..] {
            assert_eq!(listed(body), ["read", "tool_search", "docs", "mail"]);
            assert!(!body["input"].to_string().contains("additional_tools"));
        }
    }

    #[tokio::test]
    async fn interrupted_responses_stream_recovers_usage_from_generation_endpoint() {
        let interrupted_stream = "data: {\"type\":\"response.created\",\"response\":{\"id\":\"gen-example-1\"}}\n\n\
             data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n";
        let invoice = json!({"data": {
            "model": "openai/gpt-6.3-astra",
            "total_cost": 0.0042,
            "native_tokens_prompt": 25,
            "native_tokens_cached": 10,
            "native_tokens_completion": 8,
            "provider_name": "OpenAI"
        }})
        .to_string();
        let (url, server) = scripted_server(vec![
            (200, "text/event-stream", interrupted_stream.into()),
            (200, "application/json", invoice),
        ])
        .await;
        let provider = provider(&url);
        let req = request("openai/gpt-6.3-astra", vec![Message::user("hello")]);
        let events = provider.complete(req).collect::<Vec<_>>().await;
        let usage = events.iter().find_map(|event| match event {
            Ok(StreamEvent::Usage(usage)) => Some(usage.clone()),
            _ => None,
        });
        let usage = usage.expect("generation fallback usage");
        assert_eq!(usage.billed_usd, Some("0.0042".parse().unwrap()));
        assert_eq!(usage.provider.as_deref(), Some("OpenAI"));
        assert_eq!(usage.prompt_tokens, 25);
        assert_eq!(usage.cache_read_tokens, 10);
        assert_eq!(usage.completion_tokens, 8);
        assert!(events.last().unwrap().is_err());

        let captured = server.await.unwrap();
        assert!(
            captured[1]
                .0
                .starts_with("GET /generation?id=gen-example-1 ")
        );
    }

    #[tokio::test]
    async fn openai_with_unsupported_responses_option_falls_back_to_chat_completions() {
        let chat_stream = "data: {\"choices\":[{\"delta\":{\"content\":\"from-chat\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let endpoint = http_endpoint(200, "text/event-stream", chat_stream.into()).await;
        let provider = provider(&endpoint.url);
        let mut req = request("openai/gpt-6.3-astra", vec![Message::user("hello")]);
        req.sampling.top_k = Some(40);
        let events = provider.complete(req).collect::<Vec<_>>().await;
        assert!(events.iter().any(
            |event| matches!(event, Ok(StreamEvent::ContentDelta(text)) if text == "from-chat")
        ));
        let captured = endpoint.request.await.unwrap();
        assert!(
            captured
                .headers
                .to_ascii_lowercase()
                .starts_with("post /chat/completions ")
        );
    }

    #[tokio::test]
    async fn openai_openrouter_respects_explicit_reasoning_summary_and_replays_tool_turns() {
        let output = json!([
            {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"**Check tool**"}],"encrypted_content":"opaque"},
            {"type":"function_call","id":"fc_1","call_id":"call_1","namespace":"flsh","name":"lookup","arguments":"{\"q\":\"test\"}","status":"completed"}
        ]);
        let turn1 = format!(
            "data: {{\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{}}}\n\n\
             data: {{\"type\":\"response.function_call_arguments.delta\",\"output_index\":1,\"delta\":\"{{\\\"q\\\":\\\"test\\\"}}\"}}\n\n\
             data: {{\"type\":\"response.completed\",\"response\":{{\"output\":{}}}}}\n\n",
            output[1], output
        );
        let turn2 = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"done\"}\n\n\
            data: {\"type\":\"response.completed\",\"response\":{\"output\":[]}}\n\n";
        let (url, server) = scripted_server(vec![
            (200, "text/event-stream", turn1),
            (200, "text/event-stream", turn2.into()),
        ])
        .await;
        let provider = provider(&url);
        let mut req1 = request("openai/gpt-6.3-astra", vec![Message::user("lookup test")])
            .with_reasoning_summary(ReasoningSummary::Detailed);
        req1.reasoning = ReasoningLevel::Medium;
        let events = provider.complete(req1).collect::<Vec<_>>().await;
        let mut details = ReasoningDetails::default();
        for event in events {
            if let StreamEvent::ReasoningDetailsDelta(delta) = event.unwrap() {
                details.append(delta);
            }
        }
        let mut assistant = Message::assistant_with_tool_calls(
            "",
            vec![flashmind_types::ToolCall {
                id: "call_1".into(),
                name: "lookup".into(),
                arguments: json!({"q": "test"}),
            }],
        );
        assistant.reasoning_details = details;
        let mut req2 = request(
            "openai/gpt-6.3-astra",
            vec![
                Message::user("lookup test"),
                assistant,
                Message::tool_result("call_1", "result"),
            ],
        );
        req2.reasoning = ReasoningLevel::Medium;
        let events = provider.complete(req2).collect::<Vec<_>>().await;
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        let captured = server.await.unwrap();
        assert_eq!(captured[0].1["reasoning"]["summary"], "detailed");
        assert_eq!(captured[1].1["reasoning"]["summary"], "concise");
        assert_eq!(
            &captured[1].1["input"].as_array().unwrap()[1..3],
            output.as_array().unwrap()
        );
        assert_eq!(captured[1].1["input"][3]["type"], "function_call_output");
        assert_eq!(captured[1].1["input"][3]["call_id"], "call_1");
    }
}
