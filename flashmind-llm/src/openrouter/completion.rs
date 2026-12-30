//! Sends a completion to one of OpenRouter's endpoints and streams the answer.

use std::collections::HashSet;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_stream::stream;
use flashmind_types::model::Provider;
use flashmind_types::{LlmError, Model, StreamEvent};
use futures_util::Stream;
use ratelimit::Ratelimiter;
use reqwest::{Client, RequestBuilder, Response};
use serde_json::Value;

use super::native::NativeApi;
use super::{OpenRouterProvider, attribute, generation_usage, is_mandatory_reasoning_error};
use crate::http::{
    RequestTimer, error_body, send_stream_with_retry, streaming_http_client, wait_for_rate_limit,
};
use crate::sse::{completion_request_error, tracked_sse_stream};
use crate::{anthropic, responses};

/// One OpenRouter endpoint, with everything needed to send a request again.
pub(super) struct Endpoint {
    client: Client,
    /// `None` for Chat Completions.
    api: Option<NativeApi>,
    url: String,
    generation_url: String,
    api_key: String,
    app_name: String,
    rate_limiter: Arc<Ratelimiter>,
    mandatory_reasoning: Arc<Mutex<HashSet<String>>>,
    lists_loaded_tools: Arc<Mutex<HashSet<String>>>,
    start_timeout: Duration,
    idle_timeout: Duration,
}

impl OpenRouterProvider {
    pub(super) fn endpoint(&self, api: Option<NativeApi>, model: &Model) -> Endpoint {
        let (start_timeout, idle_timeout) = self.stream_timeouts(model);
        let path = api.map_or("chat/completions", NativeApi::path);
        Endpoint {
            client: streaming_http_client(),
            api,
            url: format!("{}/{path}", self.native_base_url),
            generation_url: format!("{}/generation", self.native_base_url),
            api_key: self.api_key.clone(),
            app_name: self.app_name.clone(),
            rate_limiter: Arc::clone(&self.rate_limiter),
            mandatory_reasoning: Arc::clone(&self.mandatory_reasoning),
            lists_loaded_tools: Arc::clone(&self.lists_loaded_tools),
            start_timeout,
            idle_timeout,
        }
    }
}

impl Endpoint {
    pub(super) fn post(&self, body: &Value) -> RequestBuilder {
        let request = self
            .client
            .post(&self.url)
            .bearer_auth(&self.api_key)
            .json(body);
        let request = match self.api {
            None => request,
            Some(NativeApi::Messages) => request
                .header("anthropic-version", anthropic::ANTHROPIC_VERSION)
                .header("anthropic-beta", anthropic::OPENROUTER_COMPACTION_BETA),
            Some(NativeApi::Responses) => request.header("X-OpenRouter-Metadata", "enabled"),
        };
        attribute(request, &self.app_name)
    }

    /// Two refusals can be worked around, but a request is sent again only once.
    async fn send(
        &self,
        model: &Model,
        mut body: Value,
        reasoning_disabled: bool,
    ) -> anyhow::Result<Response> {
        let provider = Provider::OpenRouter.to_string();
        let mut retried = false;
        loop {
            wait_for_rate_limit(&self.rate_limiter).await;
            let response = send_stream_with_retry(|| self.post(&body))
                .await
                .map_err(|error| completion_request_error(&provider, error))?;
            let status = response.status();
            if status.is_success() {
                return Ok(response);
            }
            let text = error_body(response, self.idle_timeout).await?;
            let refused_by =
                if !retried && reasoning_disabled && is_mandatory_reasoning_error(status, &text) {
                    if let Some(fields) = body.as_object_mut() {
                        fields.remove("reasoning");
                    }
                    &self.mandatory_reasoning
                } else if !retried
                    && self.api == Some(NativeApi::Responses)
                    && responses::refuses_loaded_tools(status, &text)
                    && responses::list_loaded_tools(&mut body)
                {
                    &self.lists_loaded_tools
                } else {
                    tracing::debug!(
                        %model,
                        status = status.as_u16(),
                        response_bytes = text.len(),
                        "Completion request failed"
                    );
                    let mut code = status.as_u16().to_string();
                    if self.api.is_none() {
                        code.push(' ');
                        code.push_str(status.canonical_reason().unwrap_or("Unknown"));
                    }
                    let message = format!("{provider} error: API error {code}: {text}");
                    return Err(LlmError::classify(message).into());
                };
            tracing::debug!(%model, "Sending the request again without the refused option");
            if let Ok(mut models) = refused_by.lock() {
                models.insert(model.name().to_owned());
            }
            retried = true;
        }
    }

    /// `reasoning_disabled` tells whether `body` turns reasoning off.
    pub(super) fn stream(
        self,
        model: Model,
        body: Value,
        reasoning_disabled: bool,
    ) -> impl Stream<Item = anyhow::Result<StreamEvent>> + Send {
        tracing::debug!(%model, api = ?self.api, "Sending completion through OpenRouter");
        stream! {
            let timer = RequestTimer::start();
            let response = match self.send(&model, body, reasoning_disabled).await {
                Ok(response) => response,
                Err(error) => {
                    timer.failed();
                    yield Err(error);
                    return;
                }
            };
            let mut generation = None;
            let mut reported = None;
            let mut terminal = None;
            {
                let (start, idle) = (self.start_timeout, self.idle_timeout);
                let events: Pin<Box<dyn Stream<Item = anyhow::Result<StreamEvent>> + Send + '_>> =
                    match self.api {
                        None => Box::pin(tracked_sse_stream(response, &mut generation, start, idle)),
                        Some(NativeApi::Messages) => anthropic::stream_messages(response, start, idle),
                        Some(NativeApi::Responses) => Box::pin(responses::tracked_response_stream(
                            response,
                            &mut generation,
                            start,
                            idle,
                        )),
                    };
                for await event in events {
                    match event {
                        // Messages has no invoice to wait for, and sends its
                        // reasoning after its usage.
                        Ok(StreamEvent::Usage(usage)) if self.api != Some(NativeApi::Messages) => {
                            reported = Some(usage);
                        }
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
                && let Ok(usage) = generation_usage(
                    self.client.get(&self.generation_url).bearer_auth(&self.api_key),
                    id,
                    reported.clone().unwrap_or_default(),
                )
                .await
            {
                reported = Some(usage);
            }
            if let Some(usage) = reported {
                yield Ok(StreamEvent::Usage(usage));
            }
            if let Some(event) = terminal {
                if event.is_err() {
                    timer.failed();
                    yield event;
                    return;
                }
                yield event;
            }
            timer.completed();
        }
    }
}
