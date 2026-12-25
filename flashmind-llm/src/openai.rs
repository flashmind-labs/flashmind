//! OpenAI-compatible provider — works with OpenAI, vLLM, and any API
//! following the OpenAI chat completions format.
//!
//! Supports gzip compression, per-model URL routing, and auto-discovery of
//! model context windows via the `/v1/models` endpoint.
//!
//! See <https://platform.openai.com/docs/api-reference/chat> for the API reference.

use std::collections::HashMap;
#[cfg(feature = "request-compression")]
use std::io::Write;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use anyhow::Context;
use async_stream::stream;
use async_trait::async_trait;
#[cfg(feature = "request-compression")]
use flate2::Compression;
#[cfg(feature = "request-compression")]
use flate2::write::GzEncoder;
#[cfg(test)]
use futures_util::StreamExt;
use metrics;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::http::{
    http_client_builder, send_stream_with_retry, send_with_retry, streaming_client_builder,
    stt_stream, tts_stream, wait_for_rate_limit,
};
use crate::openai_compat::boundless_credits::Credits;
use crate::openai_compat::models::{CatalogModel, ModelsResponse, subq_model_defaults};
use crate::openai_compat::{OpenAiCompatProfile, endpoint_url};
use crate::oss_capabilities;
use crate::request_builder::{RequestConfig, build_openai_compat_request};
use crate::sse::{process_sse_stream, stream_timeouts_for_model};
use crate::wire_types::ApiContent;
use flashmind_types::model::Provider;
use flashmind_types::{
    CompletionRequest, CompletionStream, CreditBalance, FinishReason, ImageEditRequest,
    ImageOutputFormat, LlmError, LlmErrorKind, LlmProvider, ModelCapabilities, ModelInfo,
    StreamEvent,
};
use ratelimit::Ratelimiter;
use serde_json::Value;

const DEFAULT_OPENAI_URL: &str = "https://api.openai.com/";

/// Thread-safe routing table that maps model names to custom API endpoints.
///
/// Used by [`OpenAiProvider`] to route requests to compatible backends (vLLM, LiteLLM, local servers).
pub type RoutingTable = Arc<RwLock<HashMap<String, Url>>>;

/// Callback for dynamic request body mutation before sending.
///
/// Receives the serialized JSON body and the original `CompletionRequest`.
/// Use this to add, remove, or modify fields based on request context.
pub type TransformBodyFn = Arc<dyn Fn(&mut Value, &CompletionRequest) + Send + Sync>;

/// OpenAI-compatible provider with SSE streaming.
///
/// Works with the OpenAI API, vLLM, and any service implementing the
/// OpenAI `/v1/chat/completions` and `/v1/models` endpoints.
///
/// Use [`OpenAiProvider::builder`] for full customization (name, extra body
/// params, transform callbacks) or [`OpenAiProvider::new`] for the basic
/// constructor.
pub struct OpenAiProvider {
    client: Client,
    streaming_client: Client,
    base_url: Url,
    api_key: Option<String>,
    catalog: Arc<RwLock<HashMap<String, CatalogModel>>>,
    /// Per-model URL overrides. Checked per-request; falls back to `base_url`.
    routing: RoutingTable,
    /// Whether to gzip request bodies.
    #[cfg(feature = "request-compression")]
    compression: bool,
    /// Request rate limiter.
    rate_limiter: Option<Arc<Ratelimiter>>,
    /// Custom provider name. When set, `fn name()` returns this instead of `"openai"`.
    custom_name: Option<String>,
    provider_id: Provider,
    profile: Option<OpenAiCompatProfile>,
    cache_routing: Option<bool>,
    /// Extra JSON merged into every chat completion request body.
    extra_body: Option<Value>,
    extra_args: serde_json::Map<String, Value>,
    /// Optional callback for dynamic request body mutation.
    transform_body: Option<TransformBodyFn>,
}

impl OpenAiProvider {
    /// Create a new OpenAI-compatible provider.
    ///
    /// # Arguments
    /// * `base_url` — Optional base URL. Defaults to `https://api.openai.com/v1`.
    /// * `api_key` — API key. May be `None` for local endpoints that don't require authentication.
    /// * `routing` — Model-to-endpoint routing table for multi-backend setups.
    /// * `compression` — Enable response compression.
    /// * `rate_limiter` — Optional rate limiter for request throttling.
    pub fn new(
        base_url: Option<String>,
        api_key: Option<String>,
        routing: RoutingTable,
        compression: bool,
        rate_limiter: Option<Arc<Ratelimiter>>,
    ) -> anyhow::Result<Self> {
        #[cfg(not(feature = "request-compression"))]
        anyhow::ensure!(
            !compression,
            "request compression requires the request-compression feature"
        );
        let raw = base_url.unwrap_or_else(|| DEFAULT_OPENAI_URL.into());
        let base_url = Url::parse(&raw).with_context(|| format!("invalid OpenAI URL '{raw}'"))?;
        let client_builder = http_client_builder()
            .connect_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(120));
        let streaming_builder = streaming_client_builder();

        #[cfg(feature = "http-compression")]
        let (client_builder, streaming_builder) = if compression {
            (client_builder.gzip(true), streaming_builder.gzip(true))
        } else {
            (client_builder, streaming_builder)
        };

        let client = client_builder.build().context("building HTTP client")?;
        let streaming_client = streaming_builder
            .build()
            .context("building streaming HTTP client")?;
        Ok(Self {
            client,
            streaming_client,
            base_url,
            api_key,
            catalog: Arc::new(RwLock::new(HashMap::new())),
            routing,
            #[cfg(feature = "request-compression")]
            compression,
            rate_limiter,
            custom_name: None,
            provider_id: Provider::OpenAi,
            profile: None,
            cache_routing: None,
            extra_body: None,
            extra_args: serde_json::Map::new(),
            transform_body: None,
        })
    }

    /// Create a builder for a customised OpenAI-compatible provider.
    ///
    /// ```rust,ignore
    /// let provider = OpenAiProvider::builder("http://localhost:8000/")
    ///     .name("vllm")
    ///     .api_key("sk-...")
    ///     .extra_body(serde_json::json!({"guided_json": {"type": "object"}}))
    ///     .build();
    /// ```
    pub fn builder(base_url: impl Into<String>) -> OpenAiProviderBuilder {
        OpenAiProviderBuilder::new(base_url)
    }

    /// Build a full URL by appending a path to the base URL.
    /// Uses the routing table to resolve model-specific URLs, falling back to `base_url`.
    fn url_for_model(&self, path: &str, model: &str) -> Url {
        let base = {
            let table = self.routing.read().expect("routing table lock");
            table.get(model).cloned()
        }
        .unwrap_or_else(|| self.base_url.clone());

        endpoint_url(&base, path)
    }

    /// Build a full URL by appending a path to the base URL.
    fn url(&self, path: &str) -> Url {
        endpoint_url(&self.base_url, path)
    }

    fn cached_model(&self, name: &str) -> Option<CatalogModel> {
        match self.catalog.read() {
            Ok(models) => models.get(name).cloned(),
            Err(_) => {
                tracing::warn!("Model catalog lock poisoned; skipping cached metadata");
                None
            }
        }
    }

    async fn fetch_models(&self, url: Url) -> Option<Vec<ModelInfo>> {
        let response = match send_with_retry(|| {
            self.authed_request(reqwest::Method::GET, url.clone())
        })
        .await
        {
            Ok(response) => response,
            Err(error) => {
                tracing::debug!(%error, "Model discovery unavailable");
                return None;
            }
        };
        if !response.status().is_success() {
            return None;
        }
        let list = match response.json::<ModelsResponse>().await {
            Ok(list) => list,
            Err(error) => {
                tracing::debug!(%error, "Could not decode model catalog");
                return None;
            }
        };
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&url));
        let models: Vec<_> = list
            .entries()
            .into_iter()
            .map(|entry| CatalogModel {
                reasoning_efforts: entry.reasoning_efforts(),
                info: entry.into_info(profile),
            })
            .collect();
        match self.catalog.write() {
            Ok(mut catalog) => {
                for model in &models {
                    catalog.insert(model.info.id.clone(), model.clone());
                }
            }
            Err(_) => tracing::warn!("Model catalog lock poisoned; metadata will not be cached"),
        }
        Some(models.into_iter().map(|model| model.info).collect())
    }

    /// Build a request with optional Bearer auth.
    fn authed_request(&self, method: reqwest::Method, url: Url) -> reqwest::RequestBuilder {
        let mut req = self.client.request(method, url.as_str());
        if let Some(ref key) = self.api_key {
            req = req.bearer_auth(key);
        }
        req
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    fn name(&self) -> &str {
        self.custom_name.as_deref().unwrap_or("openai")
    }

    fn provider(&self) -> Provider {
        self.provider_id.clone()
    }

    async fn credit_balance(&self) -> anyhow::Result<Option<CreditBalance>> {
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&self.base_url));
        if profile != OpenAiCompatProfile::Boundless {
            return Ok(None);
        }
        let response = self
            .authed_request(reqwest::Method::GET, self.url("v1/credits"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .map_err(reqwest::Error::without_url)
            .context("Boundless credit request failed")?;
        if !response.status().is_success() {
            anyhow::bail!(
                "Boundless credit request returned HTTP {}",
                response.status()
            );
        }
        let credits: Credits = response
            .json()
            .await
            .map_err(reqwest::Error::without_url)
            .context("invalid Boundless credit response")?;
        Ok(Some(credits.into_balance()))
    }

    async fn context_window(&self, model: &flashmind_types::Model) -> Option<u32> {
        if let Some(model) = self
            .cached_model(model.capability_name())
            .or_else(|| self.cached_model(model.name()))
        {
            return model.info.context_length;
        }
        let url = self.url_for_model("v1/models", model.name());
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&url));
        if let Some(_) = self.fetch_models(url).await
            && let Some(length) = self
                .cached_model(model.capability_name())
                .or_else(|| self.cached_model(model.name()))
                .and_then(|model| model.info.context_length)
        {
            return Some(length);
        }
        (profile == OpenAiCompatProfile::Subq)
            .then(|| subq_model_defaults(model.capability_name()))
            .flatten()
            .map(|defaults| defaults.context_length)
    }

    async fn capabilities(&self, model: &flashmind_types::Model) -> ModelCapabilities {
        // Use real_name for capability lookups if alias is set
        let lookup_name = model.capability_name();
        if let Some(known) = self
            .cached_model(model.capability_name())
            .or_else(|| self.cached_model(model.name()))
        {
            return known.info.capabilities;
        }
        let url = self.url_for_model("v1/models", model.name());
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&url));
        // Discovery is optional; fall back to known local capabilities if unavailable.
        if let Some(models) = self.fetch_models(url).await
            && let Some(known) = models
                .iter()
                .find(|entry| entry.id == model.capability_name() || entry.id == model.name())
        {
            return known.capabilities;
        }
        if profile == OpenAiCompatProfile::Subq
            && let Some(defaults) = subq_model_defaults(lookup_name)
        {
            return defaults.capabilities;
        }

        // First check our registry of known open-source models
        if let Some(caps) = oss_capabilities::get_oss_capabilities(lookup_name) {
            return caps;
        }

        // Fallback for unknown models: assume no vision/media capabilities.
        // Most custom models on OpenAI-compatible endpoints (vLLM, etc.) are text-only.
        // Known vision models should be in the OSS capabilities registry.
        ModelCapabilities {
            tool_calling: true,
            images: false,
            reasoning: false,
            documents: false,
            video: false,
            audio: false,
            ..Default::default()
        }
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        let client = self.streaming_client.clone();
        let (start_timeout, idle_timeout) = stream_timeouts_for_model(&request.model, None, None);
        let url = self.url_for_model("v1/chat/completions", request.model.name());
        let api_key = self.api_key.clone();
        let rate_limiter = self.rate_limiter.clone();
        let provider_str = self.provider().to_string();
        #[cfg(feature = "request-compression")]
        let compression = self.compression;
        let extra_body = self.extra_body.clone();
        let extra_args = self.extra_args.clone();
        let transform_body = self.transform_body.clone();
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&url));
        let cache_routing = self.cache_routing;
        let reasoning_efforts = self
            .cached_model(request.model.capability_name())
            .or_else(|| self.cached_model(request.model.name()))
            .map(|model| model.reasoning_efforts)
            .unwrap_or_default();

        Box::pin(stream! {
            let start = std::time::Instant::now();
            metrics::counter!("llm.requests.started").increment(1);
            let config = RequestConfig::default();
            let (mut base, _meta) = build_openai_compat_request(&request, &config);

            // vLLM and other compatible endpoints may not support the developer role;
            // fall back to user wrapped in <system> tags for non-OpenAI targets.
            if profile != OpenAiCompatProfile::OpenAi {
                for msg in &mut base.messages {
                    if msg.role == "developer" {
                        msg.role = "user".into();
                        if let ApiContent::Text(ref mut text) = msg.content {
                            *text = format!("<system>\n{text}\n</system>");
                        }
                    }
                }
            }

            let json_bytes = serde_json::to_value(&base).map_err(anyhow::Error::from).and_then(|mut body| {
                profile.prepare_body(&mut body, &request, cache_routing, &reasoning_efforts);
                if let Some(ref extra) = extra_body {
                    deep_merge(&mut body, extra);
                }
                body = crate::http::add_extra_args(body, &extra_args)?;
                if let Some(ref transform) = transform_body {
                    transform(&mut body, &request);
                }
                Ok(serde_json::to_vec(&body)?)
            });
            let json_bytes = match json_bytes {
                Ok(bytes) => bytes,
                Err(e) => {
                    metrics::counter!("llm.requests.errors").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                    yield Err(anyhow::anyhow!("{} error: Failed to serialize request: {}", provider_str, e));
                    return;
                }
            };

            tracing::debug!(model = %request.model, url = %url, "Sending OpenAI completion request");

            #[cfg(feature = "request-compression")]
            let mut req = if compression {
                let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
                if let Err(e) = encoder.write_all(&json_bytes) {
                    metrics::counter!("llm.requests.errors").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                    yield Err(anyhow::anyhow!("{} error: Failed to compress request: {}", provider_str, e));
                    return;
                }
                let compressed = match encoder.finish() {
                    Ok(b) => b,
                    Err(e) => {
                        metrics::counter!("llm.requests.errors").increment(1);
                        metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                        yield Err(anyhow::anyhow!("{} error: Failed to finish compression: {}", provider_str, e));
                        return;
                    }
                };

                tracing::debug!(
                    original = json_bytes.len(),
                    compressed = compressed.len(),
                    ratio = format!("{:.1}%", (compressed.len() as f64 / json_bytes.len() as f64) * 100.0),
                    "Compressed request body"
                );

                client
                    .post(url.as_str())
                    .header("Content-Encoding", "gzip")
                    .header("Content-Type", "application/json")
                    .body(compressed)
            } else {
                client
                    .post(url.as_str())
                    .header("Content-Type", "application/json")
                    .body(json_bytes)
            };

            #[cfg(not(feature = "request-compression"))]
            let mut req = client
                .post(url.as_str())
                .header("Content-Type", "application/json")
                .body(json_bytes);

            if profile == OpenAiCompatProfile::Fireworks && profile.cache_routing(cache_routing)
                && let Some(session) = &request.session_id {
                req = req.header("x-session-affinity", session.as_str());
            }
            if let Some(ref key) = api_key {
                req = req.bearer_auth(key);
            }

            // Wait for rate limiter before sending (if configured)
            if let Some(ref limiter) = rate_limiter {
                wait_for_rate_limit(limiter).await;
            }

            let response = match send_stream_with_retry(|| req.try_clone().expect("cloneable request")).await {
                Ok(r) => r,
                Err(e) => {
                    metrics::counter!("llm.requests.errors").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                    yield Err(e.context(format!("{provider_str} error: OpenAI request failed")));
                    return;
                }
            };

            if !response.status().is_success() {
                let status = response.status();
                let body = match tokio::time::timeout(idle_timeout, response.text()).await {
                    Ok(text) => text.unwrap_or_default(),
                    Err(_) => {
                        metrics::counter!("llm.requests.errors").increment(1);
                        metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                        yield Err(LlmError::new(LlmErrorKind::StreamError, "LLM error response body timed out").into());
                        return;
                    }
                };
                let msg = format!(
                    "{} error: OpenAI API error {}: {}",
                    provider_str, status, body
                );
                yield Err(LlmError::classify(msg).into());
                metrics::counter!("llm.requests.errors").increment(1);
                metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                return;
            }

            for await event in process_sse_stream(response, start_timeout, idle_timeout) {
                if let Ok(StreamEvent::Finished(finish_reason)) = &event {
                    metrics::counter!("llm.finish_reason", "reason" => finish_reason.to_string()).increment(1);
                }
                let failed = event.is_err();
                yield event;
                if failed {
                    metrics::counter!("llm.requests.errors").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                    return;
                }
            }
            metrics::counter!("llm.requests.completed").increment(1);
            metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
        })
    }

    fn update_routing(&self, routing: &HashMap<String, String>) {
        let new_map: HashMap<String, Url> = routing
            .iter()
            .filter_map(|(model, url_str)| {
                Url::parse(url_str)
                    .map(|url| (model.clone(), url))
                    .map_err(|e| tracing::warn!("Invalid routing URL for model '{}': {}", model, e))
                    .ok()
            })
            .collect();

        let mut table = self.routing.write().expect("routing table lock");
        *table = new_map;
    }

    async fn list_voices(&self, _model: &str) -> Option<Vec<flashmind_types::Voice>> {
        let url = self.url("/v1/audio/voices");

        let mut req = self.client.get(url.as_str());
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        #[derive(Deserialize)]
        struct VoicesResponse {
            voices: Vec<VoiceEntry>,
        }
        #[derive(Deserialize)]
        struct VoiceEntry {
            #[serde(alias = "voice_id")]
            id: String,
            name: Option<String>,
        }

        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(parsed) = resp.json::<VoicesResponse>().await {
                    return Some(
                        parsed
                            .voices
                            .into_iter()
                            .map(|v| flashmind_types::Voice {
                                name: v.name.unwrap_or_else(|| v.id.clone()),
                                id: v.id,
                            })
                            .collect(),
                    );
                }
            }
            _ => {}
        }

        // Fallback: static OpenAI voices
        Some(
            [
                "alloy", "ash", "ballad", "coral", "echo", "fable", "onyx", "nova", "sage",
                "shimmer",
            ]
            .into_iter()
            .map(|v| flashmind_types::Voice {
                id: v.to_string(),
                name: v.to_string(),
            })
            .collect(),
        )
    }

    fn text_to_speech(&self, request: flashmind_types::TtsRequest) -> CompletionStream {
        let url = self.url("/v1/audio/speech");
        let extra = self.extra_args.clone();
        tts_stream(
            self.authed_request(reqwest::Method::POST, url),
            request,
            extra,
        )
    }

    fn transcribe(&self, request: flashmind_types::SttRequest) -> CompletionStream {
        let url = self.url("/v1/audio/transcriptions");
        stt_stream(self.authed_request(reqwest::Method::POST, url), request)
    }

    fn edit_image(&self, request: ImageEditRequest) -> CompletionStream {
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&self.base_url));
        if profile == OpenAiCompatProfile::OpenAi {
            return crate::openai_compat::openai_edit::edit(
                self.authed_request(reqwest::Method::POST, self.url("v1/images/edits")),
                request,
                self.extra_args.clone(),
            );
        }
        if profile != OpenAiCompatProfile::Venice {
            return Box::pin(futures_util::stream::once(async {
                Err(anyhow::anyhow!(
                    "This provider does not support image editing"
                ))
            }));
        }
        let path = if request.images.len() == 1 {
            "v1/image/edit"
        } else {
            "v1/image/multi-edit"
        };
        crate::openai_compat::venice_edit::edit(
            self.authed_request(reqwest::Method::POST, self.url(path)),
            request,
            self.extra_args.clone(),
        )
    }

    fn generate_image(&self, request: flashmind_types::ImageGenRequest) -> CompletionStream {
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&self.base_url));
        let extra = self.extra_args.clone();
        if profile == OpenAiCompatProfile::Zai {
            return crate::openai_compat::zai_images::generate(
                self.authed_request(reqwest::Method::POST, self.url("v1/images/generations")),
                request,
                extra,
            );
        }
        if profile == OpenAiCompatProfile::Fireworks {
            return crate::openai_compat::fireworks_images::generate(
                self.authed_request(
                    reqwest::Method::POST,
                    self.url(
                        "v1/workflows/accounts/fireworks/models/flux-1-schnell-fp8/text_to_image",
                    ),
                ),
                request,
                extra,
            );
        }
        if profile == OpenAiCompatProfile::Venice {
            return crate::openai_compat::venice_images::generate(
                self.authed_request(reqwest::Method::POST, self.url("v1/image/generate")),
                request,
                self.rate_limiter.clone(),
                extra,
            );
        }
        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let url = self.url("/v1/images/generations");
        let rate_limiter = self.rate_limiter.clone();

        Box::pin(async_stream::stream! {
            if request.output_format.is_some() && !matches!(profile, OpenAiCompatProfile::OpenAi | OpenAiCompatProfile::Together) {
                yield Err(anyhow::anyhow!("This provider does not support --format"));
                return;
            }
            if profile != OpenAiCompatProfile::Together && !request.input_references.is_empty() {
                yield Err(anyhow::anyhow!("This provider's image generation endpoint does not support reference images"));
                return;
            }
            if request.aspect_ratio.is_some() {
                yield Err(anyhow::anyhow!("This provider's image API does not support --aspect-ratio; use --size if supported"));
                return;
            }
            #[derive(Serialize)]
            struct ApiImageGenRequest {
                model: String,
                prompt: String,
                #[serde(skip_serializing_if = "Option::is_none")]
                size: Option<String>,
                #[serde(skip_serializing_if = "Option::is_none")]
                quality: Option<String>,
                #[serde(skip_serializing_if = "Option::is_none")]
                style: Option<String>,
                #[serde(skip_serializing_if = "Option::is_none")]
                n: Option<u32>,
                #[serde(skip_serializing_if = "Option::is_none")]
                response_format: Option<&'static str>,
                #[serde(skip_serializing_if = "Option::is_none")]
                width: Option<u32>,
                #[serde(skip_serializing_if = "Option::is_none")]
                height: Option<u32>,
                #[serde(skip_serializing_if = "Option::is_none")]
                output_format: Option<ImageOutputFormat>,
                #[serde(skip_serializing_if = "Vec::is_empty")]
                reference_images: Vec<String>,
            }

            let (size, width, height) = if profile == OpenAiCompatProfile::Together {
                if request.quality.is_some() || request.style.is_some() {
                    yield Err(anyhow::anyhow!("Together image generation does not support quality or style"));
                    return;
                }
                if let Some(size) = &request.size {
                    let Some((width, height)) = size.split_once(['x', 'X']) else {
                        yield Err(anyhow::anyhow!("Together image size must be WIDTHxHEIGHT"));
                        return;
                    };
                    let (Ok(width), Ok(height)) = (width.parse::<u32>(), height.parse::<u32>()) else {
                        yield Err(anyhow::anyhow!("Together image size must be WIDTHxHEIGHT"));
                        return;
                    };
                    (None, Some(width), Some(height))
                } else { (None, None, None) }
            } else { (request.size, None, None) };

            let response_format = match profile {
                OpenAiCompatProfile::Together => Some("base64"),
                // GPT image models always return base64 and refuse this parameter.
                _ if request.model.contains("gpt-image") => None,
                OpenAiCompatProfile::OpenAi if !request.model.starts_with("dall-e") => None,
                _ => Some("b64_json"),
            };
            let api_request = ApiImageGenRequest {
                model: request.model,
                prompt: request.prompt,
                size,
                width,
                height,
                output_format: request.output_format.or((profile == OpenAiCompatProfile::Together).then_some(ImageOutputFormat::Png)),
                reference_images: request.input_references,
                quality: request.quality,
                style: request.style,
                n: request.n,
                response_format,
            };

            let api_request = match serde_json::to_value(api_request).map_err(anyhow::Error::from)
                .and_then(|body| crate::http::add_extra_args(body, &extra)) {
                Ok(body) => body,
                Err(error) => { yield Err(error); return; }
            };
            let mut req = client.post(url.as_str()).json(&api_request);
            if let Some(ref key) = api_key {
                req = req.bearer_auth(key);
            }

            if let Some(ref limiter) = rate_limiter {
                wait_for_rate_limit(limiter).await;
            }

            let response = match send_with_retry(|| req.try_clone().expect("cloneable request")).await {
                Ok(r) => r,
                Err(e) => {
                    yield Err(anyhow::anyhow!("Image generation request failed: {e}"));
                    return;
                }
            };

            if !response.status().is_success() {
                let status = response.status();
                let body = response.text().await.unwrap_or_default();
                yield Err(anyhow::anyhow!("Image generation failed ({status}): {body}"));
                return;
            }

            #[derive(Deserialize)]
            struct ImageResponse {
                data: Vec<ImageData>,
            }
            #[derive(Deserialize)]
            struct ImageData {
                b64_json: String,
                #[serde(default)]
                revised_prompt: Option<String>,
            }

            let parsed: ImageResponse = match response.json().await {
                Ok(p) => p,
                Err(e) => {
                    yield Err(anyhow::anyhow!("Failed to parse image response: {e}"));
                    return;
                }
            };

            for img in parsed.data {
                if let Some(prompt) = &img.revised_prompt {
                    yield Ok(StreamEvent::ContentDelta(format!("Revised prompt: {prompt}\n")));
                }
                use base64::Engine;
                let bytes = match base64::engine::general_purpose::STANDARD.decode(&img.b64_json) {
                    Ok(b) => b,
                    Err(e) => {
                        yield Err(anyhow::anyhow!("Failed to decode image data: {e}"));
                        return;
                    }
                };
                yield Ok(StreamEvent::FileAttachment {
                    filename: String::new(),
                    media_type: request.output_format.unwrap_or(ImageOutputFormat::Png).media_type().into(),
                    data: bytes,
                });
            }
            yield Ok(StreamEvent::Finished(FinishReason::Stop));
        })
    }

    fn generate_video(&self, request: flashmind_types::VideoGenRequest) -> CompletionStream {
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&self.base_url));
        let extra = self.extra_args.clone();
        if profile == OpenAiCompatProfile::Together {
            let mut base = self.base_url.clone();
            let path = base
                .path()
                .trim_end_matches('/')
                .strip_suffix("/v1")
                .unwrap_or(base.path().trim_end_matches('/'));
            base.set_path(&format!("{path}/v2/videos"));
            return crate::openai_compat::together_video::generate(
                self.authed_request(reqwest::Method::POST, base.clone()),
                self.authed_request(reqwest::Method::GET, base),
                request,
                extra,
            );
        }
        if profile == OpenAiCompatProfile::Venice {
            return crate::openai_compat::venice_video::generate(
                self.authed_request(reqwest::Method::POST, self.url("v1/video/queue")),
                self.authed_request(reqwest::Method::POST, self.url("v1/video/retrieve")),
                request,
                extra,
            );
        }
        Box::pin(futures_util::stream::once(async {
            Err(anyhow::anyhow!(
                "Video generation is not supported for this provider"
            ))
        }))
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        let mut models = self.fetch_models(self.url("v1/models")).await?;
        let profile = self
            .profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(&self.base_url));
        if profile == OpenAiCompatProfile::Venice {
            for (kind, category) in [
                ("image", flashmind_types::ModelCategory::ImageGeneration),
                ("inpaint", flashmind_types::ModelCategory::ImageEditing),
                ("video", flashmind_types::ModelCategory::VideoGeneration),
            ] {
                let mut url = self.url("v1/models");
                url.query_pairs_mut().append_pair("type", kind);
                if let Some(media) = self.fetch_models(url).await {
                    for mut model in media {
                        match category {
                            flashmind_types::ModelCategory::ImageGeneration => {
                                model.capabilities.image_generation = true
                            }
                            flashmind_types::ModelCategory::ImageEditing => {
                                model.image.editing = true
                            }
                            flashmind_types::ModelCategory::VideoGeneration => {
                                model.capabilities.video_generation = true
                            }
                            _ => unreachable!("the media categories are fixed"),
                        }
                        model.categories = vec![category];
                        if let Some(existing) =
                            models.iter_mut().find(|existing| existing.id == model.id)
                        {
                            if !existing.categories.contains(&category) {
                                existing.categories.push(category);
                            }
                            existing.capabilities.image_generation |=
                                model.capabilities.image_generation;
                            existing.image.editing |= model.image.editing;
                            existing.capabilities.video_generation |=
                                model.capabilities.video_generation;
                            existing.image.style_references = model
                                .image
                                .style_references
                                .or(existing.image.style_references);
                            existing.image.max_edit_images = model
                                .image
                                .max_edit_images
                                .or(existing.image.max_edit_images);
                        } else {
                            models.push(model);
                        }
                    }
                } else {
                    tracing::warn!(kind, "Venice model catalog unavailable");
                }
            }
        }
        Some(models)
    }
}

// ---------------------------------------------------------------------------
// Deep merge
// ---------------------------------------------------------------------------

/// Recursively merge `source` into `target`. For overlapping object keys the
/// values are merged recursively; all other types (arrays, scalars, nulls) in
/// `source` overwrite the corresponding entry in `target`.
fn deep_merge(target: &mut Value, source: &Value) {
    match (target, source) {
        (Value::Object(t), Value::Object(s)) => {
            for (key, src_val) in s {
                let entry = t.entry(key.clone()).or_insert(Value::Null);
                deep_merge(entry, src_val);
            }
        }
        (target, source) => {
            *target = source.clone();
        }
    }
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

/// Builder for [`OpenAiProvider`] with full customisation support.
///
/// ```rust,ignore
/// let provider = OpenAiProvider::builder("http://localhost:8000/")
///     .name("vllm")
///     .api_key("sk-...")
///     .extra_body(serde_json::json!({"guided_json": {"type": "object"}}))
///     .build();
/// ```
pub struct OpenAiProviderBuilder {
    base_url: String,
    api_key: Option<String>,
    routing: RoutingTable,
    compression: bool,
    rate_limiter: Option<Arc<Ratelimiter>>,
    custom_name: Option<String>,
    provider_id: Provider,
    profile: Option<OpenAiCompatProfile>,
    cache_routing: Option<bool>,
    extra_body: Option<Value>,
    extra_args: serde_json::Map<String, Value>,
    transform_body: Option<TransformBodyFn>,
}

impl OpenAiProviderBuilder {
    fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: None,
            routing: RoutingTable::default(),
            compression: false,
            rate_limiter: None,
            custom_name: None,
            provider_id: Provider::OpenAi,
            profile: None,
            cache_routing: None,
            extra_body: None,
            extra_args: serde_json::Map::new(),
            transform_body: None,
        }
    }

    /// Set the provider name returned by `LlmProvider::name()`.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.custom_name = Some(name.into());
        self
    }

    /// Set the identity used in model selection and subagent validation.
    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider_id = provider;
        self
    }

    /// Select a provider profile explicitly, for example behind a gateway.
    pub fn profile(mut self, profile: OpenAiCompatProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Override cache routing. Unknown endpoints omit routing hints by default.
    pub fn cache_routing(mut self, enabled: bool) -> Self {
        self.cache_routing = Some(enabled);
        self
    }

    /// Set the API key for Bearer authentication.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set the model-to-endpoint routing table.
    pub fn routing(mut self, routing: RoutingTable) -> Self {
        self.routing = routing;
        self
    }

    /// Enable gzip compression on request bodies.
    pub fn compression(mut self, enabled: bool) -> Self {
        self.compression = enabled;
        self
    }

    /// Set a rate limiter for request throttling.
    pub fn rate_limiter(mut self, limiter: Arc<Ratelimiter>) -> Self {
        self.rate_limiter = Some(limiter);
        self
    }

    /// Set extra JSON that is deep-merged into every chat completion request.
    ///
    /// Object keys are merged recursively; scalars and arrays overwrite.
    pub fn extra_body(mut self, body: Value) -> Self {
        self.extra_body = Some(body);
        self
    }

    /// Set a callback for dynamic request body mutation.
    ///
    /// Add extra request fields without overriding generated fields.
    pub fn extra_args(mut self, extra: serde_json::Map<String, Value>) -> Self {
        self.extra_args = extra;
        self
    }

    /// Called after `extra_body` is merged, before the request is sent.
    pub fn transform_body(
        mut self,
        f: impl Fn(&mut Value, &CompletionRequest) + Send + Sync + 'static,
    ) -> Self {
        self.transform_body = Some(Arc::new(f));
        self
    }

    /// Build the provider.
    pub fn build(self) -> anyhow::Result<OpenAiProvider> {
        let mut provider = OpenAiProvider::new(
            Some(self.base_url),
            self.api_key,
            self.routing,
            self.compression,
            self.rate_limiter,
        )?;
        provider.custom_name = self.custom_name;
        provider.provider_id = self.provider_id;
        provider.profile = self.profile;
        provider.cache_routing = self.cache_routing;
        provider.extra_body = self.extra_body;
        provider.extra_args = self.extra_args;
        provider.transform_body = self.transform_body;
        Ok(provider)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    async fn completion_events(
        body: String,
        transport_failure: bool,
    ) -> Vec<anyhow::Result<StreamEvent>> {
        use crate::sse::tests::response_url;
        let url = response_url(body, transport_failure).await;
        let provider = OpenAiProvider::builder(&url).build().unwrap();
        let request = CompletionRequest::new("openai:test".parse().unwrap(), vec![]);
        provider.complete(request).collect().await
    }

    #[tokio::test]
    async fn truncated_completion_is_a_stream_error() {
        use crate::sse::tests::{CONTENT, FINISH, assert_stream_error};
        for body in [String::new(), CONTENT.into(), format!("{CONTENT}{FINISH}")] {
            let events = completion_events(body, false).await;
            assert_stream_error(&events);
        }
    }

    #[tokio::test]
    async fn transport_failure_after_content_is_a_stream_error() {
        use crate::sse::tests::{CONTENT, assert_stream_error};
        use reqwest::Error as RequestError;
        let events = completion_events(CONTENT.into(), true).await;
        assert!(
            matches!(events.first(), Some(Ok(StreamEvent::ContentDelta(content))) if content == "partial")
        );
        assert_stream_error(&events);
        assert!(
            events
                .iter()
                .filter_map(|event| event.as_ref().err())
                .any(|error| { error.chain().any(|cause| cause.is::<RequestError>()) })
        );
    }

    #[tokio::test]
    async fn provider_stream_error_is_not_hidden_by_done_marker() {
        let body = "data: {\"error\":{\"code\":502,\"message\":\"Provider unavailable\"}}\n\ndata: [DONE]\n\n";
        let events = completion_events(body.into(), false).await;
        crate::sse::tests::assert_stream_error(&events);
        assert!(
            events
                .last()
                .unwrap()
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("Provider unavailable")
        );
    }

    #[tokio::test]
    async fn usage_after_finish_reason_is_retained() {
        use crate::sse::tests::{CONTENT, FINISH, USAGE};
        let events =
            completion_events(format!("{CONTENT}{FINISH}{USAGE}data: [DONE]\n\n"), false).await;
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
    async fn boundless_reads_credits_and_other_profiles_skip_the_request() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let provider = OpenAiProvider::builder(url.clone())
            .profile(OpenAiCompatProfile::Boundless)
            .api_key("example-key")
            .build()
            .unwrap();
        let serve = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut headers = Vec::new();
            while !headers.ends_with(b"\r\n\r\n") {
                headers.push(socket.read_u8().await.unwrap());
                assert!(headers.len() < 8192);
            }
            let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
            assert!(headers.starts_with("get /v1/credits http/1.1"));
            assert!(headers.contains("authorization: bearer example-key\r\n"));
            let body = r#"{"balance":18.5,"total_credits":100,"total_spent":81.5,"key":null}"#;
            socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
        };
        let (balance, ()) = tokio::join!(provider.credit_balance(), serve);
        let balance = balance.unwrap().unwrap();
        assert_eq!(balance.remaining, Some(rust_decimal::Decimal::new(185, 1)));

        let generic = OpenAiProvider::builder(url)
            .profile(OpenAiCompatProfile::Generic)
            .build()
            .unwrap();
        assert!(generic.credit_balance().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn compatible_transport_preserves_path_and_fireworks_affinity() {
        use flashmind_types::SessionId;
        use serde_json::json;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/inference/v1", listener.local_addr().unwrap());
        let provider = OpenAiProvider::builder(url)
            .profile(OpenAiCompatProfile::Fireworks)
            .api_key("example-key")
            .build()
            .unwrap();
        let request = CompletionRequest::new("fireworks:example".parse().unwrap(), vec![])
            .with_session_id("example-session".parse::<SessionId>().unwrap());
        let serve = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut headers = Vec::new();
            while !headers.ends_with(b"\r\n\r\n") {
                headers.push(socket.read_u8().await.unwrap());
                assert!(headers.len() < 8192);
            }
            let headers = String::from_utf8(headers).unwrap();
            assert!(headers.starts_with("POST /inference/v1/chat/completions HTTP/1.1"));
            let headers = headers.to_ascii_lowercase();
            assert!(headers.contains("x-session-affinity: example-session\r\n"));
            assert!(headers.contains("authorization: bearer example-key\r\n"));
            let length: usize = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .unwrap()
                .parse()
                .unwrap();
            let mut body = vec![0; length];
            socket.read_exact(&mut body).await.unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["model"], "example");
            assert!(body.get("prompt_cache_key").is_none());
            assert!(body.get("chat_template_kwargs").is_none());
            let chunk = json!({"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":100,"completion_tokens":5,"total_tokens":105,
                    "prompt_tokens_details":{"cached_tokens":70}}});
            let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
            socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
        };
        let (events, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(provider.complete(request).collect::<Vec<_>>(), serve)
        })
        .await
        .expect("The local endpoint should complete the request.");
        let events: Vec<_> = events.into_iter().collect::<Result<_, _>>().unwrap();
        assert!(events.iter().any(
            |event| matches!(event, StreamEvent::Usage(usage) if usage.cache_read_tokens == 70)
        ));
        assert!(matches!(
            events.last(),
            Some(StreamEvent::Finished(FinishReason::Stop))
        ));
    }

    #[tokio::test]
    async fn zai_image_generation_uses_native_endpoint_and_rejects_insecure_downloads() {
        use flashmind_types::ImageGenRequest;
        use std::net::Ipv4Addr;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let url = format!("http://{}/api/paas/v4", listener.local_addr().unwrap());
        let provider = OpenAiProvider::builder(url)
            .profile(OpenAiCompatProfile::Zai)
            .api_key("example-key")
            .build()
            .unwrap();
        let request = ImageGenRequest {
            model: "glm-image".into(),
            prompt: "example".into(),
            size: Some("1280x1280".into()),
            aspect_ratio: None,
            quality: None,
            style: None,
            n: None,
            input_references: vec![],
            output_format: None,
        };
        let serve = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut headers = Vec::new();
            while !headers.ends_with(b"\r\n\r\n") {
                headers.push(socket.read_u8().await.unwrap());
            }
            let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
            assert!(headers.starts_with("post /api/paas/v4/images/generations "));
            assert!(headers.contains("authorization: bearer example-key"));
            let len: usize = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .unwrap()
                .parse()
                .unwrap();
            let mut body = vec![0; len];
            socket.read_exact(&mut body).await.unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["size"], "1280x1280");
            let response = r#"{"data":[{"url":"http://example.com/image.png"}]}"#;
            socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).as_bytes()).await.unwrap();
        };
        let (events, ()) =
            tokio::join!(provider.generate_image(request).collect::<Vec<_>>(), serve);
        assert!(
            events[0]
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("must use HTTPS")
        );
    }

    #[tokio::test]
    async fn openai_image_edit_uses_json_images_and_decodes_response() {
        use std::net::Ipv4Addr;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let provider = OpenAiProvider::builder(url)
            .profile(OpenAiCompatProfile::OpenAi)
            .api_key("example-key")
            .build()
            .unwrap();
        let request = ImageEditRequest {
            mask: Some("data:image/png;base64,YQ==".into()),
            output_format: Some(ImageOutputFormat::Webp),
            model: "example-model".into(),
            prompt: "change the sky".into(),
            images: vec!["data:image/webp;base64,YQ==".into()],
            resolution: Some("1024x1024".into()),
            aspect_ratio: None,
            quality: Some("high".into()),
        };
        let serve = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut headers = Vec::new();
            while !headers.ends_with(b"\r\n\r\n") {
                headers.push(socket.read_u8().await.unwrap());
            }
            let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
            assert!(headers.starts_with("post /v1/images/edits "));
            let len: usize = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .unwrap()
                .parse()
                .unwrap();
            let mut body = vec![0; len];
            socket.read_exact(&mut body).await.unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                body["images"][0]["image_url"],
                "data:image/webp;base64,YQ=="
            );
            assert_eq!(body["size"], "1024x1024");
            assert_eq!(body["mask"]["image_url"], "data:image/png;base64,YQ==");
            assert_eq!(body["output_format"], "webp");
            let response = r#"{"data":[{"b64_json":"YQ=="}]}"#;
            socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).as_bytes()).await.unwrap();
        };
        let (events, ()) = tokio::join!(provider.edit_image(request).collect::<Vec<_>>(), serve);
        let events = events.into_iter().collect::<Result<Vec<_>, _>>().unwrap();
        assert!(
            matches!(&events[0], StreamEvent::FileAttachment { data, media_type, .. } if data == b"a" && media_type == "image/webp")
        );
    }

    #[tokio::test]
    async fn venice_image_edit_sends_single_and_multiple_images() {
        use flashmind_types::ImageEditRequest;
        use std::net::Ipv4Addr;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        for multi in [false, true] {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
            let url = format!("http://{}/api/v1", listener.local_addr().unwrap());
            let provider = OpenAiProvider::builder(url)
                .profile(OpenAiCompatProfile::Venice)
                .api_key("example-key")
                .extra_args(serde_json::from_value(serde_json::json!({"safe_mode":false})).unwrap())
                .build()
                .unwrap();
            let mut images = vec!["data:image/webp;base64,YQ==".to_string()];
            if multi {
                images.push("https://example.com/image.png".into());
            }
            let request = ImageEditRequest {
                mask: None,
                output_format: None,
                model: "example-edit".into(),
                prompt: "change the sky".into(),
                images,
                resolution: Some("2K".into()),
                aspect_ratio: Some("3:4".into()),
                quality: None,
            };
            let serve = async {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut headers = Vec::new();
                while !headers.ends_with(b"\r\n\r\n") {
                    headers.push(socket.read_u8().await.unwrap());
                }
                let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
                let path = if multi {
                    "/api/v1/image/multi-edit"
                } else {
                    "/api/v1/image/edit"
                };
                assert!(headers.starts_with(&format!("post {path} http/1.1")));
                assert!(headers.contains("authorization: bearer example-key\r\n"));
                let length: usize = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .unwrap()
                    .parse()
                    .unwrap();
                let mut body = vec![0; length];
                socket.read_exact(&mut body).await.unwrap();
                let body: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(
                    body[if multi { "modelId" } else { "model" }],
                    "example-edit"
                );
                assert_eq!(body["resolution"], "2K");
                assert_eq!(body["safe_mode"], false);
                if multi {
                    assert_eq!(body["images"][0], "data:image/webp;base64,YQ==");
                    assert_eq!(body["images"][1], "https://example.com/image.png");
                } else {
                    assert_eq!(body["image"], "data:image/webp;base64,YQ==");
                }
                socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 3\r\nConnection: close\r\n\r\npng").await.unwrap();
            };
            let (events, ()) =
                tokio::join!(provider.edit_image(request).collect::<Vec<_>>(), serve);
            let events: Vec<_> = events.into_iter().collect::<Result<_, _>>().unwrap();
            assert!(events.iter().any(|event| matches!(event, StreamEvent::FileAttachment { media_type, data, .. } if media_type == "image/png" && data == b"png")));
        }
    }

    #[tokio::test]
    async fn image_requests_use_provider_endpoints_and_sizing() {
        use std::net::Ipv4Addr;

        use flashmind_types::ImageGenRequest;
        use serde_json::json;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        for profile in [OpenAiCompatProfile::Venice, OpenAiCompatProfile::Together] {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
            let url = format!("http://{}/gateway/v1", listener.local_addr().unwrap());
            let provider = OpenAiProvider::builder(url)
                .profile(profile)
                .extra_args(
                    serde_json::from_value(
                        json!({"lora_strength": 50, "negative_prompt": "clouds,rain"}),
                    )
                    .unwrap(),
                )
                .build()
                .unwrap();
            let request = ImageGenRequest {
                output_format: None,
                model: "example/model".into(),
                prompt: "example prompt".into(),
                size: Some(
                    if profile == OpenAiCompatProfile::Venice {
                        "1k"
                    } else {
                        "1024x768"
                    }
                    .into(),
                ),
                aspect_ratio: (profile == OpenAiCompatProfile::Venice).then(|| "3:4".into()),
                quality: None,
                style: None,
                n: Some(1),
                input_references: vec!["https://example.com/reference.png".into()],
            };
            let serve = async {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut headers = Vec::new();
                while !headers.ends_with(b"\r\n\r\n") {
                    headers.push(socket.read_u8().await.unwrap());
                }
                let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
                let path = if profile == OpenAiCompatProfile::Venice {
                    "/gateway/v1/image/generate"
                } else {
                    "/gateway/v1/images/generations"
                };
                assert!(headers.starts_with(&format!("post {path} http/1.1")));
                let length: usize = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .unwrap()
                    .parse()
                    .unwrap();
                let mut body = vec![0; length];
                socket.read_exact(&mut body).await.unwrap();
                let body: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(body["lora_strength"], 50);
                assert_eq!(body["negative_prompt"], "clouds,rain");
                let response = if profile == OpenAiCompatProfile::Venice {
                    assert_eq!(
                        body["style_references"][0]["image"],
                        "https://example.com/reference.png"
                    );
                    assert_eq!(body["aspect_ratio"], "3:4");
                    assert_eq!(body["resolution"], "1K");
                    json!({"images": ["aGVsbG8="]})
                } else {
                    assert_eq!(
                        body["reference_images"][0],
                        "https://example.com/reference.png"
                    );
                    assert_eq!(body["width"], 1024);
                    assert_eq!(body["height"], 768);
                    assert_eq!(body["response_format"], "base64");
                    json!({"data": [{"b64_json": "aGVsbG8="}]})
                }
                .to_string();
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).as_bytes()).await.unwrap();
            };
            let (events, ()) = tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(provider.generate_image(request).collect::<Vec<_>>(), serve)
            })
            .await
            .expect("The local endpoint should complete the request.");
            let events: Vec<_> = events.into_iter().collect::<Result<_, _>>().unwrap();
            assert!(events.iter().any(|event| matches!(event, StreamEvent::FileAttachment { data, .. } if data == b"hello")));
        }
    }

    #[tokio::test]
    async fn gpt_image_requests_leave_out_the_response_format() {
        use flashmind_types::ImageGenRequest;
        use serde_json::json;

        for (model, expected) in [
            ("gpt-image-2.6-flare", Value::Null),
            ("openai/gpt-image-2.6-flare", Value::Null),
            ("example-model", json!("b64_json")),
        ] {
            let request = ImageGenRequest {
                model: model.into(),
                prompt: "a chair".into(),
                size: None,
                aspect_ratio: None,
                quality: None,
                style: None,
                n: None,
                input_references: vec![],
                output_format: None,
            };
            let (events, requests) = crate::test_server::run(
                |base| {
                    OpenAiProvider::builder(base.as_str())
                        .build()
                        .unwrap()
                        .generate_image(request)
                },
                vec![(200, json!({"data": [{"b64_json": "YQ=="}]}).to_string())],
            )
            .await;
            assert_eq!(
                crate::test_server::files(&events),
                [("image/png", b"a".as_slice())]
            );
            assert_eq!(requests[0].body["response_format"], expected, "{model}");
        }
    }

    #[test]
    fn test_provider_name() {
        let provider =
            OpenAiProvider::new(None, None, RoutingTable::default(), false, None).unwrap();
        assert_eq!(provider.name(), "openai");
    }

    #[test]
    fn test_default_url() {
        let provider =
            OpenAiProvider::new(None, None, RoutingTable::default(), false, None).unwrap();
        assert_eq!(provider.base_url.as_str(), DEFAULT_OPENAI_URL);
    }

    #[test]
    fn test_custom_url() {
        let provider = OpenAiProvider::new(
            Some("http://myhost:9000/".into()),
            None,
            RoutingTable::default(),
            false,
            None,
        )
        .unwrap();
        assert_eq!(provider.base_url.as_str(), "http://myhost:9000/");
    }

    #[test]
    fn test_api_key_stored() {
        let provider = OpenAiProvider::new(
            None,
            Some("sk-test-key".into()),
            RoutingTable::default(),
            false,
            None,
        )
        .unwrap();
        assert_eq!(provider.api_key.as_deref(), Some("sk-test-key"));
    }

    #[test]
    fn builder_sets_custom_name() {
        let provider = OpenAiProvider::builder("http://localhost:8000/")
            .name("vllm")
            .build()
            .unwrap();
        assert_eq!(provider.name(), "vllm");
    }

    #[test]
    fn builder_default_name_is_openai() {
        let provider = OpenAiProvider::builder("http://localhost:8000/")
            .build()
            .unwrap();
        assert_eq!(provider.name(), "openai");
    }

    #[test]
    fn builder_sets_api_key() {
        let provider = OpenAiProvider::builder("http://localhost:8000/")
            .api_key("sk-test")
            .build()
            .unwrap();
        assert_eq!(provider.api_key.as_deref(), Some("sk-test"));
    }

    #[cfg(feature = "request-compression")]
    #[test]
    fn builder_sets_compression() {
        let provider = OpenAiProvider::builder("http://localhost:8000/")
            .compression(true)
            .build()
            .unwrap();
        assert!(provider.compression);
    }

    #[cfg(not(feature = "request-compression"))]
    #[test]
    fn compression_requires_its_feature() {
        let result = OpenAiProvider::builder("http://localhost:8000/")
            .compression(true)
            .build();
        assert!(
            matches!(result, Err(error) if error.to_string().contains("request-compression feature"))
        );
    }

    #[test]
    fn builder_sets_extra_body() {
        let provider = OpenAiProvider::builder("http://localhost:8000/")
            .extra_body(serde_json::json!({"guided_json": true}))
            .build()
            .unwrap();
        assert!(provider.extra_body.is_some());
    }

    #[test]
    fn builder_sets_transform_body() {
        let provider = OpenAiProvider::builder("http://localhost:8000/")
            .transform_body(|body, _req| {
                body["custom"] = serde_json::json!("value");
            })
            .build()
            .unwrap();
        assert!(provider.transform_body.is_some());
    }

    #[test]
    fn deep_merge_objects() {
        let mut target = serde_json::json!({"a": 1, "b": {"c": 2, "d": 3}});
        let source = serde_json::json!({"b": {"c": 99, "e": 4}, "f": 5});
        deep_merge(&mut target, &source);
        assert_eq!(
            target,
            serde_json::json!({"a": 1, "b": {"c": 99, "d": 3, "e": 4}, "f": 5})
        );
    }

    #[test]
    fn deep_merge_overwrites_scalar() {
        let mut target = serde_json::json!({"a": 1});
        let source = serde_json::json!({"a": "replaced"});
        deep_merge(&mut target, &source);
        assert_eq!(target, serde_json::json!({"a": "replaced"}));
    }

    #[test]
    fn deep_merge_overwrites_array() {
        let mut target = serde_json::json!({"a": [1, 2]});
        let source = serde_json::json!({"a": [3, 4, 5]});
        deep_merge(&mut target, &source);
        assert_eq!(target, serde_json::json!({"a": [3, 4, 5]}));
    }

    #[test]
    fn deep_merge_adds_new_keys() {
        let mut target = serde_json::json!({"a": 1});
        let source = serde_json::json!({"b": 2});
        deep_merge(&mut target, &source);
        assert_eq!(target, serde_json::json!({"a": 1, "b": 2}));
    }

    #[tokio::test]
    async fn subq_latest_alias_resolves_context_window_and_capabilities() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf).await;
                let body = r#"{"object":"list","data":[{"id":"subq-savant-1.4","name":"SubQ Savant 1.4","created":0}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });

        let provider = OpenAiProvider::builder(format!("http://{addr}/v1"))
            .name("subq")
            .provider(Provider::Custom("subq".into()))
            .profile(OpenAiCompatProfile::Subq)
            .api_key("test-key")
            .build()
            .unwrap();
        let alias: flashmind_types::Model = "subq:subq-savant-latest".parse().unwrap();
        assert_eq!(provider.context_window(&alias).await, Some(4_000_000));
        let caps = provider.capabilities(&alias).await;
        assert!(caps.tool_calling && caps.images && caps.documents && caps.reasoning);
    }
}
