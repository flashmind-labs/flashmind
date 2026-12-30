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
use serde::Serialize;
use url::Url;

use crate::http::{
    RequestTimer, add_extra_args, error_body, error_stream, fetch_voices, http_client_builder,
    image_stream, send_stream_with_retry, send_with_retry, streaming_http_client, stt_stream,
    tts_stream, wait_for_rate_limit,
};
use crate::openai_compat::boundless_credits::Credits;
use crate::openai_compat::cerebras;
use crate::openai_compat::kimi_code::{
    fallback_capabilities as kimi_code_fallback_capabilities,
    model_defaults as kimi_code_model_defaults,
};
use crate::openai_compat::models::{CatalogModel, ModelsResponse, subq_model_defaults};
use crate::openai_compat::{OpenAiCompatProfile, endpoint_url, nvidia};
use crate::oss_capabilities;
use crate::request_builder::{RequestConfig, build_openai_compat_request};
use crate::sse::{completion_request_error, process_sse_stream, stream_timeouts_for_model};
use crate::wire_types::ApiContent;
use flashmind_types::model::Provider;
use flashmind_types::{
    CompletionRequest, CompletionStream, CreditBalance, ImageEditRequest, ImageOutputFormat,
    LlmError, LlmProvider, Model, ModelCapabilities, ModelInfo, StreamEvent,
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
#[derive(Clone)]
pub struct OpenAiProvider {
    client: Client,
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
    extra_args: serde_json::Map<String, Value>,
    /// Optional callback for dynamic request body mutation.
    transform_body: Option<TransformBodyFn>,
}

impl OpenAiProvider {
    /// Clone this provider with a bearer credential for one operation.
    pub fn with_request_api_key(&self, key: &str) -> Self {
        Self {
            api_key: Some(key.to_owned()),
            ..self.clone()
        }
    }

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

        #[cfg(feature = "http-compression")]
        let client_builder = if compression {
            client_builder.gzip(true)
        } else {
            client_builder
        };

        let client = client_builder.build().context("building HTTP client")?;
        Ok(Self {
            client,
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

    /// The configured profile, or the one the host of `url` implies.
    fn profile_for(&self, url: &Url) -> OpenAiCompatProfile {
        self.profile
            .unwrap_or_else(|| OpenAiCompatProfile::for_url(url))
    }

    fn cached_model(&self, model: &Model) -> Option<CatalogModel> {
        match self.catalog.read() {
            Ok(models) => models
                .get(model.capability_name())
                .or_else(|| models.get(model.name()))
                .cloned(),
            Err(_) => {
                tracing::warn!("Model catalog lock poisoned; skipping cached metadata");
                None
            }
        }
    }

    async fn fetch_models(&self, url: Url) -> Option<Vec<ModelInfo>> {
        let profile = self.profile_for(&url);
        let mut public_models = None;
        if profile == OpenAiCompatProfile::Cerebras
            && let Some(public_url) = cerebras::public_catalog_url(&url)
        {
            match cerebras::fetch_public_catalog(&self.client, public_url).await {
                Ok(models) => public_models = Some(models),
                Err(error) => tracing::debug!(%error, "Cerebras public model catalog unavailable"),
            }
        }
        let native_models = if profile == OpenAiCompatProfile::Alibaba
            && let Some(workspace_url) = crate::alibaba::models::workspace_catalog_url(&url)
        {
            crate::alibaba::models::fetch_workspace_models(workspace_url, |url| {
                self.authed_request(reqwest::Method::GET, url)
            })
            .await
        } else {
            None
        };
        let models = if let Some(models) = public_models {
            models
        } else if let Some(models) = native_models {
            models
                .into_iter()
                .map(|info| CatalogModel {
                    info,
                    reasoning_efforts: Vec::new(),
                })
                .collect()
        } else {
            let mut models = self.fetch_compatible_models(url, profile).await?;
            if profile == OpenAiCompatProfile::Alibaba {
                crate::alibaba::models::add_compatible_media(&mut models);
            }
            models
        };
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

    async fn fetch_compatible_models(
        &self,
        url: Url,
        profile: OpenAiCompatProfile,
    ) -> Option<Vec<CatalogModel>> {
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
        Some(
            list.entries()
                .into_iter()
                .map(|entry| CatalogModel {
                    reasoning_efforts: entry.reasoning_efforts(),
                    info: entry.into_info(profile),
                })
                .collect(),
        )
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
        let profile = self.profile_for(&self.base_url);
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
        if let Some(model) = self.cached_model(model) {
            return model.info.context_length;
        }
        let url = self.url_for_model("v1/models", model.name());
        let profile = self.profile_for(&url);
        if let Some(_) = self.fetch_models(url).await
            && let Some(length) = self
                .cached_model(model)
                .and_then(|model| model.info.context_length)
        {
            return Some(length);
        }
        if profile == OpenAiCompatProfile::MiniMax {
            return crate::openai_compat::minimax::model_defaults(model.capability_name())
                .map(|defaults| defaults.context_length);
        }
        if matches!(
            profile,
            OpenAiCompatProfile::Alibaba | OpenAiCompatProfile::AlibabaCoding
        ) && let Some(defaults) = crate::alibaba::model_defaults(model.capability_name())
        {
            return Some(defaults.context_length);
        }
        match profile {
            OpenAiCompatProfile::Subq => {
                subq_model_defaults(model.capability_name()).map(|defaults| defaults.context_length)
            }
            OpenAiCompatProfile::KimiCode => kimi_code_model_defaults(model.capability_name())
                .map(|defaults| defaults.context_length),
            _ => None,
        }
    }

    async fn capabilities(&self, model: &flashmind_types::Model) -> ModelCapabilities {
        // Use real_name for capability lookups if alias is set
        let lookup_name = model.capability_name();
        if let Some(known) = self.cached_model(model) {
            return known.info.capabilities;
        }
        let url = self.url_for_model("v1/models", model.name());
        let profile = self.profile_for(&url);
        if profile == OpenAiCompatProfile::Nvidia
            && let Some(capabilities) = nvidia::model_capabilities(lookup_name)
        {
            return capabilities;
        }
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
        if profile == OpenAiCompatProfile::MiniMax
            && let Some(defaults) = crate::openai_compat::minimax::model_defaults(lookup_name)
        {
            return defaults.capabilities;
        }
        if profile == OpenAiCompatProfile::Cerebras {
            return ModelCapabilities::default();
        }
        if matches!(
            profile,
            OpenAiCompatProfile::Alibaba | OpenAiCompatProfile::AlibabaCoding
        ) && let Some(defaults) = crate::alibaba::model_defaults(lookup_name)
        {
            return defaults.capabilities;
        }
        if profile == OpenAiCompatProfile::KimiCode {
            if let Some(defaults) = kimi_code_model_defaults(lookup_name) {
                return defaults.capabilities;
            }
            return kimi_code_fallback_capabilities(
                oss_capabilities::get_oss_capabilities_or_default(lookup_name),
            );
        }

        // Most custom models on OpenAI-compatible endpoints (vLLM, etc.) are text-only,
        // so an unknown model gets no vision or media. Known vision models should be
        // in the OSS capabilities registry.
        oss_capabilities::get_oss_capabilities_or_default(lookup_name)
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        let client = streaming_http_client();
        let (start_timeout, idle_timeout) = stream_timeouts_for_model(&request.model, None, None);
        let url = self.url_for_model("v1/chat/completions", request.model.name());
        let api_key = self.api_key.clone();
        let rate_limiter = self.rate_limiter.clone();
        let provider_str = self.provider().to_string();
        #[cfg(feature = "request-compression")]
        let compression = self.compression;
        let extra_args = self.extra_args.clone();
        let transform_body = self.transform_body.clone();
        let profile = self.profile_for(&url);
        let cache_routing = self.cache_routing;
        let reasoning_efforts = self
            .cached_model(&request.model)
            .map(|model| model.reasoning_efforts)
            .unwrap_or_default();

        Box::pin(stream! {
            let timer = RequestTimer::start();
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
                body = add_extra_args(body, &extra_args)?;
                if let Some(ref transform) = transform_body {
                    transform(&mut body, &request);
                }
                Ok(serde_json::to_vec(&body)?)
            });
            let json_bytes = match json_bytes {
                Ok(bytes) => bytes,
                Err(e) => {
                    timer.failed();
                    yield Err(anyhow::anyhow!("{} error: Failed to serialize request: {}", provider_str, e));
                    return;
                }
            };

            tracing::debug!(model = %request.model, url = %url, "Sending OpenAI completion request");

            #[cfg(feature = "request-compression")]
            let mut req = if compression {
                let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
                if let Err(e) = encoder.write_all(&json_bytes) {
                    timer.failed();
                    yield Err(anyhow::anyhow!("{} error: Failed to compress request: {}", provider_str, e));
                    return;
                }
                let compressed = match encoder.finish() {
                    Ok(b) => b,
                    Err(e) => {
                        timer.failed();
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
                    "{} error: OpenAI API error {}: {}",
                    provider_str, status, body
                );
                yield Err(LlmError::classify(msg).into());
                timer.failed();
                return;
            }

            for await event in process_sse_stream(response, start_timeout, idle_timeout) {
                if let Ok(StreamEvent::Finished(finish_reason)) = &event {
                    metrics::counter!("llm.finish_reason", "reason" => finish_reason.to_string()).increment(1);
                }
                let failed = event.is_err();
                yield event;
                if failed {
                    timer.failed();
                    return;
                }
            }
            timer.completed();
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

    async fn list_voices(&self, model: &str) -> Option<Vec<flashmind_types::Voice>> {
        let profile = self.profile_for(&self.base_url);
        if profile == OpenAiCompatProfile::Nvidia {
            if !model.is_empty() && model != nvidia::speech::MODEL {
                return None;
            }
            let url = nvidia::speech::url(&self.base_url, "v1/audio/list_voices");
            return nvidia::speech::list_voices(self.authed_request(reqwest::Method::GET, url))
                .await;
        }
        if profile == OpenAiCompatProfile::AlibabaCoding {
            return None;
        }
        if profile == OpenAiCompatProfile::MiniMax {
            return crate::openai_compat::minimax::list_voices(
                self.authed_request(reqwest::Method::POST, self.url("v1/get_voice")),
            )
            .await;
        }
        if profile == OpenAiCompatProfile::Alibaba {
            return crate::alibaba::speech::list_voices(model);
        }
        let url = self.url("/v1/audio/voices");

        if let Some(voices) = fetch_voices(self.authed_request(reqwest::Method::GET, url)).await {
            return Some(voices);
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
        let profile = self.profile_for(&self.base_url);
        if profile == OpenAiCompatProfile::Nvidia {
            let url = nvidia::speech::url(&self.base_url, "v1/audio/synthesize");
            return nvidia::speech::synthesize(
                self.authed_request(reqwest::Method::POST, url),
                request,
                self.rate_limiter.clone(),
            );
        }
        if profile == OpenAiCompatProfile::AlibabaCoding {
            return error_stream(anyhow::anyhow!(
                crate::alibaba::CODING_PLAN_INTERACTIVE_ONLY
            ));
        }
        if profile == OpenAiCompatProfile::MiniMax {
            return crate::openai_compat::minimax::text_to_speech(
                self.authed_request(reqwest::Method::POST, self.url("v1/t2a_v2")),
                request,
                self.extra_args.clone(),
            );
        }
        if profile == OpenAiCompatProfile::Alibaba {
            let url = crate::alibaba::dashscope_api_url(
                &self.base_url,
                "services/aigc/multimodal-generation/generation",
            );
            return crate::alibaba::speech::generate(
                self.client.clone(),
                self.authed_request(reqwest::Method::POST, url),
                request,
            );
        }
        let url = self.url("/v1/audio/speech");
        let extra = self.extra_args.clone();
        tts_stream(
            self.authed_request(reqwest::Method::POST, url),
            request,
            extra,
        )
    }

    fn transcribe(&self, request: flashmind_types::SttRequest) -> CompletionStream {
        if self.profile_for(&self.base_url) == OpenAiCompatProfile::AlibabaCoding {
            return error_stream(anyhow::anyhow!(
                crate::alibaba::CODING_PLAN_INTERACTIVE_ONLY
            ));
        }
        let url = self.url("/v1/audio/transcriptions");
        stt_stream(self.authed_request(reqwest::Method::POST, url), request)
    }

    fn edit_image(&self, mut request: ImageEditRequest) -> CompletionStream {
        let profile = self.profile_for(&self.base_url);
        let edit_boxes = std::mem::take(&mut request.edit_boxes);
        let base_image = request.images.first().cloned();
        let output_format = request.output_format;
        let inner = if profile == OpenAiCompatProfile::AlibabaCoding {
            return error_stream(anyhow::anyhow!(
                crate::alibaba::CODING_PLAN_INTERACTIVE_ONLY
            ));
        } else if profile == OpenAiCompatProfile::Alibaba {
            let url = crate::alibaba::dashscope_api_url(
                &self.base_url,
                "services/aigc/multimodal-generation/generation",
            );
            crate::alibaba::image::edit(
                self.authed_request(reqwest::Method::POST, url),
                request,
                self.extra_args.clone(),
            )
        } else if profile == OpenAiCompatProfile::OpenAi {
            crate::openai_compat::openai_edit::edit(
                self.authed_request(reqwest::Method::POST, self.url("v1/images/edits")),
                request,
                self.extra_args.clone(),
            )
        } else if profile == OpenAiCompatProfile::MiniMax {
            crate::openai_compat::minimax::edit_image(
                self.client.clone(),
                self.base_url.clone(),
                self.api_key.clone(),
                request,
                self.rate_limiter.clone(),
                self.extra_args.clone(),
            )
        } else if profile != OpenAiCompatProfile::Venice {
            return error_stream(anyhow::anyhow!(
                "This provider does not support image editing"
            ));
        } else {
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
        };
        crate::image_edit::with_edit_boxes(
            self.client.clone(),
            base_image,
            edit_boxes,
            output_format,
            inner,
        )
    }

    fn generate_image(&self, request: flashmind_types::ImageGenRequest) -> CompletionStream {
        let profile = self.profile_for(&self.base_url);
        let extra = self.extra_args.clone();
        if profile == OpenAiCompatProfile::AlibabaCoding {
            return error_stream(anyhow::anyhow!(
                crate::alibaba::CODING_PLAN_INTERACTIVE_ONLY
            ));
        }
        if profile == OpenAiCompatProfile::Alibaba {
            let url = crate::alibaba::dashscope_api_url(
                &self.base_url,
                "services/aigc/multimodal-generation/generation",
            );
            return crate::alibaba::image::generate(
                self.authed_request(reqwest::Method::POST, url),
                request,
                extra,
            );
        }
        if profile == OpenAiCompatProfile::Nvidia
            && (nvidia::is_hosted(&self.base_url) || request.model == nvidia::IMAGE_MODEL)
        {
            let url = match nvidia::image_url(&self.base_url, &request.model) {
                Ok(url) => url,
                Err(error) => return error_stream(error),
            };
            return nvidia::generate_image(
                self.authed_request(reqwest::Method::POST, url),
                request,
                self.rate_limiter.clone(),
                extra,
            );
        }
        if profile == OpenAiCompatProfile::Zai {
            return crate::openai_compat::zai_images::generate(
                self.authed_request(reqwest::Method::POST, self.url("v1/images/generations")),
                request,
                extra,
            );
        }
        if profile == OpenAiCompatProfile::MiniMax {
            return crate::openai_compat::minimax::generate_image(
                self.client.clone(),
                self.base_url.clone(),
                self.api_key.clone(),
                request,
                self.rate_limiter.clone(),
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
        if request.output_format.is_some()
            && !matches!(
                profile,
                OpenAiCompatProfile::OpenAi | OpenAiCompatProfile::Together
            )
        {
            return error_stream(anyhow::anyhow!("This provider does not support --format"));
        }
        if profile != OpenAiCompatProfile::Together && !request.input_references.is_empty() {
            return error_stream(anyhow::anyhow!(
                "This provider's image generation endpoint does not support reference images"
            ));
        }
        if request.aspect_ratio.is_some() {
            return error_stream(anyhow::anyhow!(
                "This provider's image API does not support --aspect-ratio; use --size if supported"
            ));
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
                return error_stream(anyhow::anyhow!(
                    "Together image generation does not support quality or style"
                ));
            }
            if let Some(size) = &request.size {
                let Some((width, height)) = size.split_once(['x', 'X']) else {
                    return error_stream(anyhow::anyhow!(
                        "Together image size must be WIDTHxHEIGHT"
                    ));
                };
                let (Ok(width), Ok(height)) = (width.parse::<u32>(), height.parse::<u32>()) else {
                    return error_stream(anyhow::anyhow!(
                        "Together image size must be WIDTHxHEIGHT"
                    ));
                };
                (None, Some(width), Some(height))
            } else {
                (None, None, None)
            }
        } else {
            (request.size, None, None)
        };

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
            output_format: request
                .output_format
                .or((profile == OpenAiCompatProfile::Together).then_some(ImageOutputFormat::Png)),
            reference_images: request.input_references,
            quality: request.quality,
            style: request.style,
            n: request.n,
            response_format,
        };

        let api_request = match serde_json::to_value(api_request)
            .map_err(anyhow::Error::from)
            .and_then(|body| add_extra_args(body, &extra))
        {
            Ok(body) => body,
            Err(error) => return error_stream(error),
        };
        let req = self
            .authed_request(reqwest::Method::POST, self.url("/v1/images/generations"))
            .json(&api_request);
        Box::pin(image_stream(
            req,
            self.rate_limiter.clone(),
            request.output_format,
            false,
            None,
        ))
    }

    fn generate_video(&self, request: flashmind_types::VideoGenRequest) -> CompletionStream {
        let profile = self.profile_for(&self.base_url);
        let extra = self.extra_args.clone();
        if profile == OpenAiCompatProfile::AlibabaCoding {
            return error_stream(anyhow::anyhow!(
                crate::alibaba::CODING_PLAN_INTERACTIVE_ONLY
            ));
        }
        if profile == OpenAiCompatProfile::Alibaba {
            return crate::alibaba::video::generate(
                self.base_url.clone(),
                self.api_key.clone(),
                request,
                extra,
            );
        }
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
        if profile == OpenAiCompatProfile::MiniMax {
            return crate::openai_compat::minimax::generate_video(
                self.client.clone(),
                self.base_url.clone(),
                self.api_key.clone(),
                request,
                extra,
                crate::openai_compat::minimax::POLL_INTERVAL,
            );
        }
        error_stream(anyhow::anyhow!(
            "Video generation is not supported for this provider"
        ))
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        let mut models = self.fetch_models(self.url("v1/models")).await?;
        let profile = self.profile_for(&self.base_url);
        if profile == OpenAiCompatProfile::MiniMax {
            crate::openai_compat::minimax::merge_media_models(&mut models);
        }

        if profile == OpenAiCompatProfile::Nvidia && nvidia::is_hosted(&self.base_url) {
            nvidia::add_image_model(&mut models);
            nvidia::add_speech_model(&mut models);
        }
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
                            if existing.pricing.image.is_none()
                                && let Some(image) = model.pricing.image
                            {
                                existing.pricing.image = Some(image);
                                existing.pricing.image_unit = model.pricing.image_unit;
                            }
                            existing.pricing.video_second =
                                existing.pricing.video_second.or(model.pricing.video_second);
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
// Builder
// ---------------------------------------------------------------------------

/// Builder for [`OpenAiProvider`] with full customisation support.
///
/// ```rust,ignore
/// let provider = OpenAiProvider::builder("http://localhost:8000/")
///     .name("vllm")
///     .api_key("sk-...")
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

    /// Add extra request fields without overriding generated fields.
    pub fn extra_args(mut self, extra: serde_json::Map<String, Value>) -> Self {
        self.extra_args = extra;
        self
    }

    /// Set a callback that can change each request body before it is sent.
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
    use crate::test_server::{files, run, serve, serve_one};
    use flashmind_types::FinishReason;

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
        let body = r#"{"balance":18.5,"total_credits":100,"total_spent":81.5,"key":null}"#;
        let server = serve_one(200, "application/json", body.into()).await;
        let url = format!("{}/v1", server.url);
        let provider = OpenAiProvider::builder(url.clone())
            .profile(OpenAiCompatProfile::Boundless)
            .api_key("example-key")
            .build()
            .unwrap();
        let balance = provider.credit_balance().await.unwrap().unwrap();
        assert_eq!(balance.remaining, Some(rust_decimal::Decimal::new(185, 1)));
        let sent = server.request().await;
        assert!(sent.headers.starts_with("get /v1/credits http/1.1"));
        assert!(
            sent.headers
                .contains("authorization: bearer example-key\r\n")
        );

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

        let chunk = json!({"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":100,"completion_tokens":5,"total_tokens":105,
                "prompt_tokens_details":{"cached_tokens":70}}});
        let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
        let server = serve_one(200, "text/event-stream", body).await;
        let provider = OpenAiProvider::builder(format!("{}/inference/v1", server.url))
            .profile(OpenAiCompatProfile::Fireworks)
            .api_key("example-key")
            .build()
            .unwrap();
        let request = CompletionRequest::new("fireworks:example".parse().unwrap(), vec![])
            .with_session_id("example-session".parse::<SessionId>().unwrap());
        let events: Vec<_> = provider.complete(request).collect().await;

        let sent = server.request().await;
        assert_eq!(sent.line, "POST /inference/v1/chat/completions HTTP/1.1");
        assert!(
            sent.headers
                .contains("x-session-affinity: example-session\r\n")
        );
        assert!(
            sent.headers
                .contains("authorization: bearer example-key\r\n")
        );
        assert_eq!(sent.body["model"], "example");
        assert!(sent.body.get("prompt_cache_key").is_none());
        assert!(sent.body.get("chat_template_kwargs").is_none());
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

        let response = r#"{"data":[{"url":"http://example.com/image.png"}]}"#;
        let server = serve_one(200, "application/json", response.into()).await;
        let provider = OpenAiProvider::builder(format!("{}/api/paas/v4", server.url))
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
        let events: Vec<_> = provider.generate_image(request).collect().await;
        let sent = server.request().await;
        assert!(
            sent.headers
                .starts_with("post /api/paas/v4/images/generations ")
        );
        assert!(sent.headers.contains("authorization: bearer example-key"));
        assert_eq!(sent.body["size"], "1280x1280");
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
        let response = r#"{"data":[{"b64_json":"YQ=="}]}"#;
        let server = serve_one(200, "application/json", response.into()).await;
        let provider = OpenAiProvider::builder(format!("{}/v1", server.url))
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
            edit_boxes: Vec::new(),
        };
        let events: Vec<_> = provider.edit_image(request).collect().await;
        let sent = server.request().await;
        assert!(sent.headers.starts_with("post /v1/images/edits "));
        assert_eq!(
            sent.body["images"][0]["image_url"],
            "data:image/webp;base64,YQ=="
        );
        assert_eq!(sent.body["size"], "1024x1024");
        assert_eq!(sent.body["mask"]["image_url"], "data:image/png;base64,YQ==");
        assert_eq!(sent.body["output_format"], "webp");
        assert!(events.iter().all(Result::is_ok));
        assert_eq!(files(&events), [("image/webp", b"a".as_slice())]);
    }

    #[tokio::test]
    async fn venice_image_edit_sends_single_and_multiple_images() {
        for multi in [false, true] {
            let server = serve_one(200, "image/png", "png".into()).await;
            let provider = OpenAiProvider::builder(format!("{}/api/v1", server.url))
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
                edit_boxes: Vec::new(),
            };
            let events: Vec<_> = provider.edit_image(request).collect().await;
            let sent = server.request().await;
            let (path, model) = if multi {
                ("/api/v1/image/multi-edit", "modelId")
            } else {
                ("/api/v1/image/edit", "model")
            };
            assert!(sent.headers.starts_with(&format!("post {path} http/1.1")));
            assert!(
                sent.headers
                    .contains("authorization: bearer example-key\r\n")
            );
            let body = sent.body;
            assert_eq!(body[model], "example-edit");
            assert_eq!(body["resolution"], "2K");
            assert_eq!(body["safe_mode"], false);
            if multi {
                assert_eq!(body["images"][0], "data:image/webp;base64,YQ==");
                assert_eq!(body["images"][1], "https://example.com/image.png");
            } else {
                assert_eq!(body["image"], "data:image/webp;base64,YQ==");
            }
            assert!(events.iter().all(Result::is_ok));
            assert_eq!(files(&events), [("image/png", b"png".as_slice())]);
        }
    }

    #[tokio::test]
    async fn image_requests_use_provider_endpoints_and_sizing() {
        use flashmind_types::ImageGenRequest;
        use serde_json::json;

        for profile in [OpenAiCompatProfile::Venice, OpenAiCompatProfile::Together] {
            let (path, response) = if profile == OpenAiCompatProfile::Venice {
                (
                    "/gateway/v1/image/generate",
                    json!({"images": ["aGVsbG8="]}),
                )
            } else {
                (
                    "/gateway/v1/images/generations",
                    json!({"data": [{"b64_json": "aGVsbG8="}]}),
                )
            };
            let server = serve_one(200, "application/json", response.to_string()).await;
            let provider = OpenAiProvider::builder(format!("{}/gateway/v1", server.url))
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
            let events: Vec<_> = provider.generate_image(request).collect().await;
            let sent = server.request().await;
            assert!(sent.headers.starts_with(&format!("post {path} http/1.1")));
            let body = sent.body;
            assert_eq!(body["lora_strength"], 50);
            assert_eq!(body["negative_prompt"], "clouds,rain");
            if profile == OpenAiCompatProfile::Venice {
                assert_eq!(
                    body["style_references"][0]["image"],
                    "https://example.com/reference.png"
                );
                assert_eq!(body["aspect_ratio"], "3:4");
                assert_eq!(body["resolution"], "1K");
            } else {
                assert_eq!(
                    body["reference_images"][0],
                    "https://example.com/reference.png"
                );
                assert_eq!(body["width"], 1024);
                assert_eq!(body["height"], 768);
                assert_eq!(body["response_format"], "base64");
            }
            assert!(events.iter().all(Result::is_ok));
            assert!(files(&events).iter().any(|(_, data)| *data == b"hello"));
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
            let (events, requests) = run(
                |base| {
                    OpenAiProvider::builder(base.as_str())
                        .build()
                        .unwrap()
                        .generate_image(request)
                },
                vec![(200, json!({"data": [{"b64_json": "YQ=="}]}).to_string())],
            )
            .await;
            assert_eq!(files(&events), [("image/png", b"a".as_slice())]);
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
    fn builder_sets_transform_body() {
        let provider = OpenAiProvider::builder("http://localhost:8000/")
            .transform_body(|body, _req| {
                body["custom"] = serde_json::json!("value");
            })
            .build()
            .unwrap();
        assert!(provider.transform_body.is_some());
    }

    #[tokio::test]
    async fn subq_latest_alias_resolves_context_window_and_capabilities() {
        // The alias is not in the list, so each lookup asks again.
        let body = r#"{"object":"list","data":[{"id":"subq-savant-1.4","name":"SubQ Savant 1.4","created":0}]}"#;
        let reply = (200, "application/json", body.to_owned());
        let server = serve(vec![reply.clone(), reply]).await;
        let provider = OpenAiProvider::builder(format!("{}/v1", server.url))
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

    #[tokio::test]
    async fn venice_list_models_merges_image_inpaint_and_video_pricing() {
        let server = crate::test_server::serve_routes(4, |req| {
            let path = req.line.split_whitespace().nth(1).unwrap();
            let body = match path {
                "/v1/models" => serde_json::json!({
                    "data": [{
                        "id": "example-chat",
                        "type": "text",
                        "model_spec": {
                            "availableContextTokens": 128000,
                            "pricing": {"input": {"usd": 1.0}, "output": {"usd": 4.0}}
                        }
                    }]
                }),
                "/v1/models?type=image" => serde_json::json!({
                    "data": [{
                        "id": "example-shared-image",
                        "type": "image",
                        "model_spec": {
                            "constraints": {"defaultResolution": "1K"},
                            "pricing": {
                                "resolutions": {
                                    "1K": {"usd": 0.03, "diem": 0.03},
                                    "2K": {"usd": 0.06, "diem": 0.06}
                                }
                            }
                        }
                    }]
                }),
                "/v1/models?type=inpaint" => serde_json::json!({
                    "data": [
                        {
                            "id": "example-shared-image",
                            "type": "inpaint",
                            "model_spec": {
                                "pricing": {"inpaint": {"usd": 0.05, "diem": 0.05}}
                            }
                        },
                        {
                            "id": "example-edit-only",
                            "type": "inpaint",
                            "model_spec": {
                                "pricing": {"inpaint": {"usd": 0.04, "diem": 0.04}}
                            }
                        }
                    ]
                }),
                "/v1/models?type=video" => serde_json::json!({
                    "data": [
                        {
                            "id": "example-video-priced",
                            "type": "video",
                            "model_spec": {
                                "pricing": {"per_second": {"usd": 0.12, "diem": 0.12}}
                            }
                        },
                        {
                            "id": "example-video-quoted",
                            "type": "video",
                            "model_spec": {
                                "constraints": {"resolutions": ["720p", "1080p"]}
                            }
                        }
                    ]
                }),
                other => panic!("unexpected Venice catalog request: {other}"),
            };
            (200, body.to_string())
        })
        .await;

        let provider = OpenAiProvider::builder(format!("{}/v1", server.url))
            .name("venice")
            .provider(Provider::Custom("venice".into()))
            .profile(OpenAiCompatProfile::Venice)
            .api_key("example-key")
            .build()
            .unwrap();
        let models = provider.list_models().await.unwrap();
        server.requests().await;

        let by_id = |id: &str| models.iter().find(|m| m.id == id).unwrap();
        assert_eq!(
            by_id("example-chat").pricing.prompt,
            Some("0.000001".parse().unwrap())
        );

        let shared = by_id("example-shared-image");
        assert!(shared.capabilities.image_generation && shared.image.editing);
        assert_eq!(shared.pricing.image, Some("0.03".parse().unwrap()));

        let edit_only = by_id("example-edit-only");
        assert!(edit_only.image.editing);
        assert_eq!(edit_only.pricing.image, Some("0.04".parse().unwrap()));

        let video = by_id("example-video-priced");
        assert!(video.capabilities.video_generation);
        assert_eq!(video.pricing.video_second, Some("0.12".parse().unwrap()));

        assert_eq!(by_id("example-video-quoted").pricing.video_second, None);
    }

    #[tokio::test(start_paused = true)]
    async fn an_unreachable_provider_can_be_tried_again() {
        let provider = OpenAiProvider::builder(crate::test_server::refused_url().await)
            .build()
            .unwrap();
        crate::test_server::assert_unreachable(&provider, "custom:example-model").await;
    }

    #[tokio::test]
    async fn a_retry_after_a_broken_stream_opens_a_new_connection() {
        crate::test_server::assert_new_connection_after_a_broken_stream(
            |url| Box::new(OpenAiProvider::builder(url).build().unwrap()),
            "custom:example-model",
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        )
        .await;
    }
}
