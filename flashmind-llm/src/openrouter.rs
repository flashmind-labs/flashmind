//! OpenRouter LLM provider implementation.
//!
//! Routes requests to various LLM backends (OpenAI, Anthropic, Google, etc.) via a unified API.
//! Supports SSE streaming, tool calling, reasoning tokens, TTS, and auto-discovery of model
//! capabilities from the `/api/v1/models` endpoint.
//!
//! See <https://openrouter.ai/docs/api-reference> for the API reference.

mod cache;
mod completion;
mod credits;
mod native;
mod transcription;
mod video;
mod video_catalog;

pub use transcription::{TimestampGranularity, TranscriptionOptions, TranscriptionResponse};
pub use video_catalog::{VideoInputModality, VideoModelInfo, VideoPriceQuery};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context;
use async_stream::stream;
use async_trait::async_trait;
use chrono::DateTime;
use reqwest::{Client, RequestBuilder, StatusCode};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use crate::http::{
    add_extra_args, error_stream, fetch_voices, http_client_builder, image_stream, send_with_retry,
    stt_stream, tts_stream, wait_for_rate_limit,
};
use crate::request_builder::{OpenAiCompatRequest, RequestConfig, build_openai_compat_request};
use crate::sse::stream_timeouts_for_model;
use crate::wire_types::{ApiCacheControl, ApiImageUrl};
use crate::{ContextWindowCache, oss_capabilities};
use cache::CacheScheme;
use flashmind_types::llm::ImageModelCapabilities;
use flashmind_types::model::Provider;
use flashmind_types::{
    CompletionRequest, CompletionStream, CreditBalance, ImageEditDetail, ImageEditOptions,
    ImageEditProfile, ImageEditRequest, ImageOutputFormat, ImagePriceUnit, LlmError, LlmErrorKind,
    LlmProvider, Model, ModelCapabilities, ModelCategory, ModelInfo, ModelPricing,
    ProviderPreferences, ProviderSort, Quantization, SessionId, TokenUsage,
};
use ratelimit::Ratelimiter;
use rust_decimal::Decimal;

// Leave room inside the shared catalog deadline to return successful categories.
const CATALOG_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Recovers the invoice when the stream did not carry a charge. `streamed`
/// gives the counts that an invoice lacks.
async fn generation_usage(
    request: RequestBuilder,
    id: &str,
    streamed: TokenUsage,
) -> anyhow::Result<TokenUsage> {
    #[derive(Deserialize)]
    struct Generation {
        model: String,
        total_cost: rust_decimal::Decimal,
        native_tokens_prompt: u32,
        native_tokens_cached: Option<u32>,
        native_tokens_completion: u32,
        provider_name: Option<String>,
    }
    let generation = request
        .query(&[("id", id)])
        .timeout(Duration::from_secs(3))
        .send()
        .await?
        .error_for_status()?
        .json::<Envelope<Generation>>()
        .await?
        .data;
    Ok(TokenUsage {
        prompt_tokens: generation.native_tokens_prompt,
        completion_tokens: generation.native_tokens_completion,
        total_tokens: generation
            .native_tokens_prompt
            .checked_add(generation.native_tokens_completion)
            .ok_or_else(|| anyhow::anyhow!("Generation token count overflow"))?,
        cache_read_tokens: generation.native_tokens_cached.unwrap_or_default(),
        billed_usd: Some(generation.total_cost),
        response_model: Some(generation.model),
        provider: generation.provider_name,
        ..streamed
    })
}

/// OpenRouter's alias for the newest Jev release.
pub const JEV_LATEST_MODEL: &str = "jev-latest";

/// Default rate limit for OpenRouter (requests per minute).
const DEFAULT_RPM: u32 = 60;

/// How long fetched capabilities are used before they are fetched again.
const CAPABILITIES_FOR: Duration = Duration::from_secs(60 * 60);
/// How long to wait after a failed fetch before trying again.
const CAPABILITIES_RETRY: Duration = Duration::from_secs(30);

/// Capabilities by model ID, and when to fetch them next: at once when `None`.
#[derive(Default)]
struct CachedCapabilities {
    models: HashMap<String, ModelCapabilities>,
    refresh_at: Option<Instant>,
}

/// Looks up what OpenRouter says a model can do.
#[derive(Clone)]
struct CapabilityLookup {
    client: Client,
    url: String,
    cached: Arc<tokio::sync::Mutex<CachedCapabilities>>,
    ctx_cache: Arc<ContextWindowCache>,
}

impl CapabilityLookup {
    /// What `model` can do, or `None` when OpenRouter does not list it or cannot be reached.
    /// A failed refresh keeps the last list.
    #[allow(
        clippy::await_holding_invalid_type,
        reason = "callers share one refresh"
    )]
    async fn get(&self, model: &str) -> Option<ModelCapabilities> {
        let mut cached = self.cached.lock().await;

        if cached.refresh_at.is_none_or(|at| Instant::now() >= at) {
            let next = match fetch_entries(&self.client, &self.url).await {
                Some(entries) => {
                    for entry in &entries {
                        if let Some(length) = entry.context_length {
                            self.ctx_cache.set(&entry.id, length);
                        }
                    }

                    cached.models = entries
                        .iter()
                        .map(|entry| {
                            let capabilities = OpenRouterProvider::entry_capabilities(entry);
                            (entry.id.clone(), capabilities)
                        })
                        .collect();
                    CAPABILITIES_FOR
                }
                None => CAPABILITIES_RETRY,
            };
            cached.refresh_at = Some(Instant::now() + next);
        }

        cached.models.get(model).copied()
    }
}

/// The models OpenRouter lists, or `None` when it cannot be reached.
async fn fetch_entries(client: &Client, url: &str) -> Option<Vec<ModelEntry>> {
    let resp = match client
        .get(url)
        .timeout(CATALOG_REQUEST_TIMEOUT)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("Failed to fetch OpenRouter models: {}", e);
            return None;
        }
    };

    if !resp.status().is_success() {
        tracing::warn!("OpenRouter models API returned status {}", resp.status());
        return None;
    }

    match resp.json::<Envelope<Vec<ModelEntry>>>().await {
        Ok(m) => Some(m.data),
        Err(e) => {
            tracing::warn!("Failed to parse OpenRouter models response: {}", e);
            None
        }
    }
}

/// OpenRouter API provider. Routes requests to various LLM backends
/// (OpenAI, Anthropic, Google, etc.) via a unified API.
///
/// Supports SSE streaming, tool calling, reasoning tokens, and TTS.
/// Automatically fetches model capabilities from the `/api/v1/models` endpoint.
///
/// # Example
///
/// ```rust,ignore
/// let provider = OpenRouterProvider::new(api_key);
/// ```
pub struct OpenRouterProvider {
    client: Client,
    api_key: String,
    ctx_cache: Arc<ContextWindowCache>,
    /// Per-model capabilities from /api/v1/models.
    model_caps: Arc<tokio::sync::Mutex<CachedCapabilities>>,
    /// Models whose OpenRouter endpoint rejects `reasoning: { enabled: false }`.
    mandatory_reasoning: Arc<Mutex<HashSet<String>>>,
    /// Request rate limiter.
    rate_limiter: Arc<Ratelimiter>,
    /// App name shown in OpenRouter's rankings.
    app_name: String,
    /// Endpoints used by [`OpenRouterProvider::decide`], derived from the base
    /// URL when unset.
    system_one_url: Option<String>,
    decisions_url: Option<String>,
    provider_preferences: Option<ProviderPreferences>,
    model_quantizations: BTreeMap<String, Vec<Quantization>>,
    model_routing: HashMap<Model, RoutingOverride>,
    stream_start_timeout: Option<Duration>,
    stream_idle_timeout: Option<Duration>,
    extra_args: serde_json::Map<String, serde_json::Value>,
    /// Base of the native Messages and Responses endpoints.
    native_base_url: String,
}

const APP_URL: &str = "https://github.com/flashmind-labs/flashmind";
const DEFAULT_APP_NAME: &str = "Flash";

/// Per-model routing fields. Omitted fields inherit the provider defaults;
/// explicit empty lists clear an inherited list.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingOverride {
    /// Preferred provider ordering.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub order: Option<Vec<String>>,
    /// Allowed provider whitelist; an empty list removes the filter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<String>>,
    /// Allowed quantization levels; an empty list removes the filter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantizations: Option<Vec<Quantization>>,
    /// Whether other providers may be used as fallbacks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    /// Require providers to support all request parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub require_parameters: Option<bool>,
    /// Provider data collection policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<String>,
    /// Require zero data retention endpoints.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zdr: Option<bool>,
    /// Provider ranking criterion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort: Option<ProviderSort>,
    /// Providers excluded from routing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ignore: Option<Vec<String>>,
}

impl RoutingOverride {
    fn apply_to(&self, routing: &mut ProviderPreferences) {
        if let Some(order) = &self.order {
            routing.order = order.clone();
        }
        if let Some(only) = &self.only {
            routing.only = only.clone();
        }
        if let Some(quantizations) = &self.quantizations {
            routing.quantizations = quantizations.clone();
        }
        if let Some(ignore) = &self.ignore {
            routing.ignore = ignore.clone();
        }
        routing.allow_fallbacks = self.allow_fallbacks.or(routing.allow_fallbacks);
        routing.require_parameters = self.require_parameters.or(routing.require_parameters);
        if let Some(data_collection) = &self.data_collection {
            routing.data_collection = Some(data_collection.clone());
        }
        routing.zdr = self.zdr.or(routing.zdr);
        routing.sort = self.sort.clone().or_else(|| routing.sort.clone());
    }
}

/// Names the app on a request, for OpenRouter's rankings.
fn attribute(request: RequestBuilder, app_name: &str) -> RequestBuilder {
    request
        .header("HTTP-Referer", APP_URL)
        .header("X-OpenRouter-Title", app_name)
}

/// A typed question for Jev's System One API.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum JevQuestion {
    /// A calibrated yes/no judgment.
    Noul {
        instructions: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        criteria: Option<BTreeMap<String, String>>,
    },
    /// A classification from named choices.
    Choice {
        instructions: String,
        criteria: BTreeMap<String, String>,
    },
    /// An ordered rating using the supplied legend.
    Score {
        instructions: String,
        criteria: Vec<String>,
    },
}

/// Request payload for Jev through OpenRouter's System One API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JevRequest {
    /// Use [`JEV_LATEST_MODEL`] or a version such as `jev-1.13`.
    pub model: String,
    /// The string, object, or array to evaluate.
    pub state: Value,
    /// Questions keyed by caller-chosen identifiers.
    pub questions: BTreeMap<String, JevQuestion>,
}

/// Token and cost information returned by Jev.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct JevUsage {
    #[serde(default)]
    pub input_tokens: u32,
    #[serde(default)]
    pub output_tokens: u32,
    #[serde(default)]
    pub cost: Option<f64>,
}

/// Response from Jev's System One API.
///
/// Answers remain JSON values because the shape differs by question type.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JevResponse {
    #[serde(default)]
    pub id: Option<String>,
    pub model: String,
    #[serde(default)]
    pub provider: Option<String>,
    pub answers: BTreeMap<String, Value>,
    #[serde(default)]
    pub usage: JevUsage,
}

impl OpenRouterProvider {
    /// Create a new OpenRouter provider with the given API key and a default rate limit.
    pub fn new(api_key: String) -> Self {
        Self::with_rate_limit(api_key, DEFAULT_RPM)
    }

    /// Create a new OpenRouter provider with a custom rate limit (requests per minute).
    pub fn with_rate_limit(api_key: String, rpm: u32) -> Self {
        let client = http_client_builder()
            .connect_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(120))
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_keepalive(Duration::from_secs(60))
            .build()
            .expect("Failed to build HTTP client");
        Self {
            client,
            api_key,
            ctx_cache: Arc::new(ContextWindowCache::new()),
            model_caps: Arc::default(),
            mandatory_reasoning: Arc::new(Mutex::new(HashSet::new())),
            rate_limiter: crate::http::create_rate_limiter(rpm),
            app_name: DEFAULT_APP_NAME.into(),
            system_one_url: None,
            decisions_url: None,
            provider_preferences: None,
            model_quantizations: BTreeMap::new(),
            model_routing: HashMap::new(),
            stream_start_timeout: None,
            stream_idle_timeout: None,
            extra_args: serde_json::Map::new(),
            native_base_url: native::OPENROUTER_BASE_URL.into(),
        }
    }

    /// Add provider-specific JSON fields to generation requests.
    pub fn with_extra_args(mut self, extra: serde_json::Map<String, serde_json::Value>) -> Self {
        self.extra_args = extra;
        self
    }

    /// Set the app name sent via the `X-OpenRouter-Title` header for OpenRouter rankings.
    pub fn with_app_name(mut self, name: String) -> Self {
        self.app_name = name;
        self
    }

    /// Set routing defaults for requests without their own preferences.
    pub fn with_provider_preferences(mut self, preferences: ProviderPreferences) -> Self {
        self.provider_preferences = Some(preferences);
        self
    }

    /// Override the default quantization filter for specific model IDs.
    pub fn with_model_quantizations(
        mut self,
        overrides: BTreeMap<String, Vec<Quantization>>,
    ) -> Self {
        self.model_quantizations = overrides;
        self
    }

    /// Override individual routing defaults for specific models.
    /// Request-level preferences take precedence over these settings.
    pub fn with_model_routing(mut self, overrides: HashMap<Model, RoutingOverride>) -> Self {
        self.model_routing = overrides;
        self
    }

    /// Maximum wait for the first content, reasoning or tool-call delta.
    pub fn with_stream_start_timeout(mut self, timeout: Duration) -> Self {
        self.stream_start_timeout = Some(timeout);
        self
    }

    /// Maximum silence after the first content, reasoning or tool-call delta.
    pub fn with_stream_idle_timeout(mut self, timeout: Duration) -> Self {
        self.stream_idle_timeout = Some(timeout);
        self
    }

    pub(super) fn stream_timeouts(&self, model: &Model) -> (Duration, Duration) {
        stream_timeouts_for_model(model, self.stream_start_timeout, self.stream_idle_timeout)
    }

    /// Override the OpenRouter `/api/v1` base URL used for every request.
    ///
    /// [`with_system_one_url`](Self::with_system_one_url) and
    /// [`with_decisions_url`](Self::with_decisions_url) take precedence.
    pub fn with_base_url(mut self, url: Url) -> Self {
        self.native_base_url = url.as_str().trim_end_matches('/').to_owned();
        self
    }

    /// Whether the model's endpoint refused to turn reasoning off.
    fn requires_reasoning(&self, model: &Model) -> bool {
        self.mandatory_reasoning
            .lock()
            .is_ok_and(|models| models.contains(model.name()))
    }

    fn models_url(&self) -> String {
        format!("{}/models", self.native_base_url)
    }

    fn images_url(&self) -> String {
        format!("{}/images", self.native_base_url)
    }

    fn videos_url(&self) -> String {
        format!("{}/videos", self.native_base_url)
    }

    fn audio_url(&self, operation: &str) -> String {
        format!("{}/audio/{operation}", self.native_base_url)
    }

    fn system_one_url(&self) -> String {
        self.system_one_url
            .clone()
            .unwrap_or_else(|| format!("{}/systemone", self.native_base_url))
    }

    /// Decisions live beside `/v1`, under `/alpha`.
    fn decisions_url(&self) -> String {
        self.decisions_url.clone().unwrap_or_else(|| {
            let base = &self.native_base_url;
            let root = base.strip_suffix("/v1").unwrap_or(base);
            format!("{root}/alpha/decisions")
        })
    }

    fn credits_base_url(&self) -> String {
        format!("{}/", self.native_base_url)
    }

    /// Override the System One endpoint used by [`decide`](Self::decide).
    ///
    /// Defaults to `systemone` under the base URL. Useful for tests and proxies.
    pub fn with_system_one_url(mut self, url: String) -> Self {
        self.system_one_url = Some(url);
        self
    }

    /// Override the Decisions endpoint used for namespaced decision model IDs.
    ///
    /// Defaults to `alpha/decisions` beside the `/v1` of the base URL.
    pub fn with_decisions_url(mut self, url: String) -> Self {
        self.decisions_url = Some(url);
        self
    }

    /// Submit typed questions to an OpenRouter decision model.
    ///
    /// Bare Jev IDs retain the SDK-compatible `/api/v1/systemone` path.
    /// Namespaced IDs use `/api/alpha/decisions`, which supports all makers.
    pub async fn decide(&self, request: JevRequest) -> anyhow::Result<JevResponse> {
        wait_for_rate_limit(&self.rate_limiter).await;

        let endpoint = if request.model.starts_with("jev-") {
            self.system_one_url()
        } else {
            self.decisions_url()
        };
        let response = send_with_retry(|| {
            attribute(
                self.client
                    .post(&endpoint)
                    .header("Authorization", format!("Bearer {}", self.api_key))
                    .json(&request),
                &self.app_name,
            )
        })
        .await?;

        let status = response.status();
        if !status.is_success() {
            // The body is used to classify the error but never copied into it:
            // upstream bodies can echo request content or credentials.
            let body = response.text().await.unwrap_or_default();
            let kind = if status == StatusCode::TOO_MANY_REQUESTS {
                LlmErrorKind::RateLimited
            } else {
                LlmError::classify(body).kind
            };
            let reason = status.canonical_reason().unwrap_or("Unknown");
            let message = format!(
                "openrouter Jev error: API error {} {}",
                status.as_u16(),
                reason
            );
            return Err(LlmError::new(kind, message).into());
        }

        response.json().await.map_err(Into::into)
    }
}

/// OpenRouter puts every payload under `data`.
#[derive(Deserialize)]
struct Envelope<T> {
    data: T,
}

/// Entry from OpenRouter /api/v1/models response.
#[derive(Deserialize)]
struct ModelEntry {
    id: String,
    #[serde(default)]
    created: Option<i64>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    context_length: Option<u32>,
    architecture: Option<ModelArchitecture>,
    #[serde(default)]
    supported_parameters: Vec<String>,
    #[serde(default)]
    pricing: Option<ModelPricingEntry>,
    #[serde(default)]
    top_provider: Option<TopProvider>,
}

#[derive(Deserialize)]
struct ModelArchitecture {
    #[serde(default)]
    input_modalities: Vec<String>,
    #[serde(default)]
    output_modalities: Vec<String>,
}

#[derive(Deserialize, Default)]
struct ModelPricingEntry {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    completion: Option<String>,
    #[serde(default)]
    input_cache_read: Option<String>,
    #[serde(default)]
    input_cache_write: Option<String>,
}

#[derive(Deserialize)]
struct TopProvider {
    #[serde(default)]
    max_completion_tokens: Option<u32>,
}

/// Pricing fields returned for one OpenRouter model endpoint (USD per token).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEndpointPricing {
    /// Input price per token in USD.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Output price per token in USD.
    #[serde(default)]
    pub completion: Option<String>,
    /// Cache read price per token in USD.
    #[serde(default)]
    pub input_cache_read: Option<String>,
    /// Cache write price per token in USD.
    #[serde(default)]
    pub input_cache_write: Option<String>,
}

/// One upstream provider endpoint serving an OpenRouter model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEndpoint {
    /// Provider tag accepted by `provider.only`, `provider.order` and `provider.ignore`
    /// (for example `"google-vertex/global"` or `"amazon-bedrock"`).
    pub tag: String,
    /// Human-readable provider name (for example `"Google"` or `"Amazon Bedrock"`).
    #[serde(default)]
    pub provider_name: String,
    /// Display name combining provider and model.
    #[serde(default)]
    pub name: String,
    /// Context window in tokens.
    #[serde(default)]
    pub context_length: Option<u32>,
    /// Weight precision reported by OpenRouter (for example `"fp8"` or `"unknown"`).
    #[serde(default)]
    pub quantization: Option<String>,
    /// Maximum completion tokens, if reported.
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    /// Per-token USD pricing.
    #[serde(default)]
    pub pricing: ModelEndpointPricing,
    /// OpenRouter endpoint status (`0` is active).
    #[serde(default)]
    pub status: Option<i32>,
    /// Whether the upstream caches prefixes implicitly without breakpoints.
    #[serde(default)]
    pub supports_implicit_caching: Option<bool>,
}

#[derive(Deserialize)]
struct ModelEndpointsData {
    #[serde(default)]
    endpoints: Vec<ModelEndpoint>,
}

/// One billable pricing line returned for an OpenRouter image endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageEndpointPricing {
    /// Billable dimension (for example `"output_image"` or `"input_image"`).
    pub billable: String,
    /// Billing unit (for example `"image"`, `"megapixel"`, `"token"`, or `"request"`).
    pub unit: String,
    /// Cost in USD per unit.
    pub cost_usd: Decimal,
    /// Optional resolution, quality, or surcharge variant (for example `"2k"` or `"low_1k"`).
    #[serde(default)]
    pub variant: Option<String>,
}

/// One upstream provider endpoint serving an OpenRouter image model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageModelEndpoint {
    /// Human-readable provider name.
    #[serde(default)]
    pub provider_name: String,
    /// Provider slug used under `provider.options`.
    #[serde(default)]
    pub provider_slug: String,
    /// Provider tag accepted by routing filters, when present.
    #[serde(default)]
    pub provider_tag: Option<String>,
    /// How `input_references` are used (`"edit"` or `"reference"`), when reported.
    #[serde(default)]
    pub input_image_role: Option<String>,
    /// Image parameters accepted by this endpoint.
    #[serde(default)]
    pub supported_parameters: BTreeMap<String, Value>,
    /// Whether the endpoint supports native SSE streaming.
    #[serde(default)]
    pub supports_streaming: bool,
    /// Billable pricing lines for this endpoint.
    #[serde(default)]
    pub pricing: Vec<ImageEndpointPricing>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ImageModelEndpointsEnvelope {
    Direct(ImageModelEndpointsData),
    Wrapped(Envelope<ImageModelEndpointsData>),
}

#[derive(Deserialize)]
struct ImageModelEndpointsData {
    endpoints: Vec<ImageModelEndpoint>,
}

/// Derives default per-image or per-megapixel USD pricing from an image model's
/// primary routed endpoint. Returns empty pricing when the endpoint bills by
/// token, combines multiple output units, or lists differing variant rates
/// without an unmarked base entry.
pub fn image_endpoint_pricing(endpoints: &[ImageModelEndpoint]) -> ModelPricing {
    let Some(endpoint) = endpoints.first() else {
        return ModelPricing::default();
    };
    let mut unit = None;
    let mut base = None;
    let mut variant_rate = None;
    let mut saw_output = false;

    for entry in &endpoint.pricing {
        if entry.billable != "output_image" {
            continue;
        }
        if entry.unit == "request" && entry.variant.is_some() {
            continue;
        }
        if entry.cost_usd.is_sign_negative() {
            return ModelPricing::default();
        }
        let entry_unit = match entry.unit.as_str() {
            "image" => ImagePriceUnit::Image,
            "megapixel" => ImagePriceUnit::Megapixel,
            _ => return ModelPricing::default(),
        };
        if unit
            .replace(entry_unit)
            .is_some_and(|prev| prev != entry_unit)
        {
            return ModelPricing::default();
        }
        let rate = entry.cost_usd.normalize();
        saw_output = true;
        if entry.variant.is_none() {
            if base.replace(rate).is_some_and(|prev| prev != rate) {
                return ModelPricing::default();
            }
        } else if let Some(prev) = variant_rate {
            if prev != Some(rate) {
                variant_rate = Some(None);
            }
        } else {
            variant_rate = Some(Some(rate));
        }
    }

    if !saw_output {
        return ModelPricing::default();
    }
    let Some(image) = base.or_else(|| variant_rate.flatten()) else {
        return ModelPricing::default();
    };
    ModelPricing {
        image: Some(image),
        image_unit: unit.unwrap_or_default(),
        ..ModelPricing::default()
    }
}

/// Splits an OpenRouter model identifier into `(author, slug)` for the
/// `/models/{author}/{slug}/endpoints` API.
fn parse_openrouter_model_slug(model: &str) -> anyhow::Result<(&str, &str)> {
    let trimmed = model.trim();
    let without_provider = trimmed
        .strip_prefix("openrouter:")
        .or_else(|| {
            trimmed
                .get(..11)
                .filter(|prefix| prefix.eq_ignore_ascii_case("openrouter:"))
                .map(|_| &trimmed[11..])
        })
        .unwrap_or(trimmed);
    let without_tilde = without_provider.trim_start_matches('~');
    let canonical = without_tilde
        .split_once(':')
        .map_or(without_tilde, |(base, _)| base);
    let Some((author, slug)) = canonical.split_once('/') else {
        anyhow::bail!(
            "expected an OpenRouter model id like `anthropic/claude-opus-5.5`, got `{model}`"
        );
    };
    let valid_part = |part: &str| {
        !part.is_empty()
            && !part.contains('/')
            && !part.contains('*')
            && !part.contains('?')
            && !part.contains('#')
            && !part.chars().any(char::is_whitespace)
            && part != "."
            && part != ".."
    };
    if !valid_part(author) || !valid_part(slug) {
        anyhow::bail!("invalid OpenRouter model id `{model}`");
    }
    Ok((author, slug))
}

/// Fetches the upstream provider endpoints serving an OpenRouter model.
///
/// `model` may be spelled as `openrouter:author/slug` or `author/slug`.
pub async fn fetch_model_endpoints(model: &str) -> anyhow::Result<Vec<ModelEndpoint>> {
    let client = http_client_builder().build()?;
    fetch_model_endpoints_from(&client, native::OPENROUTER_BASE_URL, None, model).await
}

async fn fetch_model_endpoints_from(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
    model: &str,
) -> anyhow::Result<Vec<ModelEndpoint>> {
    let (author, slug) = parse_openrouter_model_slug(model)?;
    let url = format!(
        "{}/models/{author}/{slug}/endpoints",
        base_url.trim_end_matches('/')
    );
    let mut req = client.get(&url).timeout(CATALOG_REQUEST_TIMEOUT);
    if let Some(key) = api_key.filter(|key| !key.is_empty()) {
        req = req.bearer_auth(key);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to fetch OpenRouter endpoints for {author}/{slug}"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!(
            "OpenRouter endpoints API returned {status} for {author}/{slug}: {}",
            flashmind_types::utils::truncate_utf8(&body, 300)
        );
    }
    let parsed: Envelope<ModelEndpointsData> = resp.json().await.with_context(|| {
        format!("failed to parse OpenRouter endpoints response for {author}/{slug}")
    })?;
    Ok(parsed.data.endpoints)
}

/// Fetches the upstream provider endpoints serving an OpenRouter image model.
///
/// `model` may be spelled as `openrouter:author/slug` or `author/slug`.
pub async fn fetch_image_model_endpoints(model: &str) -> anyhow::Result<Vec<ImageModelEndpoint>> {
    let client = http_client_builder().build()?;
    fetch_image_model_endpoints_from(&client, native::OPENROUTER_BASE_URL, None, model).await
}

async fn fetch_image_model_endpoints_from(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
    model: &str,
) -> anyhow::Result<Vec<ImageModelEndpoint>> {
    let (author, slug) = parse_openrouter_model_slug(model)?;
    let url = format!(
        "{}/images/models/{author}/{slug}/endpoints",
        base_url.trim_end_matches('/')
    );
    let mut req = client.get(&url).timeout(CATALOG_REQUEST_TIMEOUT);
    if let Some(key) = api_key.filter(|key| !key.is_empty()) {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.with_context(|| {
        format!("failed to fetch OpenRouter image endpoints for {author}/{slug}")
    })?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!(
            "OpenRouter image endpoints API returned {status} for {author}/{slug}: {}",
            flashmind_types::utils::truncate_utf8(&body, 300)
        );
    }
    let parsed: ImageModelEndpointsEnvelope = resp.json().await.with_context(|| {
        format!("failed to parse OpenRouter image endpoints response for {author}/{slug}")
    })?;
    Ok(match parsed {
        ImageModelEndpointsEnvelope::Direct(data)
        | ImageModelEndpointsEnvelope::Wrapped(Envelope { data }) => data.endpoints,
    })
}

impl OpenRouterProvider {
    /// Fetch upstream provider endpoints serving `model`.
    pub async fn model_endpoints(&self, model: &str) -> anyhow::Result<Vec<ModelEndpoint>> {
        fetch_model_endpoints_from(
            &self.client,
            &self.native_base_url,
            Some(&self.api_key),
            model,
        )
        .await
    }

    /// Fetch upstream provider endpoints serving image `model`.
    pub async fn image_model_endpoints(
        &self,
        model: &str,
    ) -> anyhow::Result<Vec<ImageModelEndpoint>> {
        fetch_image_model_endpoints_from(
            &self.client,
            &self.native_base_url,
            Some(&self.api_key),
            model,
        )
        .await
    }

    /// Fetch per-image or per-megapixel USD pricing for one OpenRouter image `model`.
    pub async fn image_model_pricing(&self, model: &str) -> anyhow::Result<ModelPricing> {
        let endpoints = self.image_model_endpoints(model).await?;
        Ok(image_endpoint_pricing(&endpoints))
    }

    /// Fetch all model entries from the OpenRouter models API.
    async fn fetch_model_entries(&self) -> Option<Vec<ModelEntry>> {
        fetch_entries(&self.client, &self.models_url()).await
    }

    /// Build capabilities for a model entry.
    fn entry_capabilities(entry: &ModelEntry) -> ModelCapabilities {
        let input = entry
            .architecture
            .as_ref()
            .map(|a| &a.input_modalities[..])
            .unwrap_or_default();

        let output = entry
            .architecture
            .as_ref()
            .map(|a| &a.output_modalities[..])
            .unwrap_or_default();

        let reasoning = entry
            .supported_parameters
            .iter()
            .any(|p| p == "include_reasoning" || p == "reasoning");

        ModelCapabilities {
            tool_calling: entry.supported_parameters.iter().any(|p| p == "tools"),
            images: input.iter().any(|m| m == "image"),
            documents: input.iter().any(|m| m == "file"),
            video: input.iter().any(|m| m == "video"),
            audio: input.iter().any(|m| m == "audio"),
            reasoning,
            audio_output: output.iter().any(|m| m == "audio"),
            image_generation: output.iter().any(|m| m == "image"),
            video_generation: output.iter().any(|m| m == "video"),
        }
    }

    fn entry_categories(
        entry: &ModelEntry,
        capabilities: &ModelCapabilities,
    ) -> Vec<ModelCategory> {
        let mut categories = capabilities.categories();
        if let Some(architecture) = &entry.architecture {
            let supports_text = |modalities: &[String]| {
                modalities.is_empty() || modalities.iter().any(|modality| modality == "text")
            };
            if !supports_text(&architecture.input_modalities)
                || !supports_text(&architecture.output_modalities)
            {
                categories.retain(|category| *category != ModelCategory::Chat);
            }
        }
        categories
    }

    fn capability_lookup(&self) -> CapabilityLookup {
        CapabilityLookup {
            client: self.client.clone(),
            url: self.models_url(),
            cached: self.model_caps.clone(),
            ctx_cache: self.ctx_cache.clone(),
        }
    }
}

// ============================================================================
// OpenRouter-specific types (reasoning config)
// ============================================================================

/// Reasoning configuration for extended thinking models.
///
/// Sent in the `reasoning` field of the [OpenRouter API](https://openrouter.ai/docs/requests).
#[derive(Serialize)]
struct ApiReasoning {
    #[serde(skip_serializing_if = "Option::is_none")]
    enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
}

/// OpenRouter-specific request body.
///
/// Wraps the shared [`OpenAiCompatRequest`] with OpenRouter extensions:
/// reasoning config and `include_reasoning` flag.
/// Serialised as the JSON body of `POST /v1/chat/completions`.
///
/// See <https://openrouter.ai/docs/requests> for the full schema.
#[derive(Serialize)]
struct ApiRequest {
    /// Shared OpenAI-compatible fields (model, messages, tools, sampling, etc.).
    #[serde(flatten)]
    base: OpenAiCompatRequest,
    /// Extended reasoning/thinking mode config (OpenRouter extension).
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<ApiReasoning>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    include_reasoning: bool,
    /// Provider routing preferences (ordering, quantization filter, fallbacks, etc.).
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<ProviderPreferences>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<SessionId>,
    /// Groups requests that share a prefix on one OpenAI cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<SessionId>,
    /// Automatic prompt caching. Anthropic models only cache with it; OpenRouter
    /// moves the breakpoint to the last cacheable block on each call.
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<ApiCacheControl>,
    /// Local compaction owns history; avoid the gateway truncating it silently.
    plugins: Vec<ApiContextCompression>,
}

#[derive(Serialize)]
struct ApiContextCompression {
    id: &'static str,
    enabled: bool,
}

// ============================================================================
// Request Building
// ============================================================================

fn lookup_model_quantizations<'a>(
    overrides: &'a BTreeMap<String, Vec<Quantization>>,
    model_name: &str,
) -> Option<&'a Vec<Quantization>> {
    if let Some(quantizations) = overrides.get(model_name) {
        return Some(quantizations);
    }

    let slug = model_name.trim_start_matches('~');
    let (vendor, _) = slug.split_once('/')?;
    if vendor.is_empty() {
        return None;
    }

    let wildcard = format!("{vendor}/*");
    if let Some(quantizations) = overrides.get(&wildcard) {
        return Some(quantizations);
    }

    overrides
        .iter()
        .find(|(key, _)| {
            key.strip_suffix("/*")
                .is_some_and(|candidate| candidate.eq_ignore_ascii_case(vendor))
        })
        .map(|(_, quantizations)| quantizations)
}

fn lookup_vendor_routing_override<'a>(
    model_overrides: &'a HashMap<Model, RoutingOverride>,
    model: &Model,
) -> Option<&'a RoutingOverride> {
    let slug = model.capability_name().trim_start_matches('~');
    let (vendor, _) = slug.split_once('/')?;
    if vendor.is_empty() {
        return None;
    }
    model_overrides
        .iter()
        .find(|(key, _)| {
            key.provider == model.provider
                && key
                    .capability_name()
                    .trim_start_matches('~')
                    .strip_suffix("/*")
                    .is_some_and(|candidate| candidate.eq_ignore_ascii_case(vendor))
        })
        .map(|(_, routing)| routing)
}

fn model_routing_preferences(
    defaults: Option<&ProviderPreferences>,
    overrides: &BTreeMap<String, Vec<Quantization>>,
    model_overrides: &HashMap<Model, RoutingOverride>,
    model: &Model,
) -> Option<ProviderPreferences> {
    let mut routing = defaults.cloned();
    if let Some(quantizations) = lookup_model_quantizations(overrides, model.capability_name()) {
        routing
            .get_or_insert_with(ProviderPreferences::default)
            .quantizations = quantizations.clone();
    }
    if let Some(vendor_override) = lookup_vendor_routing_override(model_overrides, model) {
        vendor_override.apply_to(routing.get_or_insert_with(ProviderPreferences::default));
    }
    if let Some(overrides) = model_overrides.get(model) {
        overrides.apply_to(routing.get_or_insert_with(ProviderPreferences::default));
    }
    routing
}

#[cfg(test)]
fn build_api_request(
    request: &CompletionRequest,
    defaults: Option<&ProviderPreferences>,
) -> ApiRequest {
    build_api_request_with_reasoning_off(request, defaults, true)
}

fn build_api_request_with_reasoning_off(
    request: &CompletionRequest,
    defaults: Option<&ProviderPreferences>,
    disable_reasoning: bool,
) -> ApiRequest {
    // Kimi/Moonshot models only accept presence_penalty=0
    let model_name = request.model.capability_name();
    let is_kimi = model_name.contains("kimi");

    let config = RequestConfig {
        strip_presence_penalty: is_kimi,
        ..RequestConfig::default()
    };
    let (mut base, meta) = build_openai_compat_request(request, &config);
    for (message, original) in base.messages.iter_mut().zip(&request.messages) {
        if original.role == flashmind_types::Role::Assistant {
            message.reasoning_details = flashmind_types::ReasoningDetails::from_blocks(
                original
                    .reasoning_details
                    .iter()
                    .filter(|block| {
                        block
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|kind| kind.starts_with("reasoning."))
                    })
                    .cloned(),
            );
            // Structured blocks already contain the signed text. Sending both
            // forms can make a provider reconstruct the same thinking twice.
            if message.reasoning_details.is_empty() {
                message.reasoning = original.reasoning.clone();
            }
        }
    }
    let cache = CacheScheme::for_model(model_name);
    let cache_control = cache.mark(&mut base.messages);

    let include_reasoning = meta.reasoning_on && !meta.has_image_output;
    let reasoning = if include_reasoning {
        // include_reasoning implies reasoning is on, so the level names an effort.
        Some(ApiReasoning {
            enabled: None,
            effort: Some(request.reasoning.to_string()),
            max_tokens: None,
        })
    } else if !meta.has_image_output && disable_reasoning {
        // Explicitly disable reasoning so models with default-on reasoning do not
        // spend the output token budget on thinking when ReasoningLevel::Off is set.
        Some(ApiReasoning {
            enabled: Some(false),
            effort: None,
            max_tokens: None,
        })
    } else {
        None
    };

    ApiRequest {
        base,
        reasoning,
        include_reasoning,
        provider: request.provider_preferences.as_ref().or(defaults).cloned(),
        prompt_cache_key: request
            .session_id
            .as_ref()
            .filter(|_| cache.cache_key)
            .cloned(),
        session_id: request.session_id.clone(),
        cache_control,
        plugins: vec![ApiContextCompression {
            id: "context-compression",
            enabled: false,
        }],
    }
}

fn is_mandatory_reasoning_error(status: StatusCode, body: &str) -> bool {
    status == StatusCode::BAD_REQUEST
        && body.to_ascii_lowercase().contains("reasoning is mandatory")
}

// ============================================================================
// LlmProvider Implementation
// ============================================================================

#[async_trait]
impl LlmProvider for OpenRouterProvider {
    fn name(&self) -> &str {
        "openrouter"
    }

    fn provider(&self) -> Provider {
        Provider::OpenRouter
    }

    async fn credit_balance(&self) -> anyhow::Result<Option<CreditBalance>> {
        self.fetch_credit_balance(&self.credits_base_url())
            .await
            .map(Some)
    }

    async fn context_window(&self, model: &flashmind_types::Model) -> Option<u32> {
        // Use real_name for capability lookups if alias is set
        let lookup_name = model.capability_name();

        // Check cache first
        if let Some(size) = self.ctx_cache.get(lookup_name) {
            return Some(size);
        }

        // Query OpenRouter models API
        let resp = self
            .client
            .get(self.models_url())
            .header("Authorization", format!("Bearer {}", self.api_key))
            .send()
            .await
            .ok()?;

        if !resp.status().is_success() {
            return None;
        }

        let models: Envelope<Vec<ModelEntry>> = resp.json().await.ok()?;

        // Cache all models from the response
        for entry in &models.data {
            if let Some(ctx_len) = entry.context_length {
                self.ctx_cache.set(&entry.id, ctx_len);
            }
        }

        self.ctx_cache.get(lookup_name)
    }

    async fn capabilities(&self, model: &flashmind_types::Model) -> ModelCapabilities {
        // Use real_name for capability lookups if alias is set
        let lookup_name = model.capability_name();

        self.capability_lookup()
            .get(lookup_name)
            .await
            .unwrap_or_else(|| oss_capabilities::get_oss_capabilities_or_default(lookup_name))
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        let (entries, image_models, video_models, speech_models, transcription_models) = tokio::join!(
            self.fetch_model_entries(),
            self.list_image_models(),
            self.list_video_models(),
            self.list_speech_models(),
            self.list_transcription_models(),
        );
        if entries.is_none()
            && image_models.is_err()
            && video_models.is_err()
            && speech_models.is_err()
            && transcription_models.is_err()
        {
            return None;
        }
        let entries = entries.unwrap_or_default();

        let price = |value: &Option<String>| value.as_deref()?.parse().ok();
        let mut models: Vec<ModelInfo> = entries
            .iter()
            .map(|entry| {
                let capabilities = Self::entry_capabilities(entry);
                let categories = Self::entry_categories(entry, &capabilities);
                // `/api/v1/models` reports `pricing.image` for vision input images and
                // `pricing.image_output` per token; output per-image/megapixel rates live
                // on `/api/v1/images/models/{author}/{slug}/endpoints` per model.
                let pricing = entry
                    .pricing
                    .as_ref()
                    .map(|p| ModelPricing {
                        prompt: price(&p.prompt),
                        completion: price(&p.completion),
                        cache_read: price(&p.input_cache_read),
                        cache_write: price(&p.input_cache_write),
                        reference: None,
                        ..ModelPricing::default()
                    })
                    .unwrap_or_default();
                let max_completion_tokens = entry
                    .top_provider
                    .as_ref()
                    .and_then(|tp| tp.max_completion_tokens);

                ModelInfo {
                    video: Default::default(),
                    image: Default::default(),
                    id: entry.id.clone(),
                    name: entry.name.clone(),
                    created_at: entry
                        .created
                        .and_then(|created| DateTime::from_timestamp(created, 0)),
                    context_length: entry.context_length,
                    max_completion_tokens,
                    capabilities,
                    categories,
                    pricing,
                }
            })
            .collect();

        for m in image_models.unwrap_or_default() {
            let image = m.capabilities();
            let categories: &[_] = if image.editing {
                &[ModelCategory::ImageGeneration, ModelCategory::ImageEditing]
            } else {
                &[ModelCategory::ImageGeneration]
            };
            let model = entry_for(&mut models, m.id, m.name, m.created, categories);
            model.image = image;
            model.capabilities.image_generation = true;
        }

        for m in video_models.unwrap_or_default() {
            let video_second = m.rate_per_second(&VideoPriceQuery::default());
            let categories: &[_] = if m.supports_image_to_video() {
                &[ModelCategory::VideoGeneration, ModelCategory::ImageToVideo]
            } else {
                &[ModelCategory::VideoGeneration]
            };
            let video = m.input_capabilities();
            let model = entry_for(&mut models, m.id, m.name, m.created, categories);
            model.video = video;
            model.capabilities.video_generation = true;
            model.pricing.video_second = video_second.or(model.pricing.video_second);
        }

        for (entries, category) in [
            (speech_models, ModelCategory::Tts),
            (transcription_models, ModelCategory::Stt),
        ] {
            match entries {
                Ok(entries) => merge_audio_models(&mut models, entries, category),
                Err(error) => {
                    tracing::warn!(%category, %error, "Could not list OpenRouter audio models")
                }
            }
        }

        models.sort_by(|a, b| a.id.cmp(&b.id));
        Some(models)
    }

    fn supports_native_context(&self, request: &CompletionRequest) -> bool {
        native::NativeApi::for_model(&request.model).is_some_and(|api| api.accepts(request))
    }

    async fn compact(
        &self,
        request: CompletionRequest,
        instructions: &str,
    ) -> anyhow::Result<Option<flashmind_types::NativeCompaction>> {
        self.compact_natively(request, instructions).await
    }

    fn complete(&self, mut request: CompletionRequest) -> CompletionStream {
        match native::NativeApi::for_completion(&request) {
            Ok(Some(api)) => return self.complete_natively(api, request),
            Ok(None) => {}
            Err(error) => return error_stream(error),
        }
        let routing = self.routing(&request);
        let extra_args = self.extra_args.clone();
        let capabilities = self.capability_lookup();
        let endpoint = self.endpoint(None, &request.model);
        let disable_reasoning = !request.reasoning.is_on()
            && !request
                .modalities
                .contains(&flashmind_types::Modality::Image)
            && !self.requires_reasoning(&request.model);

        Box::pin(stream! {
            // OpenRouter refuses the whole request when the model takes no audio.
            if request.has_audio()
                && let Some(known) = capabilities.get(request.model.capability_name()).await
                && !known.audio
            {
                request.leave_out_audio();
            }
            let body = serde_json::to_value(build_api_request_with_reasoning_off(
                &request,
                routing.as_ref(),
                disable_reasoning,
            ))
            .map_err(anyhow::Error::from)
            .and_then(|body| add_extra_args(body, &extra_args));
            let body = match body {
                Ok(body) => body,
                Err(error) => { yield Err(error); return; }
            };
            for await event in endpoint.stream(request.model, body, disable_reasoning) {
                yield event;
            }
        })
    }

    async fn list_voices(&self, _model: &str) -> Option<Vec<flashmind_types::Voice>> {
        fetch_voices(
            self.client
                .get(self.audio_url("voices"))
                .bearer_auth(&self.api_key),
        )
        .await
    }

    fn text_to_speech(&self, request: flashmind_types::TtsRequest) -> CompletionStream {
        let req = self
            .client
            .post(self.audio_url("speech"))
            .bearer_auth(&self.api_key);
        tts_stream(req, request, self.extra_args.clone())
    }

    fn transcribe(&self, request: flashmind_types::SttRequest) -> CompletionStream {
        let req = self
            .client
            .post(self.audio_url("transcriptions"))
            .bearer_auth(&self.api_key);
        stt_stream(req, request)
    }

    fn edit_image(&self, request: ImageEditRequest) -> CompletionStream {
        self.edit_image_with_options(request, ImageEditOptions::default())
    }

    fn edit_image_with_options(
        &self,
        mut request: ImageEditRequest,
        options: ImageEditOptions,
    ) -> CompletionStream {
        if request.images.is_empty() {
            return error_stream(anyhow::anyhow!(
                "OpenRouter image editing requires at least one input image"
            ));
        }
        if options.markup.is_some() && request.mask.is_some() {
            return error_stream(anyhow::anyhow!(
                "OpenRouter image editing accepts either `markup` or `mask`, not both"
            ));
        }
        let profile = ImageEditProfile::for_model(&Provider::OpenRouter, &request.model);
        if options.markup.is_some() && !profile.supports_markup {
            return error_stream(anyhow::anyhow!(
                "OpenRouter model {} does not support transparent `markup` overlays (supported on openai/gpt-image-2.6*)",
                request.model
            ));
        }
        if request.mask.is_some() && !profile.supports_mask {
            return error_stream(anyhow::anyhow!(
                "OpenRouter model {} does not support --mask (mask passthrough is supported on black-forest-labs/flux-3-1-image)",
                request.model
            ));
        }
        if !options.image_edit_details.is_empty() {
            if options.image_edit_details.len() > 1 {
                return error_stream(anyhow::anyhow!(
                    "OpenRouter accepts at most one `image_edit_details` entry per edit request"
                ));
            }
            let actual = options.image_edit_details[0].format.as_str();
            if profile.edit_continuity_format != Some(actual) {
                return error_stream(anyhow::anyhow!(
                    "OpenRouter model {} does not accept `image_edit_details` format {actual}",
                    request.model
                ));
            }
        }

        let edit_boxes = std::mem::take(&mut request.edit_boxes);
        let base_image = request.images.first().cloned();
        let output_format = request.output_format;
        let (size, resolution) = split_openrouter_size(request.resolution);
        let inner = self.send_image_request(
            ApiImageGenRequest {
                model: request.model,
                prompt: request.prompt,
                size,
                resolution,
                aspect_ratio: request.aspect_ratio,
                quality: request.quality,
                style: None,
                n: None,
                input_references: request
                    .images
                    .into_iter()
                    .map(|url| ApiInputReference::Image {
                        image_url: ApiImageUrl { url },
                    })
                    .collect(),
                markup: options.markup.map(|url| ApiInputReference::Image {
                    image_url: ApiImageUrl { url },
                }),
                image_edit_details: options.image_edit_details,
                output_format,
            },
            request.mask,
            options.on_details,
        );
        crate::image_edit::with_edit_boxes(
            self.client.clone(),
            base_image,
            edit_boxes,
            output_format,
            inner,
        )
    }

    fn generate_image(&self, request: flashmind_types::ImageGenRequest) -> CompletionStream {
        let (size, resolution) = split_openrouter_size(request.size);
        self.send_image_request(
            ApiImageGenRequest {
                model: request.model,
                prompt: request.prompt,
                size,
                resolution,
                aspect_ratio: request.aspect_ratio,
                quality: request.quality,
                style: request.style,
                n: request.n,
                input_references: request
                    .input_references
                    .into_iter()
                    .map(|url| ApiInputReference::Image {
                        image_url: ApiImageUrl { url },
                    })
                    .collect(),
                markup: None,
                image_edit_details: Vec::new(),
                output_format: request.output_format,
            },
            None,
            None,
        )
    }

    fn generate_video(&self, request: flashmind_types::VideoGenRequest) -> CompletionStream {
        self.video_stream(request)
    }
}

#[derive(Serialize)]
struct ApiImageGenRequest {
    model: String,
    prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quality: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    style: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    n: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    input_references: Vec<ApiInputReference>,
    #[serde(skip_serializing_if = "Option::is_none")]
    markup: Option<ApiInputReference>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    image_edit_details: Vec<ImageEditDetail>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_format: Option<ImageOutputFormat>,
}

/// OpenRouter distinguishes explicit pixel `size` (`WIDTHxHEIGHT`) from normalized
/// `resolution` tiers (`1K`, `2K`, `4K`, etc.).
fn split_openrouter_size(value: Option<String>) -> (Option<String>, Option<String>) {
    match value {
        Some(v) if v.contains(['x', 'X']) => (Some(v), None),
        Some(v) => (None, Some(v)),
        None => (None, None),
    }
}

impl OpenRouterProvider {
    fn send_image_request(
        &self,
        body: ApiImageGenRequest,
        flux_mask: Option<String>,
        on_details: Option<flashmind_types::ImageEditReceiver>,
    ) -> CompletionStream {
        let output_format = body.output_format;
        let body = serde_json::to_value(body)
            .map_err(anyhow::Error::from)
            .and_then(|body| add_extra_args(body, &self.extra_args))
            .and_then(|mut body| {
                if let Some(mask) = flux_mask {
                    let obj = body
                        .as_object_mut()
                        .context("OpenRouter image request body must be an object")?;
                    let provider = obj
                        .entry("provider")
                        .or_insert_with(|| Value::Object(serde_json::Map::new()))
                        .as_object_mut()
                        .context("OpenRouter `provider` option must be an object")?;
                    let options = provider
                        .entry("options")
                        .or_insert_with(|| Value::Object(serde_json::Map::new()))
                        .as_object_mut()
                        .context("OpenRouter `provider.options` must be an object")?;
                    let bfl = options
                        .entry("black-forest-labs")
                        .or_insert_with(|| Value::Object(serde_json::Map::new()))
                        .as_object_mut()
                        .context(
                            "OpenRouter `provider.options.black-forest-labs` must be an object",
                        )?;
                    bfl.insert("mask".into(), Value::String(mask));
                }
                Ok(body)
            });
        let body = match body {
            Ok(body) => body,
            Err(error) => return error_stream(error),
        };
        let req = attribute(
            self.client.post(self.images_url()).json(&body),
            &self.app_name,
        )
        .bearer_auth(&self.api_key);
        Box::pin(image_stream(
            req,
            Some(self.rate_limiter.clone()),
            output_format,
            true,
            on_details,
        ))
    }
}

#[derive(Serialize)]
#[serde(tag = "type")]
enum ApiInputReference {
    #[serde(rename = "image_url")]
    Image { image_url: ApiImageUrl },
    #[serde(rename = "video_url")]
    Video { video_url: ApiImageUrl },
    #[serde(rename = "audio_url")]
    Audio { audio_url: ApiImageUrl },
}

impl OpenRouterProvider {
    /// Fetch the list of image generation models from OpenRouter.
    pub async fn list_image_models(&self) -> anyhow::Result<Vec<ImageModelInfo>> {
        self.catalog(
            format!("{}/models", self.images_url()),
            "Image models API error",
        )
        .await
    }

    /// Fetch the list of text-to-speech models from OpenRouter.
    pub async fn list_speech_models(&self) -> anyhow::Result<Vec<AudioModelInfo>> {
        self.list_models_with_output("speech").await
    }

    /// Fetch the list of speech-to-text models from OpenRouter.
    pub async fn list_transcription_models(&self) -> anyhow::Result<Vec<AudioModelInfo>> {
        self.list_models_with_output("transcription").await
    }

    async fn list_models_with_output(&self, modality: &str) -> anyhow::Result<Vec<AudioModelInfo>> {
        self.catalog(
            format!("{}?output_modalities={modality}", self.models_url()),
            &format!("Models API error for {modality}"),
        )
        .await
    }

    /// Fetch one of the model lists. `error` starts the message when the
    /// endpoint refuses.
    async fn catalog<T: DeserializeOwned>(
        &self,
        url: String,
        error: &str,
    ) -> anyhow::Result<Vec<T>> {
        let resp = self
            .client
            .get(url)
            .bearer_auth(&self.api_key)
            .timeout(CATALOG_REQUEST_TIMEOUT)
            .send()
            .await?;
        if !resp.status().is_success() {
            anyhow::bail!("{error}: {}", resp.status());
        }
        Ok(resp.json::<Envelope<Vec<T>>>().await?.data)
    }
}

fn merge_audio_models(
    models: &mut Vec<ModelInfo>,
    entries: Vec<AudioModelInfo>,
    category: ModelCategory,
) {
    for entry in entries {
        entry_for(models, entry.id, entry.name, None, &[category]);
    }
}

/// The listed model with this ID, added first when the main list lacks it,
/// with `categories` included.
fn entry_for<'a>(
    models: &'a mut Vec<ModelInfo>,
    id: String,
    name: Option<String>,
    created: Option<i64>,
    categories: &[ModelCategory],
) -> &'a mut ModelInfo {
    let index = models
        .iter()
        .position(|model| model.id == id)
        .unwrap_or_else(|| {
            models.push(ModelInfo {
                video: Default::default(),
                id,
                name,
                created_at: created.and_then(|created| DateTime::from_timestamp(created, 0)),
                context_length: None,
                max_completion_tokens: None,
                capabilities: Default::default(),
                categories: Vec::new(),
                pricing: Default::default(),
                image: Default::default(),
            });
            models.len() - 1
        });
    let model = &mut models[index];
    for category in categories {
        if !model.categories.contains(category) {
            model.categories.push(*category);
        }
    }
    model
}

/// Metadata about an image generation model available through OpenRouter.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageModelInfo {
    pub id: String,
    #[serde(default)]
    pub created: Option<i64>,
    #[serde(default)]
    pub name: Option<String>,
    /// Image options supported by at least one available endpoint.
    #[serde(default)]
    pub supported_parameters: BTreeMap<String, Value>,
}

impl ImageModelInfo {
    fn capabilities(&self) -> ImageModelCapabilities {
        let max_edit_images = self
            .supported_parameters
            .get("input_references")
            .and_then(|value| value.get("max"))
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok());

        let editing = max_edit_images.is_some_and(|max| max > 0);
        ImageModelCapabilities {
            editing,
            style_references: None,
            max_edit_images,
            parameters: self.supported_parameters.clone(),
        }
    }
}

/// Metadata about a speech or transcription model available through OpenRouter.
#[derive(Debug, Clone, Deserialize)]
pub struct AudioModelInfo {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{Server, serve, serve_one};
    use flashmind_types::{FinishReason, StreamEvent};

    /// A provider whose endpoint gives each of `answers` once.
    async fn answering(answers: Vec<(u16, serde_json::Value)>) -> (OpenRouterProvider, Server) {
        let replies = answers
            .into_iter()
            .map(|(status, body)| (status, "application/json", body.to_string()));
        let server = serve(replies.collect()).await;
        let url = server.url.parse().unwrap();
        let provider = OpenRouterProvider::new("key".into()).with_base_url(url);
        (provider, server)
    }

    fn catalog(input: &[&str]) -> serde_json::Value {
        serde_json::json!({ "data": [{
            "id": "example/model",
            "architecture": { "input_modalities": input, "output_modalities": ["text"] }
        }]})
    }

    #[tokio::test]
    async fn capabilities_recover_from_a_failed_fetch_and_are_refreshed() {
        let (provider, server) = answering(vec![
            (500, serde_json::json!({})),
            (200, catalog(&["text", "audio"])),
            (500, serde_json::json!({})),
        ])
        .await;
        let model: Model = "openrouter:example/model".parse().unwrap();
        let due = || async { provider.model_caps.lock().await.refresh_at = None };

        assert!(!provider.capabilities(&model).await.audio);
        assert!(!provider.capabilities(&model).await.audio, "no retry yet");
        due().await;
        assert!(provider.capabilities(&model).await.audio);
        due().await;
        assert!(
            provider.capabilities(&model).await.audio,
            "the old list stays"
        );
        assert_eq!(server.requests().await.len(), 3);
    }

    #[tokio::test]
    async fn audio_is_left_out_only_for_a_model_known_to_refuse_it() {
        use flashmind_types::{ContentPart, Message};
        use futures_util::StreamExt;

        for (models, sent_as_audio) in [
            ((200, catalog(&["text"])), false),
            ((200, catalog(&["text", "audio"])), true),
            ((500, serde_json::json!({})), true),
        ] {
            let refused = (400, serde_json::json!({ "error": { "message": "stop" } }));
            let (provider, server) = answering(vec![models, refused]).await;
            let audio = ContentPart::Audio {
                media_type: "audio/wav".into(),
                filename: "memo.wav".into(),
                data: "YWJj".into(),
            };
            let request = CompletionRequest::new(
                "openrouter:example/model".parse().unwrap(),
                vec![Message::user_with_parts("listen", vec![audio])],
            );
            let _ = provider.complete(request).next().await;

            let sent = server.requests().await.remove(1).body.to_string();
            assert_eq!(sent.contains("input_audio"), sent_as_audio);
            assert_eq!(sent.contains("does not take audio"), !sent_as_audio);
        }
    }

    #[tokio::test]
    async fn an_invoice_replaces_only_the_streamed_counts_it_has() {
        let body = serde_json::json!({"data":{
            "model":"served-model","total_cost":0.012345,"native_tokens_prompt":50,
            "native_tokens_cached":40,"native_tokens_completion":3
        }});
        let url = crate::sse::tests::response_url(body.to_string(), false).await;
        let streamed = TokenUsage {
            prompt_tokens: 7,
            cache_creation_tokens: 4,
            cache_creation_1h_tokens: 3,
            reasoning_tokens: 2,
            ..Default::default()
        };
        let usage = generation_usage(Client::new().get(url), "example-id", streamed)
            .await
            .unwrap();
        assert_eq!(usage.response_model.as_deref(), Some("served-model"));
        assert_eq!(usage.billed_usd, Some("0.012345".parse().unwrap()));
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.cache_read_tokens,
                usage.completion_tokens
            ),
            (50, 40, 3)
        );
        assert_eq!(
            (
                usage.cache_creation_tokens,
                usage.cache_creation_1h_tokens,
                usage.reasoning_tokens
            ),
            (4, 3, 2)
        );
    }

    #[test]
    fn chat_completions_list_loaded_tools_last() {
        let request = crate::deferred::tests::request("openrouter:z-ai/glm-5.3-flash");
        let body = serde_json::to_value(build_api_request(&request, None)).unwrap();
        let names: Vec<_> = body["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["read", "tool_search", "docs", "mail"]);
        assert!(!body.to_string().contains("defer_loading"));
        assert_eq!(body["messages"][3]["content"], "Loaded");
    }

    #[test]
    fn audio_catalogs_merge_categories_without_losing_metadata_or_duplicating_ids() {
        let mut models = Vec::new();
        merge_audio_models(
            &mut models,
            vec![AudioModelInfo {
                id: "shared".into(),
                name: Some("Speech".into()),
            }],
            ModelCategory::Tts,
        );
        models[0].context_length = Some(1000);
        for _ in 0..2 {
            merge_audio_models(
                &mut models,
                vec![
                    AudioModelInfo {
                        id: "shared".into(),
                        name: None,
                    },
                    AudioModelInfo {
                        id: "transcribe".into(),
                        name: None,
                    },
                ],
                ModelCategory::Stt,
            );
        }
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].name.as_deref(), Some("Speech"));
        assert_eq!(models[0].context_length, Some(1000));
        assert_eq!(
            models[0].categories,
            [ModelCategory::Tts, ModelCategory::Stt]
        );
        assert_eq!(models[1].categories, [ModelCategory::Stt]);
    }

    #[test]
    fn image_catalog_keeps_supported_options_and_reference_limit() {
        let model: ImageModelInfo = serde_json::from_value(serde_json::json!({
            "id":"example/model",
            "supported_parameters": {
                "resolution":{"type":"enum","values":["1K","2K"]},
                "input_references":{"type":"range","min":0,"max":4},
                "output_format":{"type":"enum","values":["png","webp"]}
            }
        }))
        .unwrap();
        let caps = model.capabilities();
        assert!(caps.editing);
        assert_eq!(caps.max_edit_images, Some(4));
        assert_eq!(caps.parameters["resolution"]["values"][1], "2K");
        assert_eq!(caps.parameters["output_format"]["values"][1], "webp");
    }
    use crate::sse::{
        DEFAULT_STREAM_IDLE_TIMEOUT, DEFAULT_STREAM_START_TIMEOUT, completion_request_error,
        process_sse_events, process_sse_stream,
    };
    use crate::wire_types::{ApiContent, ApiMessage};
    use eventsource_stream::Eventsource;
    use flashmind_types::ToolCall;
    use futures_util::StreamExt;

    #[tokio::test]
    async fn completion_connection_failure_is_retryable_and_preserves_source() {
        use std::net::Ipv4Addr;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        drop(listener);
        let source = http_client_builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(url)
            .send()
            .await
            .unwrap_err();
        assert!(source.is_connect());

        let error = completion_request_error("example", source.into());
        assert_eq!(
            error.downcast_ref::<LlmError>().unwrap().kind,
            LlmErrorKind::StreamError
        );
        assert!(error.downcast_ref::<reqwest::Error>().unwrap().is_connect());
        assert!(error.to_string().contains("Request failed:"));
    }

    #[tokio::test]
    async fn invalid_completion_request_is_not_retried() {
        let source = http_client_builder()
            .build()
            .unwrap()
            .get("invalid url")
            .send()
            .await
            .unwrap_err();
        assert!(source.is_builder());
        let error = completion_request_error("example", source.into());
        assert_eq!(
            error.downcast_ref::<LlmError>().unwrap().kind,
            LlmErrorKind::Other
        );
    }

    #[test]
    fn chat_category_requires_text_input_and_output() {
        let assert_chat = |input: &[&str], output: &[&str], expected| {
            let entry: ModelEntry = serde_json::from_value(serde_json::json!({
                "id": "example/model",
                "architecture": { "input_modalities": input, "output_modalities": output }
            }))
            .unwrap();
            let capabilities = OpenRouterProvider::entry_capabilities(&entry);
            assert_eq!(
                OpenRouterProvider::entry_categories(&entry, &capabilities)
                    .contains(&ModelCategory::Chat),
                expected,
                "input: {input:?}, output: {output:?}"
            );
        };
        assert_chat(&["text"], &["text"], true);
        assert_chat(&["text", "image"], &["text", "image"], true);
        assert_chat(&["text"], &["image"], false);
        assert_chat(&["text", "image"], &["video"], false);
        assert_chat(&["audio"], &["text"], false);
        assert_chat(&["text"], &["audio"], false);
        assert_chat(&[], &[], true);

        let entry: ModelEntry = serde_json::from_value(serde_json::json!({
            "id": "example/legacy"
        }))
        .unwrap();
        let capabilities = OpenRouterProvider::entry_capabilities(&entry);
        assert!(
            OpenRouterProvider::entry_categories(&entry, &capabilities)
                .contains(&ModelCategory::Chat)
        );
    }

    async fn timed_completion_events(
        chunks: Vec<&'static str>,
        interval: Duration,
        start_timeout: Duration,
        idle_timeout: Duration,
    ) -> Vec<anyhow::Result<StreamEvent>> {
        let bytes = stream! {
            for chunk in chunks {
                tokio::time::sleep(interval).await;
                yield Ok::<_, reqwest::Error>(chunk.as_bytes());
            }
        };
        process_sse_events(bytes.eventsource(), &mut None, start_timeout, idle_timeout)
            .collect()
            .await
    }

    #[tokio::test(start_paused = true)]
    async fn slow_first_output_has_a_separate_deadline() {
        use crate::sse::tests::CONTENT;
        let bytes = stream! {
            tokio::time::sleep(Duration::from_secs(180)).await;
            yield Ok::<_, reqwest::Error>(CONTENT.as_bytes());
            yield Ok::<_, reqwest::Error>(b"data: [DONE]\n\n".as_slice());
        };
        let events: Vec<_> = process_sse_events(
            bytes.eventsource(),
            &mut None,
            DEFAULT_STREAM_START_TIMEOUT,
            DEFAULT_STREAM_IDLE_TIMEOUT,
        )
        .collect()
        .await;
        assert!(events.iter().all(Result::is_ok), "{events:?}");
        assert!(matches!(
            events.first(),
            Some(Ok(StreamEvent::ContentDelta(_)))
        ));
        assert!(matches!(events.last(), Some(Ok(StreamEvent::Finished(_)))));
    }

    #[tokio::test(start_paused = true)]
    async fn startup_keepalives_and_usage_do_not_extend_the_deadline() {
        use crate::sse::tests::{USAGE, assert_stream_error};
        let events = timed_completion_events(
            vec![
                ": keepalive\n\n",
                USAGE,
                ": keepalive\n\n",
                USAGE,
                "data: [DONE]\n\n",
            ],
            Duration::from_secs(200),
            DEFAULT_STREAM_START_TIMEOUT,
            DEFAULT_STREAM_IDLE_TIMEOUT,
        )
        .await;
        assert_stream_error(&events);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Usage(_))))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn first_output_switches_to_the_shorter_idle_deadline() {
        use crate::sse::tests::{CONTENT, assert_stream_error};
        let events = timed_completion_events(
            vec![CONTENT, "data: [DONE]\n\n"],
            Duration::from_secs(200),
            DEFAULT_STREAM_START_TIMEOUT,
            DEFAULT_STREAM_IDLE_TIMEOUT,
        )
        .await;
        assert!(matches!(
            events.first(),
            Some(Ok(StreamEvent::ContentDelta(_)))
        ));
        assert_stream_error(&events);
    }

    #[tokio::test(start_paused = true)]
    async fn reasoning_bursts_keep_startup_deadline_until_answer_starts() {
        use crate::sse::tests::CONTENT;
        let reasoning = "data: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking\"}}]}\n\n";
        let events = timed_completion_events(
            vec![reasoning, reasoning, CONTENT],
            Duration::from_secs(300),
            Duration::from_secs(600),
            Duration::from_secs(180),
        )
        .await;
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::ContentDelta(_)))),
            "{events:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn output_resets_idle_deadline_for_long_completions() {
        use crate::sse::tests::CONTENT;
        let reasoning = "data: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking\"}}]}\n\n";
        let events = timed_completion_events(
            vec![
                CONTENT,
                reasoning,
                CONTENT,
                reasoning,
                CONTENT,
                "data: [DONE]\n\n",
            ],
            Duration::from_millis(40),
            DEFAULT_STREAM_START_TIMEOUT,
            Duration::from_millis(150),
        )
        .await;
        assert!(events.iter().all(Result::is_ok));
        assert_eq!(
            events
                .iter()
                .filter(|event| !matches!(event, Ok(StreamEvent::ReasoningDetailsDelta(_))))
                .count(),
            6
        );
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn keepalives_and_usage_do_not_hide_a_stalled_completion() {
        use crate::sse::tests::{CONTENT, USAGE, assert_stream_error};
        let events = timed_completion_events(
            vec![
                CONTENT,
                ": keepalive\n\n",
                USAGE,
                ": keepalive\n\n",
                USAGE,
                ": keepalive\n\n",
                "data: [DONE]\n\n",
            ],
            Duration::from_millis(40),
            DEFAULT_STREAM_START_TIMEOUT,
            Duration::from_millis(150),
        )
        .await;
        assert_stream_error(&events);
        assert!(
            events
                .last()
                .unwrap()
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("idle timeout")
        );
    }

    #[tokio::test]
    async fn stream_idle_timeout_can_be_customized() {
        let regular: Model = "openrouter:anthropic/claude-sonnet-4".parse().unwrap();
        let gemini: Model = "openrouter:google/gemini-4-carbon".parse().unwrap();

        let provider = OpenRouterProvider::new("test-key".into());
        assert_eq!(
            provider.stream_timeouts(&regular),
            (Duration::from_secs(600), Duration::from_secs(180))
        );
        assert_eq!(
            provider.stream_timeouts(&gemini),
            (Duration::from_secs(1_200), Duration::from_secs(600))
        );

        let provider = provider.with_stream_idle_timeout(Duration::from_secs(45));
        assert_eq!(
            provider.stream_timeouts(&regular),
            (Duration::from_secs(600), Duration::from_secs(45))
        );
        assert_eq!(
            provider.stream_timeouts(&gemini),
            (Duration::from_secs(1_200), Duration::from_secs(45))
        );

        let longer_idle = OpenRouterProvider::new("test-key".into())
            .with_stream_idle_timeout(Duration::from_secs(900));
        assert_eq!(
            longer_idle.stream_timeouts(&regular),
            (Duration::from_secs(900), Duration::from_secs(900))
        );

        let provider = provider.with_stream_start_timeout(Duration::from_secs(90));
        assert_eq!(
            provider.stream_timeouts(&regular),
            (Duration::from_secs(90), Duration::from_secs(45))
        );
        assert_eq!(
            provider.stream_timeouts(&gemini),
            (Duration::from_secs(90), Duration::from_secs(45))
        );
    }

    async fn completion_events(
        body: String,
        transport_failure: bool,
    ) -> Vec<anyhow::Result<StreamEvent>> {
        let response = crate::sse::tests::response(body, transport_failure).await;
        process_sse_stream(
            response,
            DEFAULT_STREAM_START_TIMEOUT,
            DEFAULT_STREAM_IDLE_TIMEOUT,
        )
        .collect()
        .await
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
    async fn provider_stream_error_preserves_cause_even_with_done_marker() {
        use crate::sse::tests::assert_stream_error;

        for end in ["", "data: [DONE]\n\n"] {
            let body = format!(
                "data: {{\"id\":\"gen-test\",\"error\":{{\"code\":\"server_error\",\"message\":\"Provider disconnected unexpectedly\"}},\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"error\"}}]}}\n\n{end}"
            );
            let events = completion_events(body, false).await;
            assert_stream_error(&events);
            let error = events.last().unwrap().as_ref().unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("Provider disconnected unexpectedly")
            );
        }
    }

    #[tokio::test]
    async fn provider_error_without_choices_preserves_cause() {
        let body = "data: {\"error\":{\"code\":502,\"message\":\"Provider unavailable\"}}\n\n";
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
    async fn a_refused_stream_reports_the_refusal_instead_of_a_broken_stream() {
        use crate::sse::tests::{REFUSAL, REFUSAL_FINISH, assert_content_filtered};
        let events =
            completion_events(format!("{REFUSAL}{REFUSAL_FINISH}data: [DONE]\n\n"), false).await;
        assert_content_filtered(&events);
        let error = events.last().unwrap().as_ref().unwrap_err();
        assert!(error.to_string().contains("violative cyber content"));
    }

    #[tokio::test]
    async fn an_empty_content_filtered_stream_is_not_an_interrupted_stream() {
        use crate::sse::tests::{REFUSAL_FINISH, assert_content_filtered};
        let events = completion_events(format!("{REFUSAL_FINISH}data: [DONE]\n\n"), false).await;
        assert_content_filtered(&events);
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
    async fn usage_names_the_upstream_that_served_the_request() {
        use crate::sse::tests::USAGE;
        let first = r#"data: {"model":"google/gemini-4-carbon","provider":"Google AI Studio","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}"#;
        let events = completion_events(format!("{first}\n\n{USAGE}data: [DONE]\n\n"), false).await;
        let usage = events
            .iter()
            .find_map(|event| match event {
                Ok(StreamEvent::Usage(usage)) => Some(usage),
                _ => None,
            })
            .expect("usage");
        assert_eq!(usage.provider.as_deref(), Some("Google AI Studio"));
        assert_eq!(
            usage.response_model.as_deref(),
            Some("google/gemini-4-carbon")
        );
    }

    #[test]
    fn test_openrouter_new() {
        let provider = OpenRouterProvider::with_rate_limit("test-key".into(), 200);
        assert_eq!(provider.name(), "openrouter");
    }

    #[tokio::test]
    async fn openrouter_edit_sends_markup_and_emits_cost_and_edit_details_before_file() {
        use futures_util::StreamExt;
        use rust_decimal::Decimal;

        let reply = serde_json::json!({
            "created": 1748372400,
            "data": [{
                "b64_json": "YQ==",
                "media_type": "image/png",
                "image_edit_details": [{
                    "type": "image_edit.encrypted",
                    "format": "openai-images-v1",
                    "data": "gAAAAABo_opaque",
                    "id": "gen-1"
                }]
            }],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 4175,
                "total_tokens": 4295,
                "cost": 0.042
            }
        });
        let (provider, server) = answering(vec![(200, reply)]).await;
        let (tx, rx) = std::sync::mpsc::channel();
        let events: Vec<_> = provider
            .edit_image_with_options(
                ImageEditRequest {
                    model: "openai/gpt-image-2.6-sunburst".into(),
                    prompt: "Replace the sign inside the red circle".into(),
                    images: vec!["data:image/png;base64,YmFzZQ==".into()],
                    resolution: Some("1024x1024".into()),
                    quality: Some("high".into()),
                    output_format: Some(ImageOutputFormat::Png),
                    ..Default::default()
                },
                ImageEditOptions {
                    markup: Some("data:image/png;base64,bWFya3Vw".into()),
                    on_details: Some(std::sync::Arc::new(move |details| {
                        tx.send(details).unwrap()
                    })),
                    ..Default::default()
                },
            )
            .collect()
            .await;

        let sent = server.requests().await;
        assert_eq!(sent.len(), 1);
        assert!(sent[0].headers.starts_with("post /images "));
        assert_eq!(sent[0].body["model"], "openai/gpt-image-2.6-sunburst");
        assert_eq!(
            sent[0].body["input_references"][0]["image_url"]["url"],
            "data:image/png;base64,YmFzZQ=="
        );
        assert_eq!(
            sent[0].body["markup"],
            serde_json::json!({
                "type": "image_url",
                "image_url": { "url": "data:image/png;base64,bWFya3Vw" }
            })
        );
        assert_eq!(sent[0].body["size"], "1024x1024");
        assert!(sent[0].body.get("resolution").is_none());

        assert!(events.iter().all(Result::is_ok), "{events:?}");
        let usage_pos = events
            .iter()
            .position(|e| matches!(e, Ok(StreamEvent::Usage(u)) if u.billed_usd == Some(Decimal::new(42, 3))))
            .expect("Usage event with billed_usd");
        let file_pos = events
            .iter()
            .position(|e| matches!(e, Ok(StreamEvent::FileAttachment { media_type, data, .. }) if media_type == "image/png" && data == b"a"))
            .expect("FileAttachment event");
        assert!(usage_pos < file_pos);
        let details = rx.try_recv().unwrap();
        assert_eq!(details[0].format, "openai-images-v1");
        assert_eq!(details[0].data, "gAAAAABo_opaque");
    }

    #[tokio::test]
    async fn openrouter_edit_forwards_continuity_details_and_rejects_mismatched_format() {
        use futures_util::StreamExt;

        let reply = serde_json::json!({
            "data": [{ "b64_json": "YQ==", "media_type": "image/png" }]
        });
        let (provider, server) = answering(vec![(200, reply)]).await;
        let gemini_detail = ImageEditDetail {
            kind: "image_edit.encrypted".into(),
            format: "google-gemini-v1".into(),
            data: "thought-sig-123".into(),
            id: None,
        };
        let events: Vec<_> = provider
            .edit_image_with_options(
                ImageEditRequest {
                    model: "google/gemini-nano-banana-3".into(),
                    prompt: "Make the hat red".into(),
                    images: vec!["data:image/png;base64,YmFzZQ==".into()],
                    resolution: Some("2K".into()),
                    aspect_ratio: Some("16:9".into()),
                    ..Default::default()
                },
                ImageEditOptions {
                    image_edit_details: vec![gemini_detail.clone()],
                    ..Default::default()
                },
            )
            .collect()
            .await;

        assert!(events.iter().all(Result::is_ok), "{events:?}");

        // Mismatched provider format fails cleanly without hitting the network.
        let bad: Vec<_> = provider
            .edit_image_with_options(
                ImageEditRequest {
                    model: "openai/gpt-image-2.6-sunburst".into(),
                    prompt: "Make the hat red".into(),
                    images: vec!["data:image/png;base64,YmFzZQ==".into()],
                    ..Default::default()
                },
                ImageEditOptions {
                    image_edit_details: vec![gemini_detail],
                    ..Default::default()
                },
            )
            .collect()
            .await;
        assert!(
            bad.last()
                .unwrap()
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("google-gemini-v1")
        );

        let sent = server.requests().await;
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].body["resolution"], "2K");
        assert!(sent[0].body.get("size").is_none());
        assert_eq!(
            sent[0].body["image_edit_details"][0]["format"],
            "google-gemini-v1"
        );
        assert_eq!(
            sent[0].body["image_edit_details"][0]["data"],
            "thought-sig-123"
        );
    }

    #[tokio::test]
    async fn openrouter_edit_routes_flux31_mask_passthrough_and_rejects_unsupported_models() {
        use futures_util::StreamExt;

        let reply = serde_json::json!({
            "data": [{ "b64_json": "YQ==", "media_type": "image/png" }]
        });
        let (provider, server) = answering(vec![(200, reply)]).await;
        let events: Vec<_> = provider
            .edit_image(ImageEditRequest {
                model: "black-forest-labs/flux-3-1-image".into(),
                prompt: "Add snow".into(),
                images: vec!["data:image/png;base64,YmFzZQ==".into()],
                mask: Some("data:image/png;base64,bWFzaw==".into()),
                ..Default::default()
            })
            .collect()
            .await;

        assert!(events.iter().all(Result::is_ok), "{events:?}");

        // Unsupported markup and mask fail cleanly before hitting the network.
        let bad_markup: Vec<_> = provider
            .edit_image_with_options(
                ImageEditRequest {
                    model: "qwen/qwen-image-3".into(),
                    prompt: "Edit".into(),
                    images: vec!["data:image/png;base64,YmFzZQ==".into()],
                    ..Default::default()
                },
                ImageEditOptions {
                    markup: Some("data:image/png;base64,bWFya3Vw".into()),
                    ..Default::default()
                },
            )
            .collect()
            .await;
        assert!(
            bad_markup
                .last()
                .unwrap()
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("markup")
        );

        let bad_mask: Vec<_> = provider
            .edit_image(ImageEditRequest {
                model: "qwen/qwen-image-3".into(),
                prompt: "Edit".into(),
                images: vec!["data:image/png;base64,YmFzZQ==".into()],
                mask: Some("data:image/png;base64,bWFzaw==".into()),
                ..Default::default()
            })
            .collect()
            .await;
        assert!(
            bad_mask
                .last()
                .unwrap()
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("mask")
        );

        let sent = server.requests().await;
        assert_eq!(sent.len(), 1);
        assert_eq!(
            sent[0].body["provider"]["options"]["black-forest-labs"]["mask"],
            "data:image/png;base64,bWFzaw=="
        );
    }

    #[test]
    fn openrouter_image_capabilities_and_profiles_match_provider_support() {
        use flashmind_types::ImageLocalEditMode;

        let gpt26 =
            ImageEditProfile::for_model(&Provider::OpenRouter, "openai/gpt-image-2.6-sunburst");
        assert_eq!(gpt26.local_edit_mode, ImageLocalEditMode::Markup);
        assert!(gpt26.supports_markup);
        assert!(!gpt26.supports_mask);
        assert_eq!(gpt26.edit_continuity_format, Some("openai-images-v1"));

        let gemini =
            ImageEditProfile::for_model(&Provider::OpenRouter, "google/gemini-nano-banana-3");
        assert_eq!(gemini.local_edit_mode, ImageLocalEditMode::Guide);
        assert!(!gemini.supports_markup);
        assert_eq!(gemini.edit_continuity_format, Some("google-gemini-v1"));

        let flux =
            ImageEditProfile::for_model(&Provider::OpenRouter, "black-forest-labs/flux-3-1-image");
        assert_eq!(flux.local_edit_mode, ImageLocalEditMode::Guide);
        assert!(flux.supports_mask);
        assert!(!flux.supports_markup);

        let openai_direct = ImageEditProfile::for_model(&Provider::OpenAi, "gpt-image-2.6-flare");
        assert_eq!(openai_direct.local_edit_mode, ImageLocalEditMode::Mask);
        assert!(openai_direct.supports_mask);
        assert!(!openai_direct.supports_markup);
        assert!(!openai_direct.supports_aspect_ratio);

        let zai = ImageEditProfile::for_model(&Provider::Custom("zai".into()), "glm-image");
        assert!(!zai.supports_editing);

        let info: ImageModelInfo = serde_json::from_value(serde_json::json!({
            "id": "openai/gpt-image-2.6-sunburst",
            "supported_parameters": {
                "input_references": { "type": "range", "min": 0, "max": 16 }
            }
        }))
        .unwrap();
        let caps = info.capabilities();
        assert!(caps.editing);
        let profile = ImageEditProfile::for_model(&Provider::OpenRouter, &info.id);
        assert!(profile.supports_markup);
        assert!(!profile.supports_mask);
        assert!(profile.edit_continuity_format.is_some());
        assert_eq!(caps.max_edit_images, Some(16));
    }

    #[test]
    fn jev_request_serializes_typed_questions() {
        let request = JevRequest {
            model: JEV_LATEST_MODEL.into(),
            state: serde_json::json!({"ticket": "The payment page is blank."}),
            questions: BTreeMap::from([
                (
                    "is_bug".into(),
                    JevQuestion::Noul {
                        instructions: "Is this a software defect?".into(),
                        criteria: Some(BTreeMap::from([
                            ("false".into(), "Question or feature request".into()),
                            ("true".into(), "Broken behavior".into()),
                        ])),
                    },
                ),
                (
                    "urgency".into(),
                    JevQuestion::Score {
                        instructions: "How urgent is this?".into(),
                        criteria: vec!["Low".into(), "High".into()],
                    },
                ),
            ]),
        };

        assert_eq!(
            serde_json::to_value(request).unwrap(),
            serde_json::json!({
                "model": "jev-latest",
                "state": {"ticket": "The payment page is blank."},
                "questions": {
                    "is_bug": {
                        "type": "noul",
                        "instructions": "Is this a software defect?",
                        "criteria": {
                            "false": "Question or feature request",
                            "true": "Broken behavior"
                        }
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent is this?",
                        "criteria": ["Low", "High"]
                    }
                }
            })
        );
    }

    #[test]
    fn jev_response_preserves_answers() {
        let response: JevResponse = serde_json::from_value(serde_json::json!({
            "id": "decision-id",
            "model": "typesafe/jev-1.13",
            "provider": "TypeSafe",
            "answers": {
                "is_bug": {"type": "noul", "noul": 0.98},
                "urgency": {"type": "score", "score": 2}
            },
            "usage": {"input_tokens": 275, "output_tokens": 20, "cost": 0.00003}
        }))
        .unwrap();

        assert_eq!(response.model, "typesafe/jev-1.13");
        assert_eq!(response.answers["is_bug"]["noul"], 0.98);
        assert_eq!(response.usage.input_tokens, 275);
    }

    #[test]
    fn test_message_conversion() {
        use flashmind_types::Message;
        let msg = Message::user("Hello");
        let api_msg = ApiMessage::from(&msg);
        assert_eq!(api_msg.role, "user");
        match &api_msg.content {
            ApiContent::Text(t) => assert_eq!(t, "Hello"),
            _ => panic!("expected text content"),
        }
    }

    #[test]
    fn test_tool_message_conversion() {
        use flashmind_types::Message;
        let msg = Message::tool_result("call-1", "result");
        let api_msg = ApiMessage::from(&msg);
        assert_eq!(api_msg.role, "tool");
        assert_eq!(api_msg.tool_call_id.as_deref(), Some("call-1"));
    }

    #[test]
    fn questions_reject_unknown_fields_instead_of_dropping_them() {
        for mut question in [
            serde_json::json!({"type": "noul", "instructions": "Check"}),
            serde_json::json!({"type": "choice", "instructions": "Choose", "criteria": {"a": "Option A"}}),
            serde_json::json!({"type": "score", "instructions": "Rate", "criteria": ["low", "high"]}),
        ] {
            assert!(serde_json::from_value::<JevQuestion>(question.clone()).is_ok());
            question["unexpected"] = serde_json::json!(true);
            let error = serde_json::from_value::<JevQuestion>(question).unwrap_err();
            assert!(error.to_string().contains("unexpected"));
        }
    }

    #[test]
    fn test_assistant_with_tool_calls_conversion() {
        use flashmind_types::Message;
        let msg = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "tc-1".into(),
                name: "file_read".into(),
                arguments: serde_json::json!({"path": "/tmp/test"}),
            }],
        );
        let api_msg = ApiMessage::from(&msg);
        assert_eq!(api_msg.role, "assistant");
        match &api_msg.content {
            ApiContent::Text(t) => assert_eq!(t, ""),
            _ => panic!("expected text content"),
        }
        let calls = api_msg.tool_calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "file_read");
    }

    #[test]
    fn model_quantization_override_preserves_other_routing() {
        let defaults = ProviderPreferences {
            quantizations: vec![Quantization::Fp8],
            zdr: Some(true),
            ..Default::default()
        };
        let overrides = BTreeMap::from([("example/model".to_string(), vec![])]);
        let model = "openrouter:example/model".parse().unwrap();
        let other = "openrouter:example/other".parse().unwrap();
        let routing =
            model_routing_preferences(Some(&defaults), &overrides, &HashMap::new(), &model)
                .unwrap();
        let json = serde_json::to_value(routing).unwrap();
        assert!(json.get("quantizations").is_none());
        assert_eq!(json["zdr"], true);
        let routing =
            model_routing_preferences(Some(&defaults), &overrides, &HashMap::new(), &other)
                .unwrap();
        assert_eq!(routing.quantizations, vec![Quantization::Fp8]);
    }

    #[test]
    fn model_quantization_vendor_wildcard_matches_and_exact_wins() {
        let defaults = ProviderPreferences {
            quantizations: vec![Quantization::Fp8, Quantization::Fp16],
            zdr: Some(true),
            ..Default::default()
        };
        let overrides = BTreeMap::from([
            ("openai/*".to_string(), vec![Quantization::Unknown]),
            ("anthropic/*".to_string(), vec![]),
            ("openai/gpt-specific".to_string(), vec![Quantization::Bf16]),
        ]);

        let gpt: Model = "openrouter:openai/gpt-5:nitro".parse().unwrap();
        let routing =
            model_routing_preferences(Some(&defaults), &overrides, &HashMap::new(), &gpt).unwrap();
        assert_eq!(routing.quantizations, vec![Quantization::Unknown]);
        assert_eq!(routing.zdr, Some(true));

        let tilde_gpt: Model = "openrouter:~openai/gpt-latest".parse().unwrap();
        let routing =
            model_routing_preferences(Some(&defaults), &overrides, &HashMap::new(), &tilde_gpt)
                .unwrap();
        assert_eq!(routing.quantizations, vec![Quantization::Unknown]);

        let specific: Model = "openrouter:openai/gpt-specific".parse().unwrap();
        let routing =
            model_routing_preferences(Some(&defaults), &overrides, &HashMap::new(), &specific)
                .unwrap();
        assert_eq!(routing.quantizations, vec![Quantization::Bf16]);

        let claude: Model = "openrouter:anthropic/claude-opus".parse().unwrap();
        let routing =
            model_routing_preferences(Some(&defaults), &overrides, &HashMap::new(), &claude)
                .unwrap();
        let json = serde_json::to_value(routing).unwrap();
        assert!(json.get("quantizations").is_none());

        let other: Model = "openrouter:deepseek/deepseek-v4".parse().unwrap();
        let routing =
            model_routing_preferences(Some(&defaults), &overrides, &HashMap::new(), &other)
                .unwrap();
        assert_eq!(
            routing.quantizations,
            vec![Quantization::Fp8, Quantization::Fp16]
        );
    }

    #[test]
    fn model_routing_overrides_inherit_omitted_fields_and_clear_lists() {
        let defaults = ProviderPreferences {
            zdr: Some(true),
            quantizations: vec![Quantization::Fp8],
            order: vec!["preferred".into()],
            only: vec!["google-vertex/global".into()],
            ignore: vec!["excluded".into()],
            allow_fallbacks: Some(false),
            data_collection: Some("deny".into()),
            ..Default::default()
        };
        let model: Model = "openrouter:example/model".parse().unwrap();
        let quantizations = BTreeMap::from([("example/model".into(), vec![Quantization::Fp16])]);
        let overrides = HashMap::from([(
            model.clone(),
            RoutingOverride {
                zdr: Some(false),
                sort: Some(ProviderSort::Latency),
                quantizations: Some(vec![]),
                order: Some(vec![]),
                only: Some(vec![]),
                ignore: Some(vec![]),
                ..Default::default()
            },
        )]);
        let routing =
            model_routing_preferences(Some(&defaults), &quantizations, &overrides, &model).unwrap();
        let json = serde_json::to_value(routing).unwrap();
        assert_eq!(json["zdr"], false);
        assert_eq!(json["sort"], "latency");
        assert_eq!(json["allow_fallbacks"], false);
        assert_eq!(json["data_collection"], "deny");
        for field in ["quantizations", "order", "only", "ignore"] {
            assert!(json.get(field).is_none());
        }
        for other in ["openrouter:example/other", "openai:example/model"] {
            let other = other.parse().unwrap();
            let routing =
                model_routing_preferences(Some(&defaults), &BTreeMap::new(), &overrides, &other)
                    .unwrap();
            assert_eq!(routing.zdr, Some(true));
            assert_eq!(routing.quantizations, [Quantization::Fp8]);
            assert_eq!(routing.only, ["google-vertex/global"]);
            assert!(
                model_routing_preferences(None, &BTreeMap::new(), &overrides, &other).is_none()
            );
        }
        let routing =
            model_routing_preferences(None, &BTreeMap::new(), &overrides, &model).unwrap();
        assert_eq!(routing.zdr, Some(false));
    }

    #[test]
    fn vendor_routing_override_applies_only_and_exact_model_wins() {
        let vendor: Model = "openrouter:anthropic/*".parse().unwrap();
        let sonnet: Model = "openrouter:anthropic/claude-sonnet-5.5".parse().unwrap();
        let opus: Model = "openrouter:anthropic/claude-opus-5.5".parse().unwrap();
        let overrides = HashMap::from([
            (
                vendor,
                RoutingOverride {
                    only: Some(vec!["google-vertex/global".into()]),
                    ..Default::default()
                },
            ),
            (
                opus.clone(),
                RoutingOverride {
                    only: Some(vec!["anthropic".into()]),
                    ..Default::default()
                },
            ),
        ]);

        let routing =
            model_routing_preferences(None, &BTreeMap::new(), &overrides, &sonnet).unwrap();
        assert_eq!(routing.only, ["google-vertex/global"]);

        let routing = model_routing_preferences(None, &BTreeMap::new(), &overrides, &opus).unwrap();
        assert_eq!(routing.only, ["anthropic"]);
    }

    #[test]
    fn parse_openrouter_model_slug_normalizes_and_rejects_bad_inputs() {
        assert_eq!(
            parse_openrouter_model_slug("openrouter:anthropic/claude-opus-5.5").unwrap(),
            ("anthropic", "claude-opus-5.5")
        );
        assert_eq!(
            parse_openrouter_model_slug("~anthropic/claude-opus-5.5:nitro").unwrap(),
            ("anthropic", "claude-opus-5.5")
        );
        for bad in [
            "anthropic/*",
            "openrouter:anthropic/*",
            "no-slash",
            "a/b/c",
            "../etc/passwd",
            "anthropic/model?x=1",
        ] {
            assert!(parse_openrouter_model_slug(bad).is_err(), "{bad}");
        }
    }

    #[tokio::test]
    async fn fetch_model_endpoints_parses_openrouter_response() {
        let body = serde_json::json!({
            "data": {
                "id": "anthropic/claude-opus-5.5",
                "endpoints": [
                    {
                        "tag": "google-vertex/global",
                        "provider_name": "Google",
                        "name": "Google | anthropic/claude-opus-5.5",
                        "context_length": 1000000,
                        "quantization": "unknown",
                        "max_completion_tokens": 128000,
                        "pricing": {
                            "prompt": "0.000004",
                            "completion": "0.00002",
                            "input_cache_read": "0.0000002",
                            "input_cache_write": "0.000005"
                        },
                        "status": 0,
                        "supports_implicit_caching": false
                    }
                ]
            }
        })
        .to_string();
        let server = serve_one(200, "application/json", body).await;

        let client = reqwest::Client::new();
        let endpoints = fetch_model_endpoints_from(
            &client,
            &server.url,
            None,
            "openrouter:anthropic/claude-opus-5.5",
        )
        .await
        .unwrap();
        let req = server.request().await.line;
        assert!(
            req.starts_with("GET /models/anthropic/claude-opus-5.5/endpoints HTTP/1.1"),
            "{req}"
        );
        assert_eq!(endpoints.len(), 1);
        assert_eq!(endpoints[0].tag, "google-vertex/global");
        assert_eq!(endpoints[0].provider_name, "Google");
        assert_eq!(endpoints[0].quantization.as_deref(), Some("unknown"));
        assert_eq!(endpoints[0].pricing.prompt.as_deref(), Some("0.000004"));
    }

    #[test]
    fn reasoning_replay_keeps_complete_blocks_and_plaintext_fallback() {
        use flashmind_types::Message;
        let details = serde_json::json!([
            {"type":"reasoning.text","text":"Check facts","signature":"signature","index":0},
            {"type":"reasoning.encrypted","data":"opaque","id":"rs_example","index":1,"extra":true}
        ]);
        let mut signed = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_provider".into(),
                name: "example".into(),
                arguments: serde_json::json!({}),
            }],
        );
        signed.reasoning = Some("Check facts".into());
        signed.reasoning_details = serde_json::from_value(details.clone()).unwrap();
        let mut plain = Message::assistant("answer");
        plain.reasoning = Some("Plain reasoning".into());
        let request = CompletionRequest::new(
            "openrouter:example/model".parse().unwrap(),
            vec![
                Message::user("question"),
                signed,
                Message::tool_result("call_provider", "evidence"),
                plain,
            ],
        );
        let body = serde_json::to_value(build_api_request(&request, None)).unwrap();
        assert_eq!(body["messages"][1]["reasoning_details"], details);
        assert!(body["messages"][1].get("reasoning").is_none());
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_provider");
        assert_eq!(body["messages"][2]["tool_call_id"], "call_provider");
        assert_eq!(body["messages"][3]["reasoning"], "Plain reasoning");
        assert!(body["messages"][0].get("reasoning_details").is_none());
        assert_eq!(
            body["plugins"],
            serde_json::json!([{"id":"context-compression","enabled":false}])
        );
        let (base, _) = build_openai_compat_request(&request, &RequestConfig::default());
        let base = serde_json::to_value(base).unwrap();
        assert!(base["messages"][1].get("reasoning_details").is_none());
        assert!(base["messages"][3].get("reasoning").is_none());
    }

    #[test]
    fn provider_preferences_serialized_in_request() {
        use flashmind_types::model::ReasoningLevel;
        use flashmind_types::{Message, ProviderSort, Quantization, SamplingParams};

        let request = CompletionRequest {
            model: "openrouter:meta-llama/llama-4-maverick".parse().unwrap(),
            messages: vec![Message::user("hello")],
            tools: vec![],
            max_tokens: Some(100),
            reasoning: ReasoningLevel::Off,
            reasoning_summary: None,
            sampling: SamplingParams::default(),
            modalities: vec![],
            audio_config: None,
            image_config: None,
            user: None,
            provider_preferences: Some(ProviderPreferences {
                quantizations: vec![
                    Quantization::Bf16,
                    Quantization::Fp16,
                    Quantization::Unknown,
                ],
                allow_fallbacks: Some(false),
                zdr: Some(true),
                sort: Some(ProviderSort::Throughput),
                ..Default::default()
            }),
            session_id: Some("example-session".parse().unwrap()),
        };

        let defaults = ProviderPreferences {
            zdr: Some(false),
            ..Default::default()
        };
        let api_req = build_api_request(&request, Some(&defaults));
        let json = serde_json::to_value(&api_req).unwrap();
        let provider = &json["provider"];
        assert_eq!(
            provider["quantizations"],
            serde_json::json!(["bf16", "fp16", "unknown"])
        );
        assert_eq!(provider["allow_fallbacks"], serde_json::json!(false));
        assert_eq!(provider["zdr"], serde_json::json!(true));
        assert_eq!(provider["sort"], "throughput");
        assert_eq!(json["session_id"], "example-session");
        assert!(provider.get("order").is_none());
        assert!(provider.get("ignore").is_none());
    }

    #[test]
    fn no_provider_field_when_preferences_absent() {
        use flashmind_types::model::ReasoningLevel;
        use flashmind_types::{Message, SamplingParams};

        let request = CompletionRequest {
            model: "openrouter:meta-llama/llama-4-maverick".parse().unwrap(),
            messages: vec![Message::user("hello")],
            tools: vec![],
            max_tokens: Some(100),
            reasoning: ReasoningLevel::Off,
            reasoning_summary: None,
            sampling: SamplingParams::default(),
            modalities: vec![],
            audio_config: None,
            image_config: None,
            user: None,
            provider_preferences: None,
            session_id: None,
        };

        let api_req = build_api_request(&request, None);
        let json = serde_json::to_value(&api_req).unwrap();
        assert!(json.get("session_id").is_none());
        assert!(json.get("provider").is_none());
        assert!(json.get("include_reasoning").is_none());
        assert_eq!(json["reasoning"], serde_json::json!({ "enabled": false }));

        let mandatory_json =
            serde_json::to_value(build_api_request_with_reasoning_off(&request, None, false))
                .unwrap();
        assert!(mandatory_json.get("reasoning").is_none());
        assert!(is_mandatory_reasoning_error(
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"Reasoning is mandatory for this endpoint and cannot be disabled."}}"#,
        ));
        assert!(!is_mandatory_reasoning_error(
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"invalid model"}}"#,
        ));
        assert!(!is_mandatory_reasoning_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Reasoning is mandatory",
        ));

        let mut with_reasoning = CompletionRequest::new(
            "openrouter:meta-llama/llama-4-maverick".parse().unwrap(),
            vec![Message::user("hello")],
        );
        with_reasoning.reasoning = ReasoningLevel::High;
        let reasoning_json =
            serde_json::to_value(build_api_request(&with_reasoning, None)).unwrap();
        assert_eq!(reasoning_json["include_reasoning"], true);
        assert_eq!(reasoning_json["reasoning"]["effort"], "high");
        let defaults = ProviderPreferences {
            zdr: Some(true),
            ..Default::default()
        };
        let json = serde_json::to_value(build_api_request(&request, Some(&defaults))).unwrap();
        assert_eq!(json["provider"]["zdr"], true);
    }

    #[test]
    fn only_anthropic_models_mark_the_conversation_tail() {
        use flashmind_types::Message;

        let tail_breakpoint = |model: &str| {
            let request =
                CompletionRequest::new(model.parse().unwrap(), vec![Message::user("hello")]);
            let body = serde_json::to_value(build_api_request(&request, None)).unwrap();
            assert!(body.get("cache_control").is_none(), "{model}");
            body["messages"][0]["content"][0]["cache_control"].clone()
        };
        assert_eq!(
            tail_breakpoint("openrouter:anthropic/claude-haiku-5.5"),
            serde_json::json!({ "type": "ephemeral" })
        );
        for model in [
            "openrouter:openai/gpt-6-luna",
            "openrouter:google/gemini-3-pro",
            "openrouter:google/gemini-4-carbon",
            "openrouter:qwen/qwen3-max",
            "openrouter:deepseek/deepseek-v4.1-flash",
        ] {
            assert!(tail_breakpoint(model).is_null(), "{model}");
        }
    }

    /// The JSON body for `model` with a system prompt of `system_chars`
    /// characters and a turn of one tool round.
    fn cached_body(model: &str, system_chars: usize) -> Value {
        use flashmind_types::{Message, ToolCall};

        let mut request = CompletionRequest::new(
            model.parse().unwrap(),
            vec![
                Message::system("s".repeat(system_chars)),
                Message::user("task"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![ToolCall {
                        id: "call_1".into(),
                        name: "read".into(),
                        arguments: serde_json::json!({}),
                    }],
                ),
                Message::tool_result("call_1", "contents"),
            ],
        );
        request.session_id = Some("example-session".parse().unwrap());
        serde_json::to_value(build_api_request(&request, None)).unwrap()
    }

    fn breakpoints(body: &Value) -> Vec<Value> {
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| message["content"][0]["cache_control"].clone())
            .collect()
    }

    #[test]
    fn anthropic_caches_the_system_prompt_the_turn_start_and_the_tail() {
        let body = cached_body("openrouter:anthropic/claude-haiku-5.5", 10);
        let five_minutes = serde_json::json!({ "type": "ephemeral" });
        assert!(body.get("cache_control").is_none());
        assert_eq!(
            breakpoints(&body),
            [
                serde_json::json!({ "type": "ephemeral", "ttl": "1h" }),
                five_minutes.clone(),
                Value::Null,
                five_minutes,
            ]
        );
        assert!(body.get("prompt_cache_key").is_none());
    }

    #[test]
    fn anthropic_tail_rolls_to_the_last_non_empty_tool_result() {
        use flashmind_types::{Message, ToolCall};

        let request = CompletionRequest::new(
            "openrouter:anthropic/claude-opus-5.5".parse().unwrap(),
            vec![
                Message::system("Rules."),
                Message::user("task"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![ToolCall {
                        id: "call_1".into(),
                        name: "read".into(),
                        arguments: serde_json::json!({}),
                    }],
                ),
                Message::tool_result("call_1", "first output"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![ToolCall {
                        id: "call_2".into(),
                        name: "exec".into(),
                        arguments: serde_json::json!({}),
                    }],
                ),
                Message::tool_result("call_2", ""),
            ],
        );
        let body = serde_json::to_value(build_api_request(&request, None)).unwrap();
        let five_minutes = serde_json::json!({ "type": "ephemeral" });
        assert!(body.get("cache_control").is_none());
        assert_eq!(
            breakpoints(&body),
            [
                serde_json::json!({ "type": "ephemeral", "ttl": "1h" }),
                five_minutes.clone(),
                Value::Null,
                five_minutes,
                Value::Null,
                Value::Null,
            ]
        );
    }

    #[test]
    fn older_gemini_caches_only_a_long_system_prompt_for_five_minutes() {
        for model in [
            "openrouter:google/gemini-2.5-pro",
            "openrouter:google/gemini-3-flash",
        ] {
            let body = cached_body(model, 20_000);
            assert!(body.get("cache_control").is_none(), "{model}");
            assert_eq!(
                breakpoints(&body),
                [
                    serde_json::json!({ "type": "ephemeral" }),
                    Value::Null,
                    Value::Null,
                    Value::Null,
                ],
                "{model}"
            );
        }
        let short = cached_body("openrouter:google/gemini-3-flash", 1_000);
        assert_eq!(breakpoints(&short), vec![Value::Null; 4]);
        assert_eq!(short["messages"][0]["content"], "s".repeat(1_000));
    }

    #[test]
    fn gemini_4_is_left_to_implicit_caching() {
        let body = cached_body("openrouter:google/gemini-4-carbon", 20_000);
        assert!(body.get("cache_control").is_none());
        assert_eq!(breakpoints(&body), vec![Value::Null; 4]);
        assert!(body.get("prompt_cache_key").is_none());
        assert_eq!(body["session_id"], "example-session");
    }

    #[test]
    fn gemini_gets_later_notes_as_user_text_so_its_system_instruction_stays_fixed() {
        use flashmind_types::Message;

        let messages = vec![
            Message::system("Rules."),
            Message::user("task"),
            Message::developer("Keep live output visible."),
            Message::system("Later note."),
        ];
        for model in [
            "openrouter:google/gemini-4-carbon",
            "openrouter:google/gemini-3-flash",
        ] {
            let request = CompletionRequest::new(model.parse().unwrap(), messages.clone());
            let body = serde_json::to_value(build_api_request(&request, None)).unwrap();
            let roles: Vec<_> = body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|message| message["role"].as_str().unwrap())
                .collect();
            assert_eq!(roles, ["system", "user", "user", "user"], "{model}");
            assert_eq!(
                body["messages"][2]["content"],
                "<system>\nKeep live output visible.\n</system>"
            );
        }
        let request = CompletionRequest::new(
            "openrouter:deepseek/deepseek-v4.1-flash".parse().unwrap(),
            messages,
        );
        let body = serde_json::to_value(build_api_request(&request, None)).unwrap();
        assert_eq!(body["messages"][2]["role"], "developer");
        assert_eq!(body["messages"][2]["content"], "Keep live output visible.");
    }

    #[test]
    fn qwen_caches_the_system_prompt_with_a_breakpoint() {
        let body = cached_body("openrouter:qwen/qwen3-max", 5_000);
        assert!(body.get("cache_control").is_none());
        assert_eq!(
            breakpoints(&body)[0],
            serde_json::json!({ "type": "ephemeral" })
        );
        assert_eq!(breakpoints(&body)[1..], vec![Value::Null; 3]);
    }

    #[test]
    fn openai_gets_a_cache_key_and_no_breakpoints() {
        let body = cached_body("openrouter:openai/gpt-6-luna", 20_000);
        assert_eq!(body["prompt_cache_key"], "example-session");
        assert!(body.get("cache_control").is_none());
        assert_eq!(breakpoints(&body), vec![Value::Null; 4]);
    }

    #[test]
    fn automatic_providers_get_an_unchanged_prefix() {
        for model in [
            "openrouter:deepseek/deepseek-v4.1-flash",
            "openrouter:x-ai/grok-5",
            "openrouter:moonshotai/kimi-k3",
            "openrouter:z-ai/glm-6",
        ] {
            let body = cached_body(model, 20_000);
            assert!(body.get("cache_control").is_none(), "{model}");
            assert!(body.get("prompt_cache_key").is_none(), "{model}");
            assert_eq!(body["messages"][0]["content"], "s".repeat(20_000));
            assert_eq!(body["messages"][1]["content"], "task");
        }
    }

    #[test]
    fn anthropic_requests_cache_the_system_prompt_and_the_conversation() {
        use flashmind_types::{Message, ToolDefinition};

        let mut request = CompletionRequest::new(
            "openrouter:anthropic/claude-haiku-5.5".parse().unwrap(),
            vec![
                Message::system("You are Beep."),
                Message::developer("Time: Monday 09:00"),
                Message::user("hello"),
            ],
        );
        request.tools = vec![ToolDefinition {
            name: "lookup".into(),
            description: "Look something up.".into(),
            parameters: serde_json::json!({ "type": "object" }),
            deferred: false,
            namespace: None,
        }];
        let json = serde_json::to_value(build_api_request(&request, None)).unwrap();

        assert!(json.get("cache_control").is_none());
        assert_eq!(
            json["messages"][0],
            serde_json::json!({
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": "You are Beep.",
                    "cache_control": { "type": "ephemeral", "ttl": "1h" },
                }],
            })
        );
        assert_eq!(json["messages"][1]["content"], "Time: Monday 09:00");
        assert_eq!(
            json["messages"][2],
            serde_json::json!({
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "hello",
                    "cache_control": { "type": "ephemeral" },
                }],
            })
        );
        assert!(json["tools"][0].get("cache_control").is_none());
    }

    #[test]
    fn the_breakpoint_goes_on_the_last_leading_system_message() {
        use flashmind_types::Message;

        let request = CompletionRequest::new(
            "openrouter:~anthropic/claude-sonnet-latest"
                .parse()
                .unwrap(),
            vec![
                Message::system("Rules."),
                Message::system("More rules."),
                Message::user("hello"),
                Message::system("Later note."),
            ],
        );
        let json = serde_json::to_value(build_api_request(&request, None)).unwrap();
        let marked: Vec<bool> = json["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| message["content"][0].get("cache_control").is_some())
            .collect();
        assert_eq!(marked, [false, true, true, false]);
        assert_eq!(json["messages"][0]["content"], "Rules.");
        assert_eq!(json["messages"][3]["content"], "Later note.");
    }

    #[test]
    fn other_models_and_promptless_requests_get_no_breakpoint() {
        use flashmind_types::Message;

        let request = |model: &str, messages| {
            let request = CompletionRequest::new(model.parse().unwrap(), messages);
            serde_json::to_value(build_api_request(&request, None)).unwrap()
        };
        let openai = request(
            "openrouter:openai/gpt-6-luna",
            vec![Message::system("You are Beep."), Message::user("hello")],
        );
        assert_eq!(openai["messages"][0]["content"], "You are Beep.");

        let promptless = request(
            "openrouter:anthropic/claude-haiku-5.5",
            vec![Message::user("hello")],
        );
        assert!(promptless.get("cache_control").is_none());
        assert_eq!(
            promptless["messages"][0],
            serde_json::json!({
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "hello",
                    "cache_control": { "type": "ephemeral" },
                }],
            })
        );
    }

    /// Serves every connection with the same canned response and forwards each raw request.
    async fn mock_system_one(
        status: &'static str,
        body: &'static str,
    ) -> (String, tokio::sync::mpsc::UnboundedReceiver<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/api/v1/systemone", listener.local_addr().unwrap());
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut data = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let n = stream.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    data.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&data);
                    if let Some(end) = text.find("\r\n\r\n") {
                        let length = text[..end]
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if data.len() >= end + 4 + length {
                            break;
                        }
                    }
                }
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).await.unwrap();
                let _ = tx.send(String::from_utf8(data).unwrap());
            }
        });
        (url, rx)
    }

    fn jev_request() -> JevRequest {
        JevRequest {
            model: JEV_LATEST_MODEL.into(),
            state: serde_json::json!("Customer was charged twice."),
            questions: BTreeMap::from([(
                "needs_reply".into(),
                JevQuestion::Noul {
                    instructions: "Does this need a reply?".into(),
                    criteria: None,
                },
            )]),
        }
    }

    #[tokio::test]
    async fn decide_uses_configured_system_one_url() {
        let body = r#"{"id":"r1","model":"jev-1.13","answers":{"needs_reply":{"p":0.9}},"usage":{"input_tokens":12}}"#;
        let (url, mut requests) = mock_system_one("200 OK", body).await;
        let provider = OpenRouterProvider::new("test-key".into()).with_system_one_url(url);

        let response = provider.decide(jev_request()).await.unwrap();
        let request = requests.recv().await.unwrap();

        assert!(request.starts_with("POST /api/v1/systemone "));
        assert!(
            request
                .to_ascii_lowercase()
                .contains("authorization: bearer test-key")
        );
        assert!(request.contains(r#""model":"jev-latest""#));
        assert_eq!(response.model, "jev-1.13");
        assert_eq!(response.answers["needs_reply"]["p"], 0.9);
        assert_eq!(response.usage.input_tokens, 12);
    }

    #[tokio::test]
    async fn decide_routes_namespaced_models_to_decisions_api() {
        let body = r#"{"model":"cloudflare/clef","answers":{"needs_reply":{"type":"noul","noul":0.9}},"usage":{"input_tokens":12}}"#;
        for model in [
            "cloudflare/clef",
            "liquid/d1",
            "~typesafe/jev-latest",
            "openai/gpt-6-luna-decisions",
        ] {
            let (url, mut requests) = mock_system_one("200 OK", body).await;
            let url = url.replace("/api/v1/systemone", "/api/alpha/decisions");
            let provider = OpenRouterProvider::new("test-key".into()).with_decisions_url(url);
            let mut input = jev_request();
            input.model = model.into();
            let response = provider.decide(input).await.unwrap();
            let request = requests.recv().await.unwrap();
            assert!(request.starts_with("POST /api/alpha/decisions "));
            let (_, payload) = request.split_once("\r\n\r\n").unwrap();
            let payload: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(payload["model"], model);
            assert_eq!(response.answers["needs_reply"]["noul"], 0.9);
        }
    }

    #[tokio::test]
    async fn audio_and_decisions_follow_the_base_url() {
        let reply = |_| (200, "application/json", "{}".to_owned());
        let server = crate::test_server::serve((0..7).map(reply).collect()).await;
        let base = format!("{}/proxy/v1", server.url);
        let provider =
            OpenRouterProvider::new("test-key".into()).with_base_url(base.parse().unwrap());
        let speech = flashmind_types::TtsRequest {
            model: "example/speech".into(),
            input: "Hello".into(),
            voice: "example".into(),
            response_format: flashmind_types::AudioFormat::Mp3,
        };
        let audio = || flashmind_types::SttRequest {
            model: "example/transcribe".into(),
            audio: b"example audio".to_vec(),
            media_type: "audio/mp3".into(),
            language: None,
        };
        let mut namespaced = jev_request();
        namespaced.model = "example/decision".into();

        // The replies are empty, so only the addresses matter.
        let _ = provider.list_voices("example/speech").await;
        let _: Vec<_> = provider.text_to_speech(speech).collect().await;
        let _: Vec<_> = provider.transcribe(audio()).collect().await;
        let _ = provider
            .transcribe_detailed(audio(), TranscriptionOptions::default())
            .await;
        let _ = provider.decide(jev_request()).await;
        let _ = provider.decide(namespaced).await;
        let own_url = format!("{}/own", server.url);
        let provider = OpenRouterProvider::new("test-key".into())
            .with_system_one_url(own_url)
            .with_base_url(base.parse().unwrap());
        let _ = provider.decide(jev_request()).await;

        let paths: Vec<_> = server
            .requests()
            .await
            .iter()
            .map(|request| request.line.split(' ').nth(1).unwrap().to_owned())
            .collect();
        assert_eq!(
            paths,
            [
                "/proxy/v1/audio/voices",
                "/proxy/v1/audio/speech",
                "/proxy/v1/audio/transcriptions",
                "/proxy/v1/audio/transcriptions",
                "/proxy/v1/systemone",
                "/proxy/alpha/decisions",
                "/own",
            ]
        );
    }

    #[tokio::test]
    async fn decide_error_omits_response_body() {
        let body = r#"{"error":{"message":"bad key sk-or-v1-0123456789abcdef"}}"#;
        let (url, _requests) = mock_system_one("401 Unauthorized", body).await;
        let provider = OpenRouterProvider::new("test-key".into()).with_system_one_url(url);

        let error = provider.decide(jev_request()).await.unwrap_err();
        let llm_error = error.downcast_ref::<LlmError>().unwrap();

        assert_eq!(llm_error.kind, LlmErrorKind::Other);
        assert!(llm_error.message.contains("401 Unauthorized"));
        assert!(!format!("{error:#}").contains("sk-or-v1"));
        assert!(!format!("{error:?}").contains("sk-or-v1"));
    }

    #[tokio::test]
    async fn decide_classifies_rate_limit_without_body() {
        let body = r#"{"error":{"message":"slow down test-key"}}"#;
        let (url, _requests) = mock_system_one("429 Too Many Requests", body).await;
        let provider = OpenRouterProvider::new("test-key".into()).with_system_one_url(url);

        let error = provider.decide(jev_request()).await.unwrap_err();
        let llm_error = error.downcast_ref::<LlmError>().unwrap();

        assert_eq!(llm_error.kind, LlmErrorKind::RateLimited);
        assert!(llm_error.message.contains("429 Too Many Requests"));
        assert!(!format!("{error:?}").contains("test-key"));
    }

    #[tokio::test]
    async fn list_models_populates_video_second_and_ignores_input_image_rates() {
        let server = crate::test_server::serve_routes(5, |req| {
            let path = req.line.split_whitespace().nth(1).unwrap_or_default();
            let body = match path {
                "/models" => serde_json::json!({
                    "data": [{
                        "id": "example/vision-chat",
                        "name": "Example Vision Chat",
                        "context_length": 128000,
                        "architecture": {
                            "input_modalities": ["text", "image"],
                            "output_modalities": ["text"]
                        },
                        "pricing": {
                            "prompt": "0.000001",
                            "completion": "0.000004",
                            "image": "0.000002",
                            "image_output": "0.00003"
                        }
                    }]
                }),
                "/images/models" => serde_json::json!({
                    "data": [{
                        "id": "example/image-gen",
                        "name": "Example Image",
                        "created": 1700000000,
                        "supported_parameters": {
                            "input_references": {"type": "range", "min": 0, "max": 4}
                        }
                    }]
                }),
                "/videos/models" => serde_json::json!({
                    "data": [
                        {
                            "id": "example/video-defaulted",
                            "name": "Example Video Defaulted",
                            "supported_resolutions": ["720p", "4K"],
                            "default_resolution": "720p",
                            "generate_audio": true,
                            "pricing_skus": {
                                "duration_seconds_with_audio": "0.40",
                                "duration_seconds_with_audio_4k": "0.60",
                                "duration_seconds_without_audio": "0.20",
                                "duration_seconds_without_audio_4k": "0.40"
                            }
                        },
                        {
                            "id": "example/video-flat",
                            "name": "Example Video Flat",
                            "supported_resolutions": null,
                            "generate_audio": false,
                            "pricing_skus": {
                                "cents_per_second_output": "28",
                                "minimum_cents_per_generation": "56"
                            }
                        },
                        {
                            "id": "example/video-tokens",
                            "name": "Example Video Tokens",
                            "supported_resolutions": ["720p", "1080p"],
                            "generate_audio": true,
                            "pricing_skus": {
                                "video_tokens": "0.000007"
                            }
                        }
                    ]
                }),
                "/models?output_modalities=speech" | "/models?output_modalities=transcription" => {
                    serde_json::json!({"data": []})
                }
                other => panic!("unexpected OpenRouter catalog request: {other}"),
            };
            (200, body.to_string())
        })
        .await;

        let provider = OpenRouterProvider::new("example-key".into())
            .with_base_url(server.url.parse().unwrap());
        let models = provider.list_models().await.unwrap();
        let requests = server.requests().await;
        assert_eq!(requests.len(), 5, "no per-model N+1 endpoint calls");

        let by_id = |id: &str| models.iter().find(|m| m.id == id).unwrap();
        let chat = by_id("example/vision-chat");
        assert_eq!(chat.pricing.prompt, Some("0.000001".parse().unwrap()));
        assert_eq!(chat.pricing.image, None);

        let image = by_id("example/image-gen");
        assert!(image.capabilities.image_generation && image.image.editing);
        assert_eq!(image.pricing.image, None);

        assert_eq!(
            by_id("example/video-defaulted").pricing.video_second,
            Some("0.4".parse().unwrap())
        );
        assert_eq!(
            by_id("example/video-flat").pricing.video_second,
            Some("0.28".parse().unwrap())
        );
        assert_eq!(by_id("example/video-tokens").pricing.video_second, None);
    }

    #[tokio::test]
    async fn image_model_pricing_fetches_per_model_endpoints_and_maps_units() {
        let body = serde_json::json!({
            "id": "example/image-pro",
            "endpoints": [{
                "provider_name": "Example",
                "provider_slug": "example",
                "provider_tag": "example",
                "input_image_role": "edit",
                "supported_parameters": {},
                "supports_streaming": false,
                "pricing": [
                    {"billable": "input_image", "unit": "image", "cost_usd": 0.008},
                    {"billable": "output_image", "unit": "image", "cost_usd": 0.13},
                    {"billable": "output_image", "unit": "image", "cost_usd": 0.15, "variant": "2k"},
                    {"billable": "output_image", "unit": "request", "cost_usd": 0.02, "variant": "thinking_surcharge"}
                ]
            }]
        })
        .to_string();
        let server = serve_one(200, "application/json", body).await;
        let provider = OpenRouterProvider::new("example-key".into())
            .with_base_url(server.url.parse().unwrap());

        let pricing = provider
            .image_model_pricing("openrouter:example/image-pro")
            .await
            .unwrap();
        let req = server.request().await;
        assert!(
            req.line
                .starts_with("GET /images/models/example/image-pro/endpoints HTTP/1.1"),
            "{}",
            req.line
        );
        assert!(req.headers.contains("authorization: bearer example-key"));
        assert_eq!(pricing.image, Some("0.13".parse().unwrap()));
        assert_eq!(pricing.image_unit, ImagePriceUnit::Image);

        let parse = |lines: Value| -> ModelPricing {
            let endpoints: Vec<ImageModelEndpoint> = serde_json::from_value(serde_json::json!([{
                "pricing": lines
            }]))
            .unwrap();
            image_endpoint_pricing(&endpoints)
        };

        let mp = parse(serde_json::json!([
            {"billable": "output_image", "unit": "megapixel", "cost_usd": 0.03}
        ]));
        assert_eq!(mp.image, Some("0.03".parse().unwrap()));
        assert_eq!(mp.image_unit, ImagePriceUnit::Megapixel);

        let uniform_variants = parse(serde_json::json!([
            {"billable": "output_image", "unit": "image", "cost_usd": 0.0184, "variant": "1k"},
            {"billable": "output_image", "unit": "image", "cost_usd": 0.0184, "variant": "2k"}
        ]));
        assert_eq!(uniform_variants.image, Some("0.0184".parse().unwrap()));
        assert_eq!(uniform_variants.image_unit, ImagePriceUnit::Image);

        for unknown in [
            serde_json::json!([{"billable": "output_image", "unit": "token", "cost_usd": 0.00003}]),
            serde_json::json!([
                {"billable": "output_image", "unit": "image", "cost_usd": 0.014},
                {"billable": "output_image", "unit": "megapixel", "cost_usd": 0.001}
            ]),
            serde_json::json!([
                {"billable": "output_image", "unit": "image", "cost_usd": 0.01125, "variant": "low_1k"},
                {"billable": "output_image", "unit": "image", "cost_usd": 0.0225, "variant": "high_1k"}
            ]),
        ] {
            assert_eq!(parse(unknown).image, None);
        }
    }
}
