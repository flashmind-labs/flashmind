//! OpenRouter LLM provider implementation.
//!
//! Routes requests to various LLM backends (OpenAI, Anthropic, Google, etc.) via a unified API.
//! Supports SSE streaming, tool calling, reasoning tokens, TTS, and auto-discovery of model
//! capabilities from the `/api/v1/models` endpoint.
//!
//! See <https://openrouter.ai/docs/api-reference> for the API reference.

mod cache;
mod credits;
mod native;
mod transcription;

pub use transcription::{TimestampGranularity, TranscriptionOptions, TranscriptionResponse};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Context;
use async_stream::stream;
use async_trait::async_trait;
use chrono::DateTime;
use reqwest::{Client, RequestBuilder, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;
use uuid::Uuid;

use crate::http::{
    http_client_builder, send_stream_with_retry, send_with_retry, streaming_http_client,
    stt_stream, tts_stream, wait_for_rate_limit,
};
use crate::request_builder::{OpenAiCompatRequest, RequestConfig, build_openai_compat_request};
use crate::sse::{completion_request_error, stream_timeouts_for_model, tracked_sse_stream};
use crate::video_progress::JobProgress;
use crate::wire_types::{ApiCacheControl, ApiImageUrl};
use crate::{ContextWindowCache, oss_capabilities};
use cache::CacheScheme;
use flashmind_types::llm::ImageModelCapabilities;
use flashmind_types::model::Provider;
use flashmind_types::{
    CompletionRequest, CompletionStream, CreditBalance, FinishReason, ImageEditRequest,
    ImageGenRequest, ImageOutputFormat, LlmError, LlmErrorKind, LlmProvider, Model,
    ModelCapabilities, ModelCategory, ModelInfo, ModelPricing, ProviderPreferences, ProviderSort,
    Quantization, SessionId, StreamEvent,
};
use metrics;
use ratelimit::Ratelimiter;

// Leave room inside the shared catalog deadline to return successful categories.
const CATALOG_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const OPENROUTER_DECISIONS_URL: &str = "https://openrouter.ai/api/alpha/decisions";
const OPENROUTER_SYSTEM_ONE_URL: &str = "https://openrouter.ai/api/v1/systemone";

/// Recovers the invoice when the stream did not carry a charge.
async fn generation_usage(
    request: RequestBuilder,
    id: &str,
) -> anyhow::Result<flashmind_types::TokenUsage> {
    #[derive(Deserialize)]
    struct Response {
        data: Generation,
    }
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
        .json::<Response>()
        .await?
        .data;
    Ok(flashmind_types::TokenUsage {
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
        ..Default::default()
    })
}

/// OpenRouter's alias for the newest Jev release.
pub const JEV_LATEST_MODEL: &str = "jev-latest";

/// Default rate limit for OpenRouter (requests per minute).
const DEFAULT_RPM: u32 = 60;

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
    /// Cached per-model capabilities from /api/v1/models.
    model_caps: Arc<Mutex<HashMap<String, ModelCapabilities>>>,
    /// Models whose OpenRouter endpoint rejects `reasoning: { enabled: false }`.
    mandatory_reasoning: Arc<Mutex<HashSet<String>>>,
    /// Whether we've fetched model data yet.
    models_fetched: Arc<AtomicBool>,
    /// Request rate limiter.
    rate_limiter: Arc<Ratelimiter>,
    /// App attribution headers for OpenRouter rankings.
    app: AppAttribution,
    /// Endpoint used by [`OpenRouterProvider::decide`].
    system_one_url: String,
    decisions_url: String,
    provider_preferences: Option<ProviderPreferences>,
    model_quantizations: BTreeMap<String, Vec<Quantization>>,
    model_routing: HashMap<Model, RoutingOverride>,
    stream_start_timeout: Option<Duration>,
    stream_idle_timeout: Option<Duration>,
    extra_args: serde_json::Map<String, serde_json::Value>,
    /// Base of the native Messages and Responses endpoints.
    native_base_url: String,
}

const DEFAULT_APP_URL: &str = "https://github.com/flashmind-labs/flashmind";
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

/// App attribution sent with OpenRouter requests for its rankings.
#[derive(Clone, Default)]
struct AppAttribution {
    /// Sent via the `X-OpenRouter-Title` header.
    name: Option<String>,
    /// Sent via the `HTTP-Referer` header.
    url: Option<String>,
    /// Comma-separated categories sent via the `X-OpenRouter-Categories` header.
    categories: Option<String>,
}

impl AppAttribution {
    fn apply(&self, req: RequestBuilder) -> RequestBuilder {
        let req = req
            .header(
                "HTTP-Referer",
                self.url.as_deref().unwrap_or(DEFAULT_APP_URL),
            )
            .header(
                "X-OpenRouter-Title",
                self.name.as_deref().unwrap_or(DEFAULT_APP_NAME),
            );
        match &self.categories {
            Some(categories) => req.header("X-OpenRouter-Categories", categories.as_str()),
            None => req,
        }
    }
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
            model_caps: Arc::new(Mutex::new(HashMap::new())),
            mandatory_reasoning: Arc::new(Mutex::new(HashSet::new())),
            models_fetched: Arc::new(AtomicBool::new(false)),
            rate_limiter: crate::http::create_rate_limiter(rpm),
            app: AppAttribution::default(),
            system_one_url: OPENROUTER_SYSTEM_ONE_URL.into(),
            decisions_url: OPENROUTER_DECISIONS_URL.into(),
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

    /// Set the app name sent via the `X-Title` header for OpenRouter rankings.
    pub fn with_app_name(mut self, name: String) -> Self {
        self.app.name = Some(name);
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

    /// Set the app URL sent via the `HTTP-Referer` header for OpenRouter rankings.
    pub fn with_app_url(mut self, url: String) -> Self {
        self.app.url = Some(url);
        self
    }

    /// Set comma-separated categories sent via the `X-OpenRouter-Categories` header.
    pub fn with_app_categories(mut self, categories: String) -> Self {
        self.app.categories = Some(categories);
        self
    }

    /// Override the OpenRouter `/api/v1` base URL used for model, chat and credit requests.
    pub fn with_base_url(mut self, url: Url) -> Self {
        self.native_base_url = url.as_str().trim_end_matches('/').to_owned();
        self
    }

    fn api_url(&self) -> String {
        format!("{}/chat/completions", self.native_base_url)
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

    fn generation_url(&self) -> String {
        format!("{}/generation", self.native_base_url)
    }

    fn credits_base_url(&self) -> String {
        format!("{}/", self.native_base_url)
    }

    /// Override the System One endpoint used by [`decide`](Self::decide).
    ///
    /// Defaults to OpenRouter's `/api/v1/systemone`. Useful for tests and proxies.
    pub fn with_system_one_url(mut self, url: String) -> Self {
        self.system_one_url = url;
        self
    }

    /// Override the Decisions endpoint used for namespaced decision model IDs.
    pub fn with_decisions_url(mut self, url: String) -> Self {
        self.decisions_url = url;
        self
    }

    /// Submit typed questions to an OpenRouter decision model.
    ///
    /// Bare Jev IDs retain the SDK-compatible `/api/v1/systemone` path.
    /// Namespaced IDs use `/api/alpha/decisions`, which supports all makers.
    pub async fn decide(&self, request: JevRequest) -> anyhow::Result<JevResponse> {
        wait_for_rate_limit(&self.rate_limiter).await;

        let endpoint = if request.model.starts_with("jev-") {
            &self.system_one_url
        } else {
            &self.decisions_url
        };
        let response = send_with_retry(|| {
            self.app.apply(
                self.client
                    .post(endpoint)
                    .header("Authorization", format!("Bearer {}", self.api_key))
                    .json(&request),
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

/// Entry from OpenRouter /api/v1/models response.
#[derive(Deserialize)]
struct ModelsResponse {
    data: Vec<ModelEntry>,
}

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
    image: Option<String>,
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
struct ModelEndpointsResponse {
    data: ModelEndpointsData,
}

#[derive(Deserialize)]
struct ModelEndpointsData {
    #[serde(default)]
    endpoints: Vec<ModelEndpoint>,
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
    let client = reqwest::Client::new();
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
    let parsed: ModelEndpointsResponse = resp.json().await.with_context(|| {
        format!("failed to parse OpenRouter endpoints response for {author}/{slug}")
    })?;
    Ok(parsed.data.endpoints)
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

    /// Fetch all model entries from the OpenRouter models API.
    async fn fetch_model_entries(&self) -> Option<Vec<ModelEntry>> {
        let resp = match self
            .client
            .get(self.models_url())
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

        match resp.json::<ModelsResponse>().await {
            Ok(m) => Some(m.data),
            Err(e) => {
                tracing::warn!("Failed to parse OpenRouter models response: {}", e);
                None
            }
        }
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

    /// Fetch model capabilities from the OpenRouter models API.
    /// Returns a map of model ID to capabilities. On error, returns empty map.
    async fn fetch_model_capabilities(&self) -> HashMap<String, ModelCapabilities> {
        let Some(entries) = self.fetch_model_entries().await else {
            return HashMap::new();
        };

        let mut caps = HashMap::new();
        for entry in &entries {
            caps.insert(entry.id.clone(), Self::entry_capabilities(entry));

            if let Some(ctx_len) = entry.context_length {
                self.ctx_cache.set(&entry.id, ctx_len);
            }
        }

        caps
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

        let models: ModelsResponse = resp.json().await.ok()?;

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

        // Lazy-fetch on first call
        if !self.models_fetched.load(Ordering::Relaxed) {
            let caps = self.fetch_model_capabilities().await;
            let mut cache = self.model_caps.lock().expect("model capabilities lock");
            *cache = caps;
            self.models_fetched.store(true, Ordering::Relaxed);
        }

        let cache = self.model_caps.lock().expect("model capabilities lock");

        cache
            .get(lookup_name)
            .copied()
            .or_else(|| oss_capabilities::get_oss_capabilities(lookup_name))
            .unwrap_or(ModelCapabilities {
                tool_calling: true,
                images: false,
                documents: false,
                video: false,
                audio: false,
                reasoning: false,
                ..Default::default()
            })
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

        let mut models: Vec<ModelInfo> = entries
            .iter()
            .map(|entry| {
                let capabilities = Self::entry_capabilities(entry);
                let categories = Self::entry_categories(entry, &capabilities);
                let pricing = entry
                    .pricing
                    .as_ref()
                    .map(|p| ModelPricing {
                        prompt: p.prompt.as_deref().and_then(|s| s.parse().ok()),
                        completion: p.completion.as_deref().and_then(|s| s.parse().ok()),
                        image: p.image.as_deref().and_then(|s| s.parse().ok()),
                        cache_read: p.input_cache_read.as_deref().and_then(|s| s.parse().ok()),
                        cache_write: p.input_cache_write.as_deref().and_then(|s| s.parse().ok()),
                        reference: None,
                    })
                    .unwrap_or_default();
                let max_completion_tokens = entry
                    .top_provider
                    .as_ref()
                    .and_then(|tp| tp.max_completion_tokens);

                ModelInfo {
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

        if let Ok(image_models) = image_models {
            for m in image_models {
                let image = m.capabilities();
                if let Some(existing) = models.iter_mut().find(|model| model.id == m.id) {
                    existing.image = image;
                    existing.capabilities.image_generation = true;
                    if !existing
                        .categories
                        .contains(&ModelCategory::ImageGeneration)
                    {
                        existing.categories.push(ModelCategory::ImageGeneration);
                    }
                    if existing.image.editing
                        && !existing.categories.contains(&ModelCategory::ImageEditing)
                    {
                        existing.categories.push(ModelCategory::ImageEditing);
                    }
                } else {
                    let mut categories = vec![ModelCategory::ImageGeneration];
                    if image.editing {
                        categories.push(ModelCategory::ImageEditing);
                    }
                    models.push(ModelInfo {
                        image,
                        id: m.id,
                        name: m.name,
                        created_at: m
                            .created
                            .and_then(|created| DateTime::from_timestamp(created, 0)),
                        context_length: None,
                        max_completion_tokens: None,
                        capabilities: ModelCapabilities {
                            image_generation: true,
                            ..Default::default()
                        },
                        categories,
                        pricing: ModelPricing::default(),
                    });
                }
            }
        }

        if let Ok(video_models) = video_models {
            for m in video_models {
                let image_to_video = m.supports_image_to_video();
                if let Some(existing) = models.iter_mut().find(|model| model.id == m.id) {
                    existing.capabilities.video_generation = true;
                    if !existing
                        .categories
                        .contains(&ModelCategory::VideoGeneration)
                    {
                        existing.categories.push(ModelCategory::VideoGeneration);
                    }
                    if image_to_video && !existing.categories.contains(&ModelCategory::ImageToVideo)
                    {
                        existing.categories.push(ModelCategory::ImageToVideo);
                    }
                } else {
                    let mut categories = vec![ModelCategory::VideoGeneration];
                    if image_to_video {
                        categories.push(ModelCategory::ImageToVideo);
                    }
                    models.push(ModelInfo {
                        image: Default::default(),
                        id: m.id,
                        name: m.name,
                        created_at: m
                            .created
                            .and_then(|created| DateTime::from_timestamp(created, 0)),
                        context_length: None,
                        max_completion_tokens: None,
                        capabilities: ModelCapabilities {
                            video_generation: true,
                            ..Default::default()
                        },
                        categories,
                        pricing: ModelPricing::default(),
                    });
                }
            }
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

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        match native::NativeApi::for_completion(&request) {
            Ok(Some(api)) => return self.complete_natively(api, request),
            Ok(None) => {}
            Err(error) => return Box::pin(futures_util::stream::once(async { Err(error) })),
        }
        let provider_preferences = model_routing_preferences(
            self.provider_preferences.as_ref(),
            &self.model_quantizations,
            &self.model_routing,
            &request.model,
        );
        let client = streaming_http_client();
        let (stream_start_timeout, stream_idle_timeout) = self.stream_timeouts(&request.model);
        let api_key = self.api_key.clone();
        let rate_limiter = self.rate_limiter.clone();
        let provider_str = self.provider().to_string();
        let app = self.app.clone();
        let extra_args = self.extra_args.clone();
        let api_url = self.api_url();
        let generation_url = self.generation_url();
        let mandatory_reasoning = Arc::clone(&self.mandatory_reasoning);

        Box::pin(stream! {
            let start = std::time::Instant::now();
            let request_id = format!("{:08x}", Uuid::new_v4().as_fields().0);
            tracing::debug!(
                model = %request.model,
                messages = request.messages.len(),
                tools = request.tools.len(),
                request_id = %request_id,
                "Sending completion request"
            );

            let model_name = request.model.name().to_owned();
            let disable_reasoning = !mandatory_reasoning
                .lock()
                .map(|set| set.contains(&model_name))
                .unwrap_or(false);
            let sent_reasoning_disabled = !request.reasoning.is_on()
                && !request.modalities.contains(&flashmind_types::Modality::Image)
                && disable_reasoning;

            let mut api_request = match serde_json::to_value(build_api_request_with_reasoning_off(
                &request,
                provider_preferences.as_ref(),
                disable_reasoning,
            ))
                .map_err(anyhow::Error::from)
                .and_then(|body| crate::http::add_extra_args(body, &extra_args)) {
                Ok(body) => body,
                Err(error) => { yield Err(error); return; }
            };

            // Wait for rate limiter before sending
            wait_for_rate_limit(&rate_limiter).await;

            // Use shared retry logic for 429 handling
            let mut response = match send_stream_with_retry(|| {
                app.apply(
                    client
                        .post(&api_url)
                        .header("Authorization", format!("Bearer {}", api_key))
                        .json(&api_request),
                )
            })
            .await
            {
                Ok(r) => r,
                Err(e) => {
                    metrics::counter!("llm.requests.errors").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                    yield Err(completion_request_error(&provider_str, e));
                    return;
                }
            };

            // Check for non-success status; retry once without `reasoning: { enabled: false }`
            // when an endpoint enforces mandatory reasoning.
            if !response.status().is_success() {
                let status = response.status();
                let text = match tokio::time::timeout(stream_idle_timeout, response.text()).await {
                    Ok(result) => result.unwrap_or_default(),
                    Err(_) => {
                        yield Err(LlmError::new(LlmErrorKind::StreamError, "LLM error response body timed out").into());
                        return;
                    }
                };
                if sent_reasoning_disabled && is_mandatory_reasoning_error(status, &text) {
                    tracing::debug!(
                        model = %request.model,
                        request_id = %request_id,
                        "Endpoint requires mandatory reasoning; retrying without reasoning disable"
                    );
                    if let Ok(mut set) = mandatory_reasoning.lock() {
                        set.insert(model_name);
                    }
                    if let Some(obj) = api_request.as_object_mut() {
                        obj.remove("reasoning");
                    }
                    wait_for_rate_limit(&rate_limiter).await;
                    response = match send_stream_with_retry(|| {
                        app.apply(
                            client
                                .post(&api_url)
                                .header("Authorization", format!("Bearer {}", api_key))
                                .json(&api_request),
                        )
                    })
                    .await
                    {
                        Ok(r) => r,
                        Err(e) => {
                            metrics::counter!("llm.requests.errors").increment(1);
                            metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                            yield Err(completion_request_error(&provider_str, e));
                            return;
                        }
                    };
                } else {
                    tracing::debug!(
                        status = status.as_u16(),
                        request_id = %request_id,
                        response_bytes = text.len(),
                        messages = request.messages.len(),
                        tools = request.tools.len(),
                        "Completion request failed"
                    );
                    let reason = status.canonical_reason().unwrap_or("Unknown");
                    let msg = format!(
                        "{} error: API error {} {}: {}",
                        provider_str,
                        status.as_u16(),
                        reason,
                        text,
                    );
                    yield Err(LlmError::classify(msg).into());
                    metrics::counter!("llm.requests.errors").increment(1);
                    metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                    return;
                }
            }

            if !response.status().is_success() {
                let status = response.status();
                let text = match tokio::time::timeout(stream_idle_timeout, response.text()).await {
                    Ok(result) => result.unwrap_or_default(),
                    Err(_) => {
                        yield Err(LlmError::new(LlmErrorKind::StreamError, "LLM error response body timed out").into());
                        return;
                    }
                };
                tracing::debug!(
                    status = status.as_u16(),
                    request_id = %request_id,
                    response_bytes = text.len(),
                    messages = request.messages.len(),
                    tools = request.tools.len(),
                    "Completion request failed"
                );
                let reason = status.canonical_reason().unwrap_or("Unknown");
                let msg = format!(
                    "{} error: API error {} {}: {}",
                    provider_str,
                    status.as_u16(),
                    reason,
                    text,
                );
                yield Err(LlmError::classify(msg).into());
                metrics::counter!("llm.requests.errors").increment(1);
                metrics::histogram!("llm.request.duration_seconds").record(start.elapsed().as_secs_f64());
                return;
            }

            let mut generation = None;
            let mut reported = None;
            let mut terminal = None;
            for await event in tracked_sse_stream(response, &mut generation, stream_start_timeout, stream_idle_timeout) {
                match event {
                    Ok(StreamEvent::Usage(usage)) => reported = Some(usage),
                    Ok(StreamEvent::Finished(_)) | Err(_) => {
                        terminal = Some(event);
                        break;
                    }
                    other => yield other,
                }
            }
            // An interrupted stream can be billed before its final usage chunk arrives.
            if reported.as_ref().is_none_or(|usage| usage.billed_usd.is_none())
                && let Some(id) = generation.as_deref()
                && let Ok(usage) =
                    generation_usage(client.get(&generation_url).bearer_auth(&api_key), id).await
            {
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
        })
    }

    async fn list_voices(&self, _model: &str) -> Option<Vec<flashmind_types::Voice>> {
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

        let resp = self
            .client
            .get("https://openrouter.ai/api/v1/audio/voices")
            .bearer_auth(&self.api_key)
            .send()
            .await
            .ok()?;

        if !resp.status().is_success() {
            return None;
        }

        let parsed: VoicesResponse = resp.json().await.ok()?;
        Some(
            parsed
                .voices
                .into_iter()
                .map(|v| flashmind_types::Voice {
                    name: v.name.unwrap_or_else(|| v.id.clone()),
                    id: v.id,
                })
                .collect(),
        )
    }

    fn text_to_speech(&self, request: flashmind_types::TtsRequest) -> CompletionStream {
        let req = self
            .client
            .post("https://openrouter.ai/api/v1/audio/speech")
            .bearer_auth(&self.api_key);
        tts_stream(req, request, self.extra_args.clone())
    }

    fn transcribe(&self, request: flashmind_types::SttRequest) -> CompletionStream {
        let req = self
            .client
            .post("https://openrouter.ai/api/v1/audio/transcriptions")
            .bearer_auth(&self.api_key);
        stt_stream(req, request)
    }

    fn edit_image(&self, request: ImageEditRequest) -> CompletionStream {
        if request.mask.is_some() {
            return Box::pin(futures_util::stream::once(async {
                Err(anyhow::anyhow!(
                    "OpenRouter image editing does not support --mask"
                ))
            }));
        }
        self.generate_image(ImageGenRequest {
            model: request.model,
            prompt: request.prompt,
            size: request.resolution,
            aspect_ratio: request.aspect_ratio,
            quality: request.quality,
            style: None,
            n: None,
            input_references: request.images,
            output_format: request.output_format,
        })
    }

    fn generate_image(&self, request: flashmind_types::ImageGenRequest) -> CompletionStream {
        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let rate_limiter = self.rate_limiter.clone();
        let app = self.app.clone();
        let images_url = self.images_url();
        let extra_args = self.extra_args.clone();

        Box::pin(async_stream::stream! {
            #[derive(Serialize)]
            struct ApiImageGenRequest {
                model: String,
                prompt: String,
                #[serde(skip_serializing_if = "Option::is_none")]
                size: Option<String>,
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
                output_format: Option<ImageOutputFormat>,
            }

            let api_request = ApiImageGenRequest {
                model: request.model,
                prompt: request.prompt,
                size: request.size,
                aspect_ratio: request.aspect_ratio,
                quality: request.quality,
                style: request.style,
                n: request.n,
                input_references: request.input_references.into_iter().map(|url| ApiInputReference::ImageUrl { image_url: ApiImageUrl { url } }).collect(),
                output_format: request.output_format,
            };

            let api_request = match serde_json::to_value(api_request).map_err(anyhow::Error::from)
                .and_then(|body| crate::http::add_extra_args(body, &extra_args)) {
                Ok(body) => body,
                Err(error) => { yield Err(error); return; }
            };
            let req = app
                .apply(client.post(&images_url).json(&api_request))
                .bearer_auth(&api_key);

            wait_for_rate_limit(&rate_limiter).await;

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
                media_type: Option<String>,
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
                    media_type: img.media_type.unwrap_or_else(|| request.output_format.unwrap_or(ImageOutputFormat::Png).media_type().into()),
                    data: bytes,
                });
            }
            yield Ok(StreamEvent::Finished(FinishReason::Stop));
        })
    }

    fn generate_video(&self, request: flashmind_types::VideoGenRequest) -> CompletionStream {
        self.generate_video_impl(request)
    }
}

// ============================================================================
// Video Generation — wire types for the OpenRouter videos API
// ============================================================================

#[derive(Serialize)]
struct ApiVideoGenRequest {
    model: String,
    #[serde(rename = "prompt")]
    description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generate_audio: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    frame_images: Vec<ApiFrameImage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    input_references: Vec<ApiInputReference>,
}

#[derive(Serialize)]
struct ApiFrameImage {
    #[serde(rename = "type")]
    content_type: String,
    image_url: ApiImageUrl,
    frame_type: String,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ApiInputReference {
    ImageUrl { image_url: ApiImageUrl },
    VideoUrl { video_url: ApiImageUrl },
}

impl From<flashmind_types::VideoGenRequest> for ApiVideoGenRequest {
    fn from(r: flashmind_types::VideoGenRequest) -> Self {
        Self {
            model: r.model,
            description: r.description,
            resolution: r.resolution,
            aspect_ratio: r.aspect_ratio,
            duration: r.duration,
            generate_audio: r.generate_audio,
            frame_images: r
                .frame_images
                .into_iter()
                .map(|f| ApiFrameImage {
                    content_type: "image_url".into(),
                    image_url: ApiImageUrl { url: f.url },
                    frame_type: f.frame_type,
                })
                .collect(),
            input_references: r
                .input_references
                .into_iter()
                .map(|url| ApiInputReference::ImageUrl {
                    image_url: ApiImageUrl { url },
                })
                .chain(
                    r.video_references
                        .into_iter()
                        .map(|url| ApiInputReference::VideoUrl {
                            video_url: ApiImageUrl { url },
                        }),
                )
                .collect(),
        }
    }
}

const OPENROUTER_VIDEOS_URL: &str = "https://openrouter.ai/api/v1/videos";

fn video_download_request(
    client: &Client,
    api_key: &str,
    job_id: &str,
    unsigned_url: Option<&str>,
) -> anyhow::Result<RequestBuilder> {
    if let Some(raw) = unsigned_url {
        let url = Url::parse(raw).map_err(|_| anyhow::anyhow!("invalid video download URL"))?;
        anyhow::ensure!(url.scheme() == "https", "video download URL must use HTTPS");
        Ok(client.get(url))
    } else {
        let mut url = Url::parse(OPENROUTER_VIDEOS_URL)?;
        url.path_segments_mut()
            .map_err(|_| anyhow::anyhow!("invalid video API URL"))?
            .push(job_id)
            .push("content");
        Ok(client.get(url).bearer_auth(api_key))
    }
}

impl OpenRouterProvider {
    fn generate_video_impl(&self, request: flashmind_types::VideoGenRequest) -> CompletionStream {
        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let body = ApiVideoGenRequest::from(request);
        let extra_args = self.extra_args.clone();

        Box::pin(stream! {
            let body = match serde_json::to_value(body).map_err(anyhow::Error::from)
                .and_then(|body| crate::http::add_extra_args(body, &extra_args)) {
                Ok(body) => body,
                Err(error) => { yield Err(error); return; }
            };

            yield Ok(StreamEvent::ContentDelta("Submitting video generation job...\n".into()));

            let resp = match client
                .post(OPENROUTER_VIDEOS_URL)
                .bearer_auth(&api_key)
                .json(&body)
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    yield Err(anyhow::anyhow!("Video generation request failed: {e}"));
                    return;
                }
            };

            if !resp.status().is_success() {
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                yield Err(anyhow::anyhow!("Video generation API error ({status}): {text}"));
                return;
            }

            #[derive(Deserialize)]
            struct SubmitResponse {
                id: Option<String>,
                error: Option<serde_json::Value>,
            }

            let text = resp.text().await.unwrap_or_default();
            tracing::debug!("Received video submission response");
            let job: SubmitResponse = match serde_json::from_str(&text) {
                Ok(j) => j,
                Err(e) => {
                    yield Err(anyhow::anyhow!("Failed to parse video job response: {e}\nBody: {text}"));
                    return;
                }
            };

            if let Some(err) = job.error {
                let msg = err.get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or("unknown error");
                yield Err(anyhow::anyhow!("Video generation API error: {msg}"));
                return;
            }

            let job_id = match job.id {
                Some(id) => id,
                None => {
                    yield Err(anyhow::anyhow!("Video generation response missing job ID. Body: {text}"));
                    return;
                }
            };

            yield Ok(StreamEvent::ContentDelta(format!("Video job submitted: {}\n", job_id)));

            let poll_interval = Duration::from_secs(5);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(600);
            let mut progress = JobProgress::new();

            loop {
                tokio::time::sleep(poll_interval).await;

                if tokio::time::Instant::now() > deadline {
                    yield Err(anyhow::anyhow!("Video generation timed out after 10 minutes"));
                    return;
                }

                let poll_url = format!("{}/{}", OPENROUTER_VIDEOS_URL, job_id);
                let poll_resp = match client
                    .get(&poll_url)
                    .bearer_auth(&api_key)
                    .send()
                    .await
                {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::warn!("Video poll failed: {e}");
                        continue;
                    }
                };

                if !poll_resp.status().is_success() {
                    tracing::warn!("Video poll returned status {}", poll_resp.status());
                    continue;
                }

                let poll_body = match poll_resp.text().await {
                    Ok(t) => t,
                    Err(e) => {
                        tracing::warn!("Failed to read poll response: {e}");
                        continue;
                    }
                };

                tracing::debug!("Received video status");

                #[derive(Deserialize)]
                struct PollResponse {
                    id: String,
                    status: String,
                    #[serde(default)]
                    unsigned_urls: Vec<String>,
                    #[serde(default)]
                    error: Option<String>,
                }

                let poll: PollResponse = match serde_json::from_str(&poll_body) {
                    Ok(p) => p,
                    Err(e) => {
                        tracing::warn!("Failed to parse poll response: {e}");
                        continue;
                    }
                };

                match poll.status.as_str() {
                    "completed" => {
                        let request = match video_download_request(&client, &api_key, &poll.id, poll.unsigned_urls.first().map(String::as_str)) {
                            Ok(request) => request,
                            Err(error) => { yield Err(error); return; }
                        };
                        yield Ok(StreamEvent::ContentDelta("Downloading video...\n".to_string()));

                        match request.send().await {
                            Ok(dl) if dl.status().is_success() => {
                                let media_type = dl
                                    .headers()
                                    .get("content-type")
                                    .and_then(|v| v.to_str().ok())
                                    .unwrap_or("video/mp4")
                                    .to_string();
                                let ext = media_type.split('/').next_back().unwrap_or("mp4");
                                match dl.bytes().await {
                                    Ok(bytes) => {
                                        yield Ok(StreamEvent::FileAttachment {
                                            filename: format!("generated_video.{ext}"),
                                            media_type,
                                            data: bytes.to_vec(),
                                        });
                                    }
                                    Err(e) => {
                                        yield Err(anyhow::anyhow!("Failed to download video: {}", e.without_url()));
                                    }
                                }
                            }
                            Ok(dl) => {
                                yield Err(anyhow::anyhow!("Video download failed: {}", dl.status()));
                            }
                            Err(e) => {
                                yield Err(anyhow::anyhow!("Video download failed: {}", e.without_url()));
                            }
                        }
                        break;
                    }
                    "failed" => {
                        let err = poll.error.unwrap_or_else(|| "Unknown error".into());
                        yield Err(anyhow::anyhow!("Video generation failed: {err}"));
                        return;
                    }
                    _ => {
                        if let Some(line) = progress.line(&poll.status) {
                            yield Ok(StreamEvent::ContentDelta(format!("{line}\n")));
                        }
                    }
                }
            }

            yield Ok(StreamEvent::Finished(FinishReason::Stop));
        })
    }

    /// Fetch the list of video generation models from OpenRouter.
    pub async fn list_video_models(&self) -> anyhow::Result<Vec<VideoModelInfo>> {
        let url = format!("{}/models", self.videos_url());
        let resp = self
            .client
            .get(&url)
            .bearer_auth(&self.api_key)
            .timeout(CATALOG_REQUEST_TIMEOUT)
            .send()
            .await?;

        if !resp.status().is_success() {
            anyhow::bail!("Video models API error: {}", resp.status());
        }

        #[derive(Deserialize)]
        struct ModelsResp {
            data: Vec<VideoModelInfo>,
        }

        let parsed: ModelsResp = resp.json().await?;
        Ok(parsed.data)
    }

    /// Fetch the list of image generation models from OpenRouter.
    pub async fn list_image_models(&self) -> anyhow::Result<Vec<ImageModelInfo>> {
        let resp = self
            .client
            .get(format!("{}/models", self.images_url()))
            .bearer_auth(&self.api_key)
            .timeout(CATALOG_REQUEST_TIMEOUT)
            .send()
            .await?;

        if !resp.status().is_success() {
            anyhow::bail!("Image models API error: {}", resp.status());
        }

        #[derive(Deserialize)]
        struct ModelsResp {
            data: Vec<ImageModelInfo>,
        }

        let parsed: ModelsResp = resp.json().await?;
        Ok(parsed.data)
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
        let resp = self
            .client
            .get(format!(
                "{}?output_modalities={modality}",
                self.models_url()
            ))
            .bearer_auth(&self.api_key)
            .timeout(CATALOG_REQUEST_TIMEOUT)
            .send()
            .await?;

        if !resp.status().is_success() {
            anyhow::bail!("Models API error for {modality}: {}", resp.status());
        }

        #[derive(Deserialize)]
        struct ModelsResp {
            data: Vec<AudioModelInfo>,
        }

        let parsed: ModelsResp = resp.json().await?;
        Ok(parsed.data)
    }
}

fn merge_audio_models(
    models: &mut Vec<ModelInfo>,
    entries: Vec<AudioModelInfo>,
    category: ModelCategory,
) {
    for entry in entries {
        if let Some(model) = models.iter_mut().find(|model| model.id == entry.id) {
            if !model.categories.contains(&category) {
                model.categories.push(category);
            }
        } else {
            models.push(ModelInfo {
                id: entry.id,
                name: entry.name,
                created_at: None,
                context_length: None,
                max_completion_tokens: None,
                capabilities: Default::default(),
                categories: vec![category],
                pricing: Default::default(),
                image: Default::default(),
            });
        }
    }
}

/// Metadata about a video generation model available through OpenRouter.
#[derive(Debug, Clone, Deserialize)]
pub struct VideoModelInfo {
    pub id: String,
    #[serde(default)]
    pub created: Option<i64>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub supported_frame_images: Option<Vec<String>>,
}

impl VideoModelInfo {
    fn supports_image_to_video(&self) -> bool {
        self.supported_frame_images
            .iter()
            .flatten()
            .any(|frame| frame == "first_frame")
    }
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
        ImageModelCapabilities {
            editing: max_edit_images.is_some_and(|max| max > 0),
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

    #[tokio::test]
    async fn an_interrupted_generation_keeps_its_invoiced_model_cost_and_cache_reads() {
        let body = serde_json::json!({"data":{
            "model":"served-model","total_cost":0.012345,"native_tokens_prompt":50,
            "native_tokens_cached":40,"native_tokens_completion":3
        }});
        let url = crate::sse::tests::response_url(body.to_string(), false).await;
        let usage = generation_usage(Client::new().get(url), "example-id")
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
    fn video_catalog_detects_first_frame_support() {
        let supported: VideoModelInfo = serde_json::from_str(
            r#"{"id":"example","supported_frame_images":["first_frame","last_frame"]}"#,
        )
        .unwrap();
        let unsupported: VideoModelInfo = serde_json::from_str(r#"{"id":"example"}"#).unwrap();
        let null_frames: VideoModelInfo =
            serde_json::from_str(r#"{"id":"example","supported_frame_images":null}"#).unwrap();
        assert!(supported.supports_image_to_video());
        assert!(!unsupported.supports_image_to_video());
        assert!(!null_frames.supports_image_to_video());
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
        DEFAULT_STREAM_IDLE_TIMEOUT, DEFAULT_STREAM_START_TIMEOUT, process_sse_events,
        process_sse_stream,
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
    fn video_download_credentials_stay_with_openrouter() {
        let client = Client::new();
        let external = video_download_request(
            &client,
            "example-key",
            "example-job",
            Some("https://example.com/video.mp4"),
        )
        .unwrap()
        .build()
        .unwrap();
        assert!(
            external
                .headers()
                .get(reqwest::header::AUTHORIZATION)
                .is_none()
        );
        let fallback = video_download_request(&client, "example-key", "example-job", None)
            .unwrap()
            .build()
            .unwrap();
        assert!(
            fallback
                .headers()
                .get(reqwest::header::AUTHORIZATION)
                .is_some()
        );
        assert!(
            video_download_request(
                &client,
                "example-key",
                "example-job",
                Some("http://example.com/video.mp4")
            )
            .is_err()
        );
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
    fn video_requests_include_image_and_video_references() {
        let request = flashmind_types::VideoGenRequest {
            model: "example/model".into(),
            description: "example".into(),
            resolution: Some("720p".into()),
            aspect_ratio: Some("16:9".into()),
            duration: Some(6),
            generate_audio: Some(false),
            frame_images: vec![flashmind_types::FrameImage {
                url: "https://example.com/frame.png".into(),
                frame_type: "first_frame".into(),
            }],
            input_references: vec!["https://example.com/image.png".into()],
            video_references: vec!["https://example.com/video.mp4".into()],
        };
        let body = serde_json::to_value(ApiVideoGenRequest::from(request)).unwrap();
        assert_eq!(body["model"], "example/model");
        assert_eq!(body["prompt"], "example");
        assert_eq!(body["resolution"], "720p");
        assert_eq!(body["aspect_ratio"], "16:9");
        assert_eq!(body["duration"], 6);
        assert_eq!(body["generate_audio"], false);
        assert_eq!(body["frame_images"][0]["type"], "image_url");
        assert_eq!(
            body["frame_images"][0]["image_url"]["url"],
            "https://example.com/frame.png"
        );
        assert_eq!(body["frame_images"][0]["frame_type"], "first_frame");
        assert_eq!(body["input_references"][0]["type"], "image_url");
        assert_eq!(
            body["input_references"][0]["image_url"]["url"],
            "https://example.com/image.png"
        );
        assert_eq!(body["input_references"][1]["type"], "video_url");
        assert_eq!(
            body["input_references"][1]["video_url"]["url"],
            "https://example.com/video.mp4"
        );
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
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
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
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).await.unwrap();
            req
        });

        let client = reqwest::Client::new();
        let endpoints = fetch_model_endpoints_from(
            &client,
            &base_url,
            None,
            "openrouter:anthropic/claude-opus-5.5",
        )
        .await
        .unwrap();
        let req = server.await.unwrap();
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
}
