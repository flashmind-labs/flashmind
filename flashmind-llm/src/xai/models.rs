//! xAI model catalog discovery, capability rules, reasoning effort mapping, and pricing.

use super::media::AUDIO_REFERENCE_MODEL;
use flashmind_types::VideoModelCapabilities;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::RwLock;

use chrono::{DateTime, TimeZone, Utc};
use flashmind_types::llm::{ImageModelCapabilities, LongPromptPricing};
use flashmind_types::{
    ModelCapabilities, ModelCategory, ModelInfo, ModelPricing, ReasoningLevel, TokenUsage,
};
use reqwest::Client;
use rust_decimal::Decimal;
use secrecy::ExposeSecret;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::ContextWindowCache;
use crate::media_download::endpoint;
use crate::responses::AccessTokenSource;

/// One USD equals 10,000,000,000 xAI USD ticks (`10^-10` USD).
const USD_TICKS_SCALE: u32 = 10;
/// One USD equals 1,000,000,000 nano-USD (`10^-9` USD).
const NANO_USD_SCALE: u32 = 9;

/// Cache of model-reported reasoning effort strings from `GET /v1/models`.
#[derive(Default)]
pub(crate) struct ModelEffortCache {
    entries: RwLock<HashMap<String, Vec<String>>>,
}

impl ModelEffortCache {
    pub(crate) fn set(&self, model: &str, efforts: Vec<String>) {
        if let Ok(mut guard) = self.entries.write() {
            guard.insert(model.to_owned(), efforts);
        }
    }

    pub(crate) fn get(&self, model: &str) -> Option<Vec<String>> {
        self.entries.read().ok()?.get(model).cloned()
    }
}

pub(crate) fn usd_ticks_to_decimal(ticks: i64) -> Option<Decimal> {
    (ticks >= 0).then(|| Decimal::new(ticks, USD_TICKS_SCALE))
}

pub(crate) fn nano_usd_to_decimal(nanos: i64) -> Option<Decimal> {
    (nanos >= 0).then(|| Decimal::new(nanos, NANO_USD_SCALE))
}

pub(crate) fn parse_billed_usd(usage: &Value) -> anyhow::Result<Option<Decimal>> {
    if let Some(ticks) = usage.get("cost_in_usd_ticks").and_then(Value::as_i64)
        && let Some(cost) = usd_ticks_to_decimal(ticks)
    {
        return Ok(Some(cost));
    }
    if let Some(nanos) = usage.get("cost_in_nano_usd").and_then(Value::as_i64)
        && let Some(cost) = nano_usd_to_decimal(nanos)
    {
        return Ok(Some(cost));
    }
    usage
        .get("cost")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map(Option::flatten)
        .map_err(Into::into)
}

pub(crate) fn parse_usage(
    usage: &Value,
    response_model: Option<String>,
) -> anyhow::Result<TokenUsage> {
    let count = |key: &str| -> anyhow::Result<u32> {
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
    let cache_read_tokens = u32::try_from(
        usage
            .pointer("/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    )?;
    let cache_creation_tokens = u32::try_from(
        usage
            .pointer("/input_tokens_details/cache_write_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    )?;
    let reasoning_tokens = u32::try_from(
        usage
            .pointer("/output_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    )?;
    Ok(TokenUsage {
        billed_usd: parse_billed_usd(usage)?,
        response_model,
        provider: Some("xai".into()),
        prompt_tokens,
        completion_tokens,
        total_tokens,
        cache_read_tokens,
        cache_creation_tokens,
        cache_creation_1h_tokens: 0,
        reasoning_tokens,
    })
}

/// Fallback context windows from xAI's published model specifications.
pub(crate) fn known_context_window(model: &str) -> Option<u32> {
    let id = model.to_ascii_lowercase();
    if is_image_model(&id) || is_video_model(&id) {
        return None;
    }
    if id.starts_with("grok-4-1-fast") || id.starts_with("grok-4-fast") {
        Some(2_000_000)
    } else if id.starts_with("grok-4.3")
        || id.starts_with("grok-4.20")
        || id.starts_with("grok-420")
    {
        Some(1_000_000)
    } else if id.starts_with("grok-4.7") || id.starts_with("grok-4.6") || id.starts_with("grok-4.5")
    {
        Some(500_000)
    } else if id.starts_with("grok-code-fast")
        || id == "grok-4"
        || id.starts_with("grok-4-0709")
        || id == "grok-4-latest"
    {
        Some(256_000)
    } else if id.starts_with("grok-build") || id.starts_with("grok-3") || id == "latest" {
        Some(131_072)
    } else {
        None
    }
}

pub(crate) fn is_image_model(id: &str) -> bool {
    id.contains("imagine-image") || id.ends_with("-image") || id.contains("-image-")
}

pub(crate) fn is_video_model(id: &str) -> bool {
    id.contains("imagine-video") || id.ends_with("-video") || id.contains("-video-")
}

/// Map Flashmind's [`ReasoningLevel`] onto a valid xAI `reasoning.effort` value for `model`.
///
/// Models such as `grok-4.7` and `grok-4.6` reject `"none"` with HTTP 400 and cannot disable
/// reasoning; when `level` is [`ReasoningLevel::Off`] on those models, `None` is returned so
/// the request omits `reasoning` and uses the model default. Models without effort control
/// (such as `grok-build-0.1`, `grok-4.20-0309-*`, and `-fast` variants) also return `None`.
pub(crate) fn reasoning_effort_for_model(
    model: &str,
    level: ReasoningLevel,
    cache: &ModelEffortCache,
) -> Option<&'static str> {
    if let Some(catalog_efforts) = cache.get(model) {
        return select_supported_effort(
            level,
            &catalog_efforts
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        );
    }
    let id = model.to_ascii_lowercase();
    if is_image_model(&id)
        || is_video_model(&id)
        || id.contains("non-reasoning")
        || id.starts_with("grok-build")
        || id.starts_with("grok-4.20-0309")
        || id.starts_with("grok-4-1-fast")
        || id.starts_with("grok-4-fast")
        || id.starts_with("grok-code-fast")
        || id == "grok-4"
        || id == "grok-4-0709"
        || id == "grok-4-latest"
        || id == "grok-3"
        || id.starts_with("grok-3-fast")
        || id.starts_with("grok-2")
    {
        return None;
    }
    if id.starts_with("grok-4.3") {
        return select_supported_effort(level, &["none", "low", "medium"]);
    }
    if id.starts_with("grok-4.5") {
        return select_supported_effort(level, &["low", "medium", "high"]);
    }
    if id.starts_with("grok-3-mini") {
        return select_supported_effort(level, &["low", "high"]);
    }
    // grok-4.7, grok-4.6, grok-4.20-multi-agent, grok-420-reasoning, and newer reasoning models.
    select_supported_effort(level, &["low", "medium", "high", "xhigh"])
}

fn select_supported_effort(level: ReasoningLevel, supported: &[&str]) -> Option<&'static str> {
    if supported.is_empty() {
        return None;
    }
    if level == ReasoningLevel::Off {
        return supported.contains(&"none").then_some("none");
    }
    let parsed: Vec<(ReasoningLevel, &'static str)> = supported
        .iter()
        .filter_map(|&name| match name {
            "low" => Some((ReasoningLevel::Low, "low")),
            "medium" => Some((ReasoningLevel::Medium, "medium")),
            "high" => Some((ReasoningLevel::High, "high")),
            "xhigh" => Some((ReasoningLevel::XHigh, "xhigh")),
            _ => None,
        })
        .collect();
    let nearest = level.nearest(parsed.iter().map(|(candidate, _)| *candidate))?;
    parsed
        .into_iter()
        .find_map(|(candidate, wire)| (candidate == nearest).then_some(wire))
}

pub(crate) fn capabilities_for_id(model: &str) -> ModelCapabilities {
    let id = model.to_ascii_lowercase();
    if is_image_model(&id) {
        return ModelCapabilities {
            images: true,
            image_generation: true,
            ..Default::default()
        };
    }
    if is_video_model(&id) {
        return ModelCapabilities {
            images: true,
            video_generation: true,
            ..Default::default()
        };
    }
    let vision =
        !id.starts_with("grok-code") && !id.starts_with("grok-3") && !id.starts_with("grok-2-1212");
    let reasoning = !id.contains("non-reasoning")
        && id != "grok-3"
        && !id.starts_with("grok-3-fast")
        && !id.starts_with("grok-2");
    ModelCapabilities {
        tool_calling: true,
        images: vision,
        documents: true,
        reasoning,
        ..Default::default()
    }
}

#[derive(Deserialize)]
struct ModelCapabilitiesWire {
    #[serde(default)]
    reasoning_effort: Vec<String>,
}

#[derive(Deserialize)]
struct ModelEntryWire {
    #[serde(alias = "slug")]
    id: String,
    #[serde(default, alias = "display_name")]
    name: Option<String>,
    #[serde(default)]
    created: Option<i64>,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    max_context_window: Option<u32>,
    #[serde(default)]
    context_window: Option<u32>,
    #[serde(default)]
    visibility: Option<String>,
    #[serde(default)]
    prompt_text_token_price: Option<i64>,
    #[serde(default)]
    cached_prompt_text_token_price: Option<i64>,
    #[serde(default)]
    prompt_image_token_price: Option<i64>,
    #[serde(default)]
    completion_text_token_price: Option<i64>,
    #[serde(default)]
    prompt_text_token_price_long_context: Option<i64>,
    #[serde(default)]
    long_context_threshold: Option<u32>,
    #[serde(default)]
    image_price: Option<i64>,
    #[serde(default)]
    input_modalities: Vec<String>,
    #[serde(default)]
    output_modalities: Vec<String>,
    #[serde(default)]
    capabilities: Option<ModelCapabilitiesWire>,
}

fn image_capabilities() -> ImageModelCapabilities {
    let mut parameters = BTreeMap::new();
    parameters.insert("resolution".into(), json!(["1k", "1.5k", "2k"]));
    parameters.insert(
        "aspect_ratio".into(),
        json!([
            "1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "2:1", "1:2", "19.5:9", "9:19.5",
            "20:9", "9:20", "21:9", "5:2", "auto"
        ]),
    );
    ImageModelCapabilities {
        editing: true,
        style_references: Some(true),
        max_edit_images: Some(5),
        parameters,
    }
}

/// From the xAI video docs. Audio files of your own are open to partners
/// only, so `grok-imagine-video-1.5` is unknown for them.
fn video_capabilities(id: &str) -> VideoModelCapabilities {
    let (first_frame, reference_images, max_reference_images, audio_references) = match id {
        "grok-imagine-video" => (Some(true), Some(true), Some(7), Some(false)),
        AUDIO_REFERENCE_MODEL => (Some(true), Some(true), Some(14), None),
        "grok-imagine-video-1.5-lite" => (Some(true), None, None, Some(false)),
        _ => (None, None, None, None),
    };
    VideoModelCapabilities {
        first_frame,
        reference_images,
        max_reference_images,
        audio_references,
    }
}

fn build_model_info(
    entry: ModelEntryWire,
    windows: &ContextWindowCache,
    efforts: &ModelEffortCache,
) -> Option<ModelInfo> {
    if entry.visibility.as_deref().is_some_and(|vis| vis != "list") {
        return None;
    }
    let id = entry.id;
    if id.is_empty() {
        return None;
    }
    let lower = id.to_ascii_lowercase();
    if let Some(cap) = &entry.capabilities
        && !cap.reasoning_effort.is_empty()
    {
        efforts.set(&id, cap.reasoning_effort.clone());
    }

    let is_image = is_image_model(&lower)
        || entry.image_price.is_some_and(|price| price > 0)
        || (entry.output_modalities.iter().any(|m| m == "image")
            && !entry.output_modalities.iter().any(|m| m == "text"));
    let is_video = is_video_model(&lower) || entry.output_modalities.iter().any(|m| m == "video");

    let mut capabilities = capabilities_for_id(&id);
    if is_image {
        capabilities = ModelCapabilities {
            images: true,
            image_generation: true,
            ..Default::default()
        };
    } else if is_video {
        capabilities = ModelCapabilities {
            images: true,
            video_generation: true,
            ..Default::default()
        };
    } else {
        if entry
            .prompt_image_token_price
            .is_some_and(|price| price > 0)
            || entry.input_modalities.iter().any(|m| m == "image")
        {
            capabilities.images = true;
        } else if !entry.input_modalities.is_empty()
            && !entry.input_modalities.iter().any(|m| m == "image")
        {
            capabilities.images = false;
        }
        if entry
            .capabilities
            .as_ref()
            .is_some_and(|cap| !cap.reasoning_effort.is_empty())
        {
            capabilities.reasoning = true;
        }
    }

    let context_length = if is_image || is_video {
        None
    } else {
        entry
            .max_context_window
            .or(entry.context_length)
            .or(entry.context_window)
            .filter(|&len| len > 0)
            .or_else(|| known_context_window(&id))
    };
    if let Some(window) = context_length {
        windows.set(&id, window);
    }

    let mut categories = if is_image {
        vec![
            ModelCategory::ImageGeneration,
            ModelCategory::ImageEditing,
            ModelCategory::StyleReference,
        ]
    } else if is_video {
        vec![
            ModelCategory::VideoGeneration,
            ModelCategory::ImageToVideo,
            ModelCategory::StyleReference,
        ]
    } else {
        let mut cats = capabilities.categories();
        if capabilities.tool_calling && !cats.contains(&ModelCategory::Tools) {
            cats.push(ModelCategory::Tools);
        }
        if capabilities.documents && !cats.contains(&ModelCategory::Documents) {
            cats.push(ModelCategory::Documents);
        }
        cats
    };
    categories.dedup();

    let prompt = entry
        .prompt_text_token_price
        .filter(|&p| !is_image && !is_video && p >= 0)
        .and_then(usd_ticks_to_decimal);
    let completion = entry
        .completion_text_token_price
        .filter(|&p| !is_image && !is_video && p >= 0)
        .and_then(usd_ticks_to_decimal);
    let cache_read = entry
        .cached_prompt_text_token_price
        .filter(|&p| !is_image && !is_video && p > 0)
        .and_then(usd_ticks_to_decimal);
    let image_price = entry
        .image_price
        .filter(|&p| p > 0)
        .and_then(usd_ticks_to_decimal);
    let long_prompt = match (
        entry.long_context_threshold,
        entry.prompt_text_token_price,
        entry.prompt_text_token_price_long_context,
    ) {
        (Some(threshold), Some(base), Some(long)) if threshold > 0 && base > 0 && long > base => {
            Some(LongPromptPricing {
                // xAI charges long-context rates at or above `long_context_threshold`,
                // while `TokenUsage::cost` checks `prompt_tokens > max_normal_tokens`.
                max_normal_tokens: threshold - 1,
                multiplier: Decimal::from(long) / Decimal::from(base),
            })
        }
        _ => None,
    };

    let created_at = entry
        .created
        .filter(|&ts| ts > 0)
        .and_then(|ts| Utc.timestamp_opt(ts, 0).single())
        .map(|dt: DateTime<Utc>| dt);

    let video = video_capabilities(&id);
    Some(ModelInfo {
        video,
        id,
        name: entry.name,
        created_at,
        context_length,
        max_completion_tokens: None,
        capabilities,
        categories,
        pricing: ModelPricing {
            prompt,
            completion,
            image: image_price,
            cache_read,
            long_prompt,
            ..ModelPricing::default()
        },
        image: if is_image {
            image_capabilities()
        } else {
            ImageModelCapabilities::default()
        },
    })
}

async fn fetch_entries(client: &Client, url: Url, token: &str) -> Option<Vec<ModelEntryWire>> {
    let body: Value = client
        .get(url)
        .bearer_auth(token)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()?;
    let array = body
        .get("data")
        .or_else(|| body.get("models"))
        .and_then(Value::as_array)?;
    Some(
        array
            .iter()
            .filter_map(|item| serde_json::from_value(item.clone()).ok())
            .collect(),
    )
}

pub(crate) async fn list_models(
    client: &Client,
    base_url: &Url,
    tokens: &dyn AccessTokenSource,
    windows: &ContextWindowCache,
    efforts: &ModelEffortCache,
    subscription_mode: bool,
) -> Option<Vec<ModelInfo>> {
    let token = tokens.access_token().await.ok()?;
    let secret = token.expose_secret();
    let models_url = endpoint(base_url, &["models"]).ok()?;
    let entries = if !subscription_mode {
        let video_url = endpoint(base_url, &["video-generation-models"]).ok()?;
        let (primary, videos) = tokio::join!(
            fetch_entries(client, models_url, secret),
            fetch_entries(client, video_url, secret),
        );
        let mut combined = primary?;
        if let Some(videos) = videos {
            combined.extend(videos);
        }
        combined
    } else {
        fetch_entries(client, models_url, secret).await?
    };

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for entry in entries {
        if subscription_mode && (is_image_model(&entry.id) || is_video_model(&entry.id)) {
            continue;
        }
        if !seen.insert(entry.id.clone()) {
            continue;
        }
        if let Some(info) = build_model_info(entry, windows, efforts) {
            out.push(info);
        }
    }
    Some(out)
}
