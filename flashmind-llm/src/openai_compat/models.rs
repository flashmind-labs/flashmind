//! Model catalogs returned by OpenAI-compatible endpoints.

use std::collections::BTreeMap;

use chrono::DateTime;
use flashmind_types::llm::ImageModelCapabilities;
use flashmind_types::{ModelCapabilities, ModelCategory, ModelInfo, ModelPricing};
use rust_decimal::Decimal;
use serde::Deserialize;

use super::OpenAiCompatProfile;
use super::kimi_code::{
    fallback_capabilities as kimi_code_fallback, model_defaults as kimi_code_defaults,
};
use crate::oss_capabilities;

#[derive(Clone)]
pub(crate) struct CatalogModel {
    pub info: ModelInfo,
    pub reasoning_efforts: Vec<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum ModelsResponse {
    Object { data: Vec<ModelEntry> },
    List(Vec<ModelEntry>),
}

impl ModelsResponse {
    pub(crate) fn entries(self) -> Vec<ModelEntry> {
        match self {
            Self::Object { data } => data,
            Self::List(data) => data,
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct ModelEntry {
    pub id: String,
    created: Option<i64>,
    max_model_len: Option<u32>,
    context_window: Option<u32>,
    context_length: Option<u32>,
    max_completion_tokens: Option<u32>,
    display_name: Option<String>,
    name: Option<String>,
    supports_reasoning: Option<bool>,
    supports_image_in: Option<bool>,
    supports_video_in: Option<bool>,
    #[serde(default)]
    pricing: Prices,
    model_spec: Option<VeniceSpec>,
}

impl ModelEntry {
    pub(crate) fn context_length(&self) -> Option<u32> {
        self.model_spec
            .as_ref()
            .and_then(|spec| spec.available_context_tokens)
            .or(self.context_length)
            .or(self.context_window)
            .or(self.max_model_len)
    }

    pub(crate) fn reasoning_efforts(&self) -> Vec<String> {
        self.model_spec
            .as_ref()
            .map(|spec| spec.capabilities.reasoning_effort_options.clone())
            .unwrap_or_default()
    }

    pub(crate) fn into_info(self, profile: OpenAiCompatProfile) -> ModelInfo {
        let subq = (profile == OpenAiCompatProfile::Subq)
            .then(|| subq_model_defaults(&self.id))
            .flatten();
        let minimax = (profile == OpenAiCompatProfile::MiniMax)
            .then(|| super::minimax::model_defaults(&self.id))
            .flatten();
        let kimi_code = (profile == OpenAiCompatProfile::KimiCode)
            .then(|| kimi_code_defaults(&self.id))
            .flatten();
        let alibaba = matches!(
            profile,
            OpenAiCompatProfile::Alibaba | OpenAiCompatProfile::AlibabaCoding
        )
        .then(|| crate::alibaba::model_defaults(&self.id))
        .flatten();
        let context_length = self
            .context_length()
            .or_else(|| subq.as_ref().map(|defaults| defaults.context_length))
            .or_else(|| minimax.as_ref().map(|defaults| defaults.context_length))
            .or_else(|| kimi_code.as_ref().map(|defaults| defaults.context_length))
            .or_else(|| alibaba.as_ref().map(|defaults| defaults.context_length));
        let mut capabilities = subq
            .as_ref()
            .map(|defaults| defaults.capabilities)
            .or_else(|| minimax.as_ref().map(|defaults| defaults.capabilities))
            .or_else(|| alibaba.as_ref().map(|defaults| defaults.capabilities))
            .or_else(|| kimi_code.as_ref().map(|defaults| defaults.capabilities))
            .unwrap_or_else(|| {
                if profile == OpenAiCompatProfile::Cerebras {
                    return ModelCapabilities::default();
                }
                let base = oss_capabilities::get_oss_capabilities_or_default(&self.id);
                if profile == OpenAiCompatProfile::KimiCode {
                    kimi_code_fallback(base)
                } else {
                    base
                }
            });
        if let Some(reasoning) = self.supports_reasoning {
            capabilities.reasoning = reasoning;
        }
        if let Some(images) = self.supports_image_in {
            capabilities.images = images;
        }
        if let Some(video) = self.supports_video_in {
            capabilities.video = video;
        }
        let pricing = match profile {
            OpenAiCompatProfile::Venice => {
                if let Some(spec) = &self.model_spec {
                    spec.capabilities.apply(&mut capabilities);
                    spec.pricing.per_token()
                } else {
                    ModelPricing::default()
                }
            }
            OpenAiCompatProfile::Together => self.pricing.per_token(),
            OpenAiCompatProfile::Subq => subq
                .as_ref()
                .map(|defaults| defaults.pricing.clone())
                .unwrap_or_default(),
            _ => ModelPricing::default(),
        };
        if matches!(
            profile,
            OpenAiCompatProfile::DeepSeek | OpenAiCompatProfile::Boundless
        ) {
            capabilities.tool_calling = true;
            capabilities.reasoning = true;
        }
        if profile == OpenAiCompatProfile::Groq && self.id.starts_with("openai/gpt-oss-") {
            capabilities.reasoning = true;
            capabilities.tool_calling = true;
        }
        let nvidia = profile == OpenAiCompatProfile::Nvidia;
        if nvidia && let Some(known) = super::nvidia::model_capabilities(&self.id) {
            capabilities = known;
        }
        let categories = if nvidia && self.id == super::nvidia::IMAGE_MODEL {
            vec![ModelCategory::ImageGeneration]
        } else if nvidia && self.id == super::nvidia::speech::MODEL {
            vec![ModelCategory::Tts]
        } else {
            subq.and_then(|defaults| defaults.categories)
                .unwrap_or_else(|| capabilities.categories())
        };
        ModelInfo {
            image: self
                .model_spec
                .as_ref()
                .map(|spec| ImageModelCapabilities {
                    editing: false,
                    style_references: spec.capabilities.supports_style_references,
                    max_edit_images: spec
                        .constraints
                        .max_input_images
                        .or(spec.capabilities.max_input_images),
                    parameters: spec.constraints.parameters.clone(),
                    ..Default::default()
                })
                .unwrap_or_default(),
            id: self.id,
            name: self.display_name.or(self.name),
            created_at: self
                .created
                .filter(|&created| created > 0)
                .and_then(|created| DateTime::from_timestamp(created, 0)),
            context_length,
            max_completion_tokens: self.max_completion_tokens,
            categories,
            capabilities,
            pricing,
        }
    }
}

pub(crate) struct SubqModelDefaults {
    pub context_length: u32,
    pub capabilities: ModelCapabilities,
    pub categories: Option<Vec<ModelCategory>>,
    pub pricing: ModelPricing,
}

/// Published metadata for SubQ models and `-latest` aliases, which `/v1/models`
/// omits or exposes without token limits and pricing.
pub fn subq_pricing(id: &str) -> Option<ModelPricing> {
    subq_model_defaults(id).map(|defaults| defaults.pricing)
}

pub(crate) fn subq_model_defaults(id: &str) -> Option<SubqModelDefaults> {
    if id.starts_with("subq-savant") {
        Some(SubqModelDefaults {
            context_length: 4_000_000,
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: true,
                documents: true,
                reasoning: true,
                ..Default::default()
            },
            categories: None,
            pricing: ModelPricing {
                prompt: Some(Decimal::new(1, 7)),
                completion: Some(Decimal::new(5, 7)),
                cache_read: Some(Decimal::new(1, 8)),
                ..Default::default()
            },
        })
    } else if id.starts_with("subq-snap") {
        // Snap runs only on /v1/systemone, so keep it out of Chat model pickers.
        Some(SubqModelDefaults {
            context_length: 393_216,
            capabilities: ModelCapabilities {
                images: true,
                ..Default::default()
            },
            categories: Some(vec![ModelCategory::Vision]),
            pricing: ModelPricing {
                prompt: Some(Decimal::new(4, 8)),
                completion: Some(Decimal::ZERO),
                ..Default::default()
            },
        })
    } else {
        None
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VeniceSpec {
    available_context_tokens: Option<u32>,
    #[serde(default)]
    capabilities: VeniceCapabilities,
    #[serde(default)]
    pricing: Prices,
    #[serde(default)]
    constraints: VeniceConstraints,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VeniceConstraints {
    max_input_images: Option<u32>,
    #[serde(flatten)]
    parameters: BTreeMap<String, serde_json::Value>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VeniceCapabilities {
    supports_function_calling: Option<bool>,
    supports_vision: Option<bool>,
    supports_reasoning: Option<bool>,
    supports_audio_input: Option<bool>,
    supports_video_input: Option<bool>,
    supports_style_references: Option<bool>,
    max_input_images: Option<u32>,
    #[serde(default)]
    reasoning_effort_options: Vec<String>,
}

impl VeniceCapabilities {
    fn apply(&self, caps: &mut ModelCapabilities) {
        if let Some(value) = self.supports_function_calling {
            caps.tool_calling = value;
        }
        if let Some(value) = self.supports_vision {
            caps.images = value;
        }
        if let Some(value) = self.supports_reasoning {
            caps.reasoning = value;
        }
        if let Some(value) = self.supports_audio_input {
            caps.audio = value;
        }
        if let Some(value) = self.supports_video_input {
            caps.video = value;
        }
    }
}

#[derive(Default, Deserialize)]
struct Prices {
    input: Option<Price>,
    output: Option<Price>,
    cache_input: Option<Price>,
    cache_write: Option<Price>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Price {
    Usd { usd: Decimal },
    Number(Decimal),
}

impl Price {
    fn per_token(&self) -> Decimal {
        let price = match self {
            Self::Usd { usd } => usd,
            Self::Number(value) => value,
        };
        price / Decimal::from(1_000_000)
    }
}

impl Prices {
    fn per_token(&self) -> ModelPricing {
        ModelPricing {
            prompt: self.input.as_ref().map(Price::per_token),
            completion: self.output.as_ref().map(Price::per_token),
            cache_read: self.cache_input.as_ref().map(Price::per_token),
            cache_write: self.cache_write.as_ref().map(Price::per_token),
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn venice_catalog_has_context_capabilities_and_per_token_cache_prices() {
        let entry: ModelEntry = serde_json::from_value(json!({
            "id": "example-model", "model_spec": {
                "availableContextTokens": 400000,
                "capabilities": { "supportsFunctionCalling": true, "supportsVision": true,
                    "supportsReasoning": true, "reasoningEffortOptions": ["low", "high"] },
                "pricing": { "input": {"usd": 2}, "output": {"usd": 8},
                    "cache_input": {"usd": 0.2}, "cache_write": {"usd": 2.5} }
            }
        }))
        .unwrap();
        assert_eq!(entry.reasoning_efforts(), ["low", "high"]);
        let info = entry.into_info(OpenAiCompatProfile::Venice);
        assert_eq!(info.context_length, Some(400000));
        assert!(
            info.capabilities.images
                && info.capabilities.tool_calling
                && info.capabilities.reasoning
        );
        assert_eq!(info.pricing.prompt, Some(Decimal::new(2, 6)));
        assert_eq!(info.pricing.completion, Some(Decimal::new(8, 6)));
        assert_eq!(info.pricing.cache_read, Some(Decimal::new(2, 7)));
        assert_eq!(info.pricing.cache_write, Some(Decimal::new(25, 7)));
    }

    #[test]
    fn venice_image_metadata_preserves_reported_limits() {
        let entry: ModelEntry = serde_json::from_value(json!({"id":"example", "model_spec": {
            "capabilities": {"supportsStyleReferences":false},
            "constraints": {"maxInputImages":4}
        }}))
        .unwrap();
        let info = entry.into_info(OpenAiCompatProfile::Venice);
        assert_eq!(info.image.style_references, Some(false));
        assert_eq!(info.image.max_edit_images, Some(4));
    }

    #[test]
    fn together_accepts_array_catalog_and_groq_uses_context_window() {
        let list: ModelsResponse = serde_json::from_value(json!([{
            "id": "example-model", "display_name": "Example", "context_length": 64000,
            "pricing": {"input": 0.5, "output": 2}
        }]))
        .unwrap();
        let info = list
            .entries()
            .remove(0)
            .into_info(OpenAiCompatProfile::Together);
        assert_eq!(info.context_length, Some(64000));
        assert_eq!(info.name.as_deref(), Some("Example"));
        assert_eq!(info.pricing.prompt, Some(Decimal::new(5, 7)));
        let list: ModelsResponse = serde_json::from_value(json!({"data": [{
            "id": "openai/gpt-oss-20b", "context_window": 128000, "max_completion_tokens": 8000
        }]}))
        .unwrap();
        let info = list
            .entries()
            .remove(0)
            .into_info(OpenAiCompatProfile::Groq);
        assert_eq!(info.context_length, Some(128000));
        assert_eq!(info.max_completion_tokens, Some(8000));
        assert!(info.capabilities.reasoning);
        assert_eq!(info.pricing.prompt, None);
    }

    #[test]
    fn subq_catalog_populates_savant_and_keeps_snap_out_of_chat() {
        let list: ModelsResponse = serde_json::from_value(json!({
            "object": "list",
            "data": [
                {"id": "subq-savant-1.4", "name": "SubQ Savant 1.4", "object": "model", "created": 0},
                {"id": "subq-snap-1.2", "name": "SubQ Snap 1.2", "object": "model", "created": 0}
            ]
        }))
        .unwrap();
        let mut entries = list.entries().into_iter();
        let savant = entries.next().unwrap().into_info(OpenAiCompatProfile::Subq);
        assert_eq!(savant.name.as_deref(), Some("SubQ Savant 1.4"));
        assert_eq!(savant.created_at, None);
        assert_eq!(savant.context_length, Some(4_000_000));
        assert!(savant.capabilities.tool_calling && savant.capabilities.reasoning);
        assert!(savant.capabilities.images && savant.capabilities.documents);
        assert!(ModelCategory::Chat.matches(&savant));
        assert_eq!(savant.pricing.prompt, Some(Decimal::new(1, 7)));
        assert_eq!(savant.pricing.completion, Some(Decimal::new(5, 7)));
        assert_eq!(savant.pricing.cache_read, Some(Decimal::new(1, 8)));

        let snap = entries.next().unwrap().into_info(OpenAiCompatProfile::Subq);
        assert_eq!(snap.name.as_deref(), Some("SubQ Snap 1.2"));
        assert_eq!(snap.context_length, Some(393_216));
        assert!(!ModelCategory::Chat.matches(&snap));
        assert!(ModelCategory::Vision.matches(&snap));
        assert_eq!(snap.pricing.prompt, Some(Decimal::new(4, 8)));
        assert_eq!(snap.pricing.completion, Some(Decimal::ZERO));
    }
}
