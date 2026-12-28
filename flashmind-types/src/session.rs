//! Session identities and cumulative request usage.

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

pub use crate::session_id::{SessionId, SessionIdError};
use crate::{Model, ModelPricing, TokenUsage};

/// Request totals for a session, independent of its current context window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionUsage {
    /// Total input tokens, including cached input.
    pub input_tokens: u64,
    /// Cached input included in `input_tokens`. Older saves lack this breakdown.
    #[serde(default)]
    pub cached_input_tokens: Option<u64>,
    /// Total generated tokens across all requests.
    pub output_tokens: u64,
    /// Known request costs in USD, serialized without rounding.
    #[serde(with = "rust_decimal::serde::str")]
    pub total_cost: Decimal,
    /// Historical token totals were not recorded for this session.
    pub tokens_unknown: bool,
    /// At least one request did not have pricing available.
    pub cost_unknown: bool,
}

impl Default for SessionUsage {
    fn default() -> Self {
        Self {
            input_tokens: 0,
            cached_input_tokens: Some(0),
            output_tokens: 0,
            total_cost: Decimal::ZERO,
            tokens_unknown: false,
            cost_unknown: false,
        }
    }
}

impl SessionUsage {
    /// Add one request using its model pricing, including cache discounts.
    pub fn add(&mut self, usage: &TokenUsage, pricing: &ModelPricing) {
        self.input_tokens += u64::from(usage.prompt_tokens);
        if let Some(cached) = &mut self.cached_input_tokens {
            *cached += u64::from(usage.cache_read_tokens);
        }
        self.output_tokens += u64::from(usage.completion_tokens);
        match usage.cost(pricing) {
            Some(cost) => self.total_cost += cost,
            None => self.cost_unknown = true,
        }
    }
}

/// One model request: which model and upstream served it and how much of
/// its prompt came from the cache, so a cache miss can be traced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestUsage {
    /// Unix seconds.
    pub at: i64,
    /// The billed model, as `provider:name`.
    pub model: String,
    /// The upstream that served it, when a router such as OpenRouter says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Input tokens, cached input included.
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_write_tokens: u32,
    pub output_tokens: u32,
    /// USD charged, when the provider reported it.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "rust_decimal::serde::str_option"
    )]
    pub cost: Option<Decimal>,
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

impl RequestUsage {
    /// The request `usage` reports, made on `model`.
    pub fn new(model: &Model, usage: &TokenUsage) -> Self {
        Self {
            at: chrono::Utc::now().timestamp(),
            model: Self::billed_model(model, usage),
            provider: usage.provider.clone(),
            prompt_tokens: usage.prompt_tokens,
            cached_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_creation_tokens,
            output_tokens: usage.completion_tokens,
            cost: usage.billed_usd,
        }
    }

    /// The model the provider says it billed, under `model`'s provider, or
    /// `model` when it did not say.
    pub fn billed_model(model: &Model, usage: &TokenUsage) -> String {
        usage
            .response_model
            .as_deref()
            .filter(|name| !name.is_empty())
            .map_or_else(
                || model.to_string(),
                |name| format!("{}:{name}", model.provider),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_usage_names_the_billed_model_and_upstream() {
        let model: Model = "openrouter:google/gemini-4-carbon".parse().unwrap();
        let usage = TokenUsage {
            prompt_tokens: 1_000,
            cache_read_tokens: 800,
            completion_tokens: 20,
            billed_usd: Some(Decimal::new(12, 3)),
            response_model: Some("google/gemini-4-carbon-20261101".into()),
            provider: Some("Google AI Studio".into()),
            ..Default::default()
        };
        let request = RequestUsage::new(&model, &usage);
        assert_eq!(request.model, "openrouter:google/gemini-4-carbon-20261101");
        assert_eq!(request.provider.as_deref(), Some("Google AI Studio"));
        assert_eq!((request.prompt_tokens, request.cached_tokens), (1_000, 800));
        let json = serde_json::to_value(&request).unwrap();
        assert_eq!(json["cost"], "0.012");
        assert!(json.get("cache_write_tokens").is_none());
        assert_eq!(
            serde_json::from_value::<RequestUsage>(json).unwrap(),
            request
        );

        let unnamed = RequestUsage::new(&model, &TokenUsage::default());
        assert_eq!(unnamed.model, "openrouter:google/gemini-4-carbon");
        assert_eq!(unnamed.provider, None);
    }
}
