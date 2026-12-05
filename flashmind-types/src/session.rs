//! Session identities and cumulative request usage.

use std::fmt;
use std::str::FromStr;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use thiserror::Error;
use uuid::Uuid;

use crate::{Model, ModelPricing, TokenUsage};

/// Reuse one ID for every request in a conversation, including after resume.
/// Create a new ID for a new conversation or convert its existing UUID.
#[derive(Debug, Clone, PartialEq, Eq, Hash, SerializeDisplay, DeserializeFromStr)]
pub struct SessionId(String);

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SessionIdError {
    #[error("session ID must not be empty")]
    Empty,
    #[error("session ID exceeds 256 characters")]
    TooLong,
}

impl SessionId {
    pub const MAX_LEN: usize = 256;

    /// Generate an ID once when starting a conversation.
    pub fn new() -> Self {
        Uuid::new_v4().into()
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for SessionId {
    fn default() -> Self {
        Self::new()
    }
}

impl From<Uuid> for SessionId {
    fn from(value: Uuid) -> Self {
        Self(value.to_string())
    }
}

impl TryFrom<String> for SessionId {
    type Error = SessionIdError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value.is_empty() {
            return Err(SessionIdError::Empty);
        }
        if value.chars().count() > Self::MAX_LEN {
            return Err(SessionIdError::TooLong);
        }
        Ok(Self(value))
    }
}

impl FromStr for SessionId {
    type Err = SessionIdError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        value.to_owned().try_into()
    }
}

impl From<SessionId> for String {
    fn from(value: SessionId) -> Self {
        value.0
    }
}

impl AsRef<str> for SessionId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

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

    #[test]
    fn accepts_existing_uuid_and_saved_id() {
        let uuid = Uuid::new_v4();
        let id = SessionId::from(uuid);
        assert_eq!(id.as_str(), uuid.to_string());
        let saved = serde_json::to_string(&id).unwrap();
        assert_eq!(serde_json::from_str::<SessionId>(&saved).unwrap(), id);
        assert_eq!(
            "saved-session".parse::<SessionId>().unwrap().as_str(),
            "saved-session"
        );
    }

    #[test]
    fn enforces_length_when_parsing_and_deserializing() {
        assert_eq!("".parse::<SessionId>(), Err(SessionIdError::Empty));
        assert!("x".repeat(256).parse::<SessionId>().is_ok());
        assert!("é".repeat(256).parse::<SessionId>().is_ok());
        let too_long = "x".repeat(257);
        assert_eq!(too_long.parse::<SessionId>(), Err(SessionIdError::TooLong));
        assert!(serde_json::from_value::<SessionId>(serde_json::json!(too_long)).is_err());
    }
}
