//! Model identifiers, provider variants, and sampling parameters.
//!
//! The [`Model`] type parses from a `"provider:model-name"` string via `FromStr`
//! (e.g., `"openrouter:anthropic/claude-sonnet-4"`) and serialises back to the same format.
//! Aliased models (`"fast,gpt-4.1"`) let users define shorthand names that resolve
//! to real model IDs at API-call time.
//!
//! # Key types
//!
//! | Type | Role |
//! |------|------|
//! | [`Model`] | Fully-qualified model ID (`provider:name`); parses bidirectionally |
//! | [`Provider`] | LLM backend variant (OpenRouter, Ollama, Anthropic, OpenAI, Connect) |
//! | [`AliasedModel`] | Model name with optional aliasing (`name,real_name`) |
//! | [`ReasoningLevel`] | Extended chain-of-thought effort (Off through Max) |
//! | [`SamplingParams`] | Extended sampling config (top_p, top_k, min_p, penalties) |
//! | [`AgentLlmConfig`] | Complete LLM config for an agent turn (model, temp, reasoning, sampling) |

use std::fmt;
use std::str::FromStr;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_with::{DeserializeFromStr, SerializeDisplay};

use crate::error::ParseError;
use crate::session_id::SessionId;

/// Extended chain-of-thought / reasoning effort level.
///
/// Controls how much "thinking" budget the model gets. Not all providers
/// support granular levels; when unsupported, any non-[`Off`](Self::Off)
/// variant is treated as reasoning-enabled with a provider-chosen budget.
///
/// `"on"` deserialises as [`Medium`](Self::Medium) for backwards compatibility.
#[derive(
    Debug,
    Clone,
    Copy,
    Serialize,
    Deserialize,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    strum::Display,
    strum::EnumString,
    strum::VariantArray,
)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum ReasoningLevel {
    #[default]
    /// Reasoning/thinking is disabled. The model responds directly.
    Off,
    /// The smallest reasoning budget a provider offers.
    Minimal,
    /// Small reasoning budget.
    Low,
    /// Moderate reasoning budget (default when reasoning is simply "enabled").
    #[serde(alias = "on")]
    Medium,
    /// Large reasoning budget.
    High,
    /// Extra-high reasoning budget, between `High` and `Max`.
    XHigh,
    /// The largest reasoning budget a provider offers.
    Max,
}

impl ReasoningLevel {
    /// Returns `true` for any level that enables reasoning.
    pub fn is_on(&self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Display name for pickers and menus.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Minimal => "Minimal",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::XHigh => "Extra high",
            Self::Max => "Max",
        }
    }

    /// The next level down, or `None` at `Minimal` and `Off`. Never lowers to
    /// `Off`, which would turn reasoning off instead of shrinking it.
    pub const fn lower(self) -> Option<Self> {
        match self {
            Self::Max => Some(Self::XHigh),
            Self::XHigh => Some(Self::High),
            Self::High => Some(Self::Medium),
            Self::Medium => Some(Self::Low),
            Self::Low => Some(Self::Minimal),
            Self::Minimal | Self::Off => None,
        }
    }

    /// The supported level nearest to this one, preferring the lower level on
    /// a tie. Returns `None` when `supported` is empty.
    pub fn nearest(self, supported: impl IntoIterator<Item = Self>) -> Option<Self> {
        let rank = |level: Self| level as i8;
        supported
            .into_iter()
            .min_by_key(|&level| ((rank(level) - rank(self)).abs(), rank(level)))
    }
}

/// Reasoning summary style requested from providers that support summary
/// selection (such as the OpenAI and OpenRouter Responses APIs).
#[derive(
    Debug,
    Clone,
    Copy,
    Serialize,
    Deserialize,
    PartialEq,
    Eq,
    strum::Display,
    strum::EnumString,
    strum::VariantArray,
)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum ReasoningSummary {
    /// Let the provider choose the summary format.
    Auto,
    /// Short headline summaries.
    Concise,
    /// Longer summaries when the model emits them.
    Detailed,
}

/// An API key identifier, not a credential value.
///
/// Serialized slugs are a public storage contract. Environment aliases are
/// checked only when the primary variable is absent or is not valid Unicode.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    SerializeDisplay,
    DeserializeFromStr,
    strum::Display,
    strum::EnumString,
    strum::VariantArray,
)]
pub enum ApiKey {
    /// OpenRouter API key.
    #[strum(serialize = "openrouter")]
    OpenRouter,
    /// Anthropic API key.
    #[strum(serialize = "anthropic")]
    Anthropic,
    /// OpenAI API key.
    #[strum(serialize = "openai")]
    OpenAi,
    /// Mistral API key.
    #[strum(serialize = "mistral")]
    Mistral,
    /// ElevenLabs API key.
    #[strum(serialize = "elevenlabs")]
    ElevenLabs,
    /// Meshy API key.
    #[strum(serialize = "meshy")]
    Meshy,
    /// Tripo API key.
    #[strum(serialize = "tripo")]
    Tripo,
    /// Gemini API key.
    #[strum(serialize = "gemini")]
    Gemini,
    /// Fal API key.
    #[strum(serialize = "fal")]
    Fal,
    /// Runway API key.
    #[strum(serialize = "runway")]
    Runway,
    /// Kling API key.
    #[strum(serialize = "kling")]
    Kling,
    /// Black Forest Labs API key.
    #[strum(serialize = "bfl")]
    Bfl,
    /// Moonshot API key.
    #[strum(serialize = "moonshot")]
    Moonshot,
    /// Z.ai API key.
    #[strum(serialize = "zai")]
    Zai,
    /// Kimi Code API key.
    #[strum(serialize = "kimi-code")]
    KimiCode,
    /// Boundless API key.
    #[strum(serialize = "boundless")]
    Boundless,
    /// Venice API key.
    #[strum(serialize = "venice")]
    Venice,
    /// Groq API key.
    #[strum(serialize = "groq")]
    Groq,
    /// Together API key.
    #[strum(serialize = "together")]
    Together,
    /// Fireworks API key.
    #[strum(serialize = "fireworks")]
    Fireworks,
    /// DeepSeek API key.
    #[strum(serialize = "deepseek")]
    DeepSeek,
    /// SubQ API key.
    #[strum(serialize = "subq")]
    Subq,
    /// xAI API key.
    #[strum(serialize = "xai")]
    Xai,
    /// NVIDIA NIM API key.
    #[strum(serialize = "nvidia")]
    Nvidia,
    /// MiniMax API key.
    #[strum(serialize = "minimax")]
    MiniMax,
    /// MiniMax Token Plan subscription key.
    #[strum(serialize = "minimax-token-plan")]
    MiniMaxTokenPlan,
    /// Cerebras API key.
    #[strum(serialize = "cerebras")]
    Cerebras,
    /// Alibaba Cloud Model Studio (DashScope) API key.
    #[strum(serialize = "alibaba")]
    Alibaba,
    /// Alibaba Cloud Coding Plan subscription API key.
    #[strum(serialize = "alibaba-coding")]
    AlibabaCoding,
    /// Firecrawl API key.
    #[strum(serialize = "firecrawl")]
    Firecrawl,
}

impl ApiKey {
    /// Primary environment variable.
    pub const fn env_var(self) -> &'static str {
        match self {
            Self::OpenRouter => "OPENROUTER_API_KEY",
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::OpenAi => "OPENAI_API_KEY",
            Self::Mistral => "MISTRAL_API_KEY",
            Self::ElevenLabs => "ELEVENLABS_API_KEY",
            Self::Meshy => "MESHY_API_KEY",
            Self::Tripo => "TRIPO_API_KEY",
            Self::Gemini => "GEMINI_API_KEY",
            Self::Fal => "FAL_KEY",
            Self::Runway => "RUNWAYML_API_SECRET",
            Self::Kling => "KLING_API_KEY",
            Self::Bfl => "BFL_API_KEY",
            Self::Moonshot => "MOONSHOT_API_KEY",
            Self::Zai => "ZAI_API_KEY",
            Self::KimiCode => "KIMI_CODE_API_KEY",
            Self::Boundless => "BOUNDLESS_API_KEY",
            Self::Venice => "VENICE_API_KEY",
            Self::Groq => "GROQ_API_KEY",
            Self::Together => "TOGETHER_API_KEY",
            Self::Fireworks => "FIREWORKS_API_KEY",
            Self::DeepSeek => "DEEPSEEK_API_KEY",
            Self::Subq => "SUBQ_API_KEY",
            Self::Xai => "XAI_API_KEY",
            Self::Nvidia => "NVIDIA_API_KEY",
            Self::MiniMax => "MINIMAX_API_KEY",
            Self::MiniMaxTokenPlan => "MINIMAX_TOKEN_PLAN_API_KEY",
            Self::Cerebras => "CEREBRAS_API_KEY",
            Self::Alibaba => "DASHSCOPE_API_KEY",
            Self::AlibabaCoding => "ALIBABA_CODING_API_KEY",
            Self::Firecrawl => "FIRECRAWL_API_KEY",
        }
    }

    /// Accepted environment aliases, in lookup order.
    pub const fn env_aliases(self) -> &'static [&'static str] {
        match self {
            Self::Gemini => &["GOOGLE_API_KEY"],
            Self::Runway => &["RUNWAY_API_KEY"],
            Self::MiniMaxTokenPlan => &["MINIMAX_CODING_PLAN_API_KEY"],
            Self::Kling => &["KLINGAI_API_KEY"],
            Self::Alibaba => &["ALIBABA_API_KEY"],
            Self::AlibabaCoding => &["DASHSCOPE_CODING_API_KEY", "BAILIAN_CODING_PLAN_API_KEY"],
            _ => &[],
        }
    }

    /// Name shown to users.
    pub const fn human_readable_name(self) -> &'static str {
        match self {
            Self::OpenRouter => "OpenRouter",
            Self::Anthropic => "Anthropic",
            Self::OpenAi => "OpenAI",
            Self::Mistral => "Mistral",
            Self::ElevenLabs => "ElevenLabs",
            Self::Meshy => "Meshy",
            Self::Tripo => "Tripo",
            Self::Gemini => "Gemini",
            Self::Fal => "Fal",
            Self::Runway => "Runway",
            Self::Kling => "Kling",
            Self::Bfl => "Black Forest Labs",
            Self::Moonshot => "Moonshot",
            Self::Zai => "Z.ai",
            Self::KimiCode => "Kimi Code",
            Self::Boundless => "Boundless",
            Self::Venice => "Venice",
            Self::Groq => "Groq",
            Self::Together => "Together",
            Self::Fireworks => "Fireworks",
            Self::DeepSeek => "DeepSeek",
            Self::Subq => "SubQ",
            Self::Xai => "xAI",
            Self::Nvidia => "NVIDIA",
            Self::MiniMax => "MiniMax",
            Self::MiniMaxTokenPlan => "MiniMax Token Plan",
            Self::Cerebras => "Cerebras",
            Self::Alibaba => "Alibaba",
            Self::AlibabaCoding => "Alibaba Coding",
            Self::Firecrawl => "Firecrawl",
        }
    }

    /// Read the primary variable, then aliases, retaining empty values.
    ///
    /// Callers decide whether an empty value is usable. An empty primary value
    /// prevents alias lookup, just as a successful environment lookup does.
    pub fn read_env(self) -> Option<String> {
        self.read_env_with(|name| std::env::var(name).ok())
    }

    fn read_env_with(self, mut lookup: impl FnMut(&str) -> Option<String>) -> Option<String> {
        std::iter::once(self.env_var())
            .chain(self.env_aliases().iter().copied())
            .find_map(&mut lookup)
    }
}

/// LLM backend variant. Used to route completion requests and select the
/// correct [`crate::llm::LlmProvider`] implementation from the registry.
#[derive(Debug, Clone, SerializeDisplay, DeserializeFromStr, PartialEq, Eq, Hash, Default)]
pub enum Provider {
    OpenRouter,
    #[default]
    Ollama,
    Anthropic,
    OpenAi,
    /// Mistral's API (`https://api.mistral.ai`).
    Mistral,
    /// Proxy to a remote Flash connect server (client-side use).
    Connect,
    /// A provider implemented by an application or third-party crate.
    ///
    /// Custom identifiers round-trip through model configuration, so providers
    /// do not need to claim compatibility with a built-in backend.
    Custom(String),
}

impl Provider {
    /// Hard-coded default model ID used when none is configured.
    ///
    /// | Provider     | Default Model                       |
    /// |--------------|-------------------------------------|
    /// | `OpenRouter` | `anthropic/claude-sonnet-4`         |
    /// | `Ollama`     | `qwen3:8b`                          |
    /// | `Anthropic`  | `claude-sonnet-4-20250514`          |
    /// | `OpenAi`     | `gpt-4.1`                           |
    /// | `Mistral`    | `mistral-medium-latest`             |
    /// | `Connect`    | `flashone-229b`                     |
    pub fn default_model(&self) -> &str {
        match self {
            Provider::OpenRouter => "anthropic/claude-sonnet-4",
            Provider::Ollama => "qwen3:8b",
            Provider::Anthropic => "claude-sonnet-4-20250514",
            Provider::OpenAi => "gpt-4.1",
            Provider::Mistral => "mistral-medium-latest",
            Provider::Connect => "flashone-229b",
            Provider::Custom(_) => "default",
        }
    }
}

impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenRouter => f.write_str("openrouter"),
            Self::Ollama => f.write_str("ollama"),
            Self::Anthropic => f.write_str("anthropic"),
            Self::OpenAi => f.write_str("openai"),
            Self::Mistral => f.write_str("mistral"),
            Self::Connect => f.write_str("connect"),
            Self::Custom(name) => f.write_str(name),
        }
    }
}

impl FromStr for Provider {
    type Err = ParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        if value.is_empty() || value.contains(':') || value.contains(',') {
            return Err(ParseError::new(format!("invalid provider: {value}")));
        }
        Ok(match value.to_ascii_lowercase().as_str() {
            "openrouter" => Self::OpenRouter,
            "ollama" => Self::Ollama,
            "anthropic" => Self::Anthropic,
            "openai" => Self::OpenAi,
            "mistral" => Self::Mistral,
            "connect" => Self::Connect,
            _ => Self::Custom(value.to_string()),
        })
    }
}

/// A model name with optional aliasing.
///
/// Strings like `"fast-gpt4, gpt-4.1"` parse to an `AliasedModel` where:
/// - `name = "fast-gpt4"` — used in config and display
/// - `real_name = Some("gpt-4.1")` — resolved when building API requests
///
/// If no comma is present, `real_name` is `None` and both fields are identical.
#[derive(Debug, Clone, PartialEq, Eq, Hash, SerializeDisplay, DeserializeFromStr)]
pub struct AliasedModel {
    /// Display / config name (may be a user-defined alias).
    pub name: String,
    /// Actual model ID sent to the API if this is an alias, otherwise `None`.
    pub real_name: Option<String>,
}

impl AliasedModel {
    /// The name used when probing provider capabilities (e.g. context window lookup).
    pub fn capability_name(&self) -> &str {
        self.real_name.as_deref().unwrap_or(&self.name)
    }
}

impl FromStr for AliasedModel {
    type Err = ParseError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let (name, real_name) = if let Some((alias, real)) = s.split_once(',') {
            (alias.trim().to_string(), Some(real.trim().to_string()))
        } else {
            (s.trim().to_string(), None)
        };
        if name.is_empty() {
            return Err(ParseError::new("model name cannot be empty"));
        }
        if matches!(&real_name, Some(real) if real.is_empty()) {
            return Err(ParseError::new("real model name cannot be empty"));
        }
        Ok(AliasedModel { name, real_name })
    }
}

impl fmt::Display for AliasedModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.real_name {
            Some(real) => write!(f, "{},{}", self.name, real),
            None => write!(f, "{}", self.name),
        }
    }
}

/// Fully-qualified model identifier combining a backend [`Provider`] with an [`AliasedModel`].
///
/// String format: `"provider:name"` (e.g. `"openrouter:anthropic/claude-sonnet-4-20250514"`).
/// Parses bidirectionally via `FromStr` / `Display`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, SerializeDisplay, DeserializeFromStr)]
pub struct Model {
    pub provider: Provider,
    pub model: AliasedModel,
}

impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.provider, self.model)
    }
}

impl FromStr for Model {
    type Err = ParseError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let (provider_str, model_part) = s.split_once(':').ok_or_else(|| {
            ParseError::new(format!(
                "Invalid model format '{}': expected 'provider:name'",
                s
            ))
        })?;
        let provider: Provider = provider_str.parse().map_err(|_| {
            ParseError::new(format!(
                "Unknown provider '{}' in model string",
                provider_str
            ))
        })?;

        let model: AliasedModel = model_part.parse()?;

        Ok(Model { provider, model })
    }
}

impl Model {
    /// Returns the display/config name of the model.
    pub fn name(&self) -> &str {
        &self.model.name
    }

    /// Returns the resolved name used for capability lookups. If this is an alias,
    /// returns the real underlying model name; otherwise returns the display name.
    pub fn capability_name(&self) -> &str {
        self.model.capability_name()
    }

    /// Whether this model belongs to the Gemini family.
    pub fn is_gemini(&self) -> bool {
        if matches!(&self.provider, Provider::Custom(name) if name.eq_ignore_ascii_case("gemini")) {
            return true;
        }
        let slug = self.capability_name().trim_start_matches('~');
        let name = slug.rsplit('/').next().unwrap_or(slug);
        name.to_ascii_lowercase().starts_with("gemini")
    }
}

/// Extended sampling parameters beyond just temperature.
///
/// All fields are optional; unset fields use the model's default.
/// Serialises to a flat TOML table. Merge via [`merge`](Self::merge).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Sampling temperature (0.0–2.0). Lower values make output more deterministic; higher values increase creativity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<Decimal>,
    /// Nucleus sampling threshold (0.0–1.0). Only tokens within the top-p probability mass are considered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<Decimal>,
    /// Hard cutoff: only sample from the K most likely next tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Dynamic minimum probability filter (0.0–1.0). Tokens below this absolute probability are excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<Decimal>,
    /// Additive penalty for tokens already present in the output (-2.0 to 2.0). Positive values discourage repetition of seen tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<Decimal>,
    /// Multiplicative penalty on repeated tokens (1.0–2.0). Values above 1.0 make repeated tokens less likely.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<Decimal>,
}

// ---------------------------------------------------------------------------
// Provider Preferences
// ---------------------------------------------------------------------------

/// Quantization level for model weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Quantization {
    Bf16,
    Fp16,
    Fp32,
    Fp8,
    Int4,
    Int8,
    /// The provider does not disclose the quantization level.
    Unknown,
    /// Catch-all for additional quantization levels.
    #[serde(untagged)]
    Other(String),
}

/// How to sort provider candidates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderSort {
    Price,
    Throughput,
    Latency,
}

/// Provider-level routing preferences (OpenRouter extension).
///
/// Controls which inference providers are selected and how they are ranked.
/// See <https://openrouter.ai/docs/features/provider-routing>.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProviderPreferences {
    /// Preferred provider ordering (e.g. `["DeepInfra", "Together"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    /// Allowed provider whitelist (e.g. `["google-vertex/global"]`). Empty means any provider.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub only: Vec<String>,
    /// Allowed quantization levels. Empty means no filter.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quantizations: Vec<Quantization>,
    /// Whether to fall back to other providers if preferred ones are unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    /// Only route to providers that support all request parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_parameters: Option<bool>,
    /// Opt out of provider-level data collection (`"deny"` to opt out).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<String>,
    /// Only route to endpoints with zero data retention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zdr: Option<bool>,
    /// Sort providers by this criterion before selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sort: Option<ProviderSort>,
    /// Providers to exclude from routing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignore: Vec<String>,
}

impl SamplingParams {
    /// Override `self` with values from `other`, keeping `self`'s value when
    /// `other` has a field set to `None`. Useful for profile layering.
    ///
    /// The semantics are simple: for each field, if `other` has a `Some` value it
    /// wins; otherwise `self`'s value (if any) is retained. This makes it ideal
    /// for stacking an overlay profile on top of a base profile — the overlay
    /// only changes what it explicitly sets.
    pub fn merge(&self, other: &Self) -> Self {
        Self {
            temperature: other.temperature.or(self.temperature),
            top_p: other.top_p.or(self.top_p),
            top_k: other.top_k.or(self.top_k),
            min_p: other.min_p.or(self.min_p),
            presence_penalty: other.presence_penalty.or(self.presence_penalty),
            repetition_penalty: other.repetition_penalty.or(self.repetition_penalty),
        }
    }
}

impl fmt::Display for SamplingParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut params = Vec::new();
        if let Some(t) = self.temperature {
            params.push(format!("t={}", t));
        }
        if let Some(top_p) = self.top_p {
            params.push(format!("top_p={}", top_p));
        }
        if let Some(top_k) = self.top_k {
            params.push(format!("top_k={}", top_k));
        }
        if let Some(min_p) = self.min_p {
            params.push(format!("min_p={}", min_p));
        }
        if let Some(pp) = self.presence_penalty {
            params.push(format!("p_penalty={}", pp));
        }
        if let Some(rp) = self.repetition_penalty {
            params.push(format!("r_penalty={}", rp));
        }
        if params.is_empty() {
            write!(f, "(none)")
        } else {
            write!(f, "{}", params.join(", "))
        }
    }
}

/// Complete LLM configuration for an agent turn.
///
/// Passed to [`LlmProvider::complete`](crate::llm::LlmProvider::complete)
/// and cloned into each `Started` event so listeners know the current config.
#[derive(Debug, Clone)]
pub struct AgentLlmConfig {
    /// The model to use for this turn (includes provider prefix).
    pub model: Model,
    /// Maximum output tokens. If `None`, the provider decides.
    pub max_tokens: Option<u32>,
    /// Whether reasoning/thinking mode is enabled.
    pub reasoning: ReasoningLevel,
    /// Reasoning summary style for providers that support summary selection.
    /// `None` uses the provider default.
    pub reasoning_summary: Option<ReasoningSummary>,
    /// Extended sampling parameters (temperature, top_p, penalties).
    pub sampling: SamplingParams,
    /// Opaque user identifier for per-user tracking in provider dashboards.
    pub user: Option<String>,
    /// Provider routing preferences (used by OpenRouter).
    pub provider_preferences: Option<ProviderPreferences>,
    /// Stable conversation identifier for provider cache routing.
    pub session_id: Option<SessionId>,
}

impl AgentLlmConfig {
    /// Create a default LLM configuration. Use `with_model()` to set the model.
    pub fn new(model: Model) -> Self {
        Self {
            model,
            max_tokens: None,
            reasoning: ReasoningLevel::Off,
            reasoning_summary: None,
            sampling: SamplingParams::default(),
            user: None,
            provider_preferences: None,
            session_id: None,
        }
    }

    /// Set the user identifier for per-user tracking in provider dashboards.
    pub fn with_user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }

    /// Set the reasoning/thinking effort level.
    pub fn with_reasoning(mut self, level: ReasoningLevel) -> Self {
        self.reasoning = level;
        self
    }

    /// Set the reasoning summary style for providers that support summary selection.
    pub fn with_reasoning_summary(mut self, summary: ReasoningSummary) -> Self {
        self.reasoning_summary = Some(summary);
        self
    }

    /// Set provider routing preferences (used by OpenRouter).
    pub fn with_provider_preferences(mut self, prefs: ProviderPreferences) -> Self {
        self.provider_preferences = Some(prefs);
        self
    }

    /// Set the stable conversation identifier used for provider cache routing.
    pub fn with_session_id(mut self, session_id: impl Into<SessionId>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    /// Swap in a different model while preserving all other parameters.
    pub fn with_model(&self, model: Model) -> Self {
        Self {
            model,
            ..self.clone()
        }
    }
}

impl fmt::Display for AgentLlmConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.sampling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn api_key_contract() {
        use strum::VariantArray;

        // Keep this literal table independent of the implementation.
        let expected = [
            (
                ApiKey::OpenRouter,
                "openrouter",
                "OPENROUTER_API_KEY",
                &[][..],
                "OpenRouter",
            ),
            (
                ApiKey::Anthropic,
                "anthropic",
                "ANTHROPIC_API_KEY",
                &[][..],
                "Anthropic",
            ),
            (
                ApiKey::OpenAi,
                "openai",
                "OPENAI_API_KEY",
                &[][..],
                "OpenAI",
            ),
            (
                ApiKey::Mistral,
                "mistral",
                "MISTRAL_API_KEY",
                &[][..],
                "Mistral",
            ),
            (
                ApiKey::ElevenLabs,
                "elevenlabs",
                "ELEVENLABS_API_KEY",
                &[][..],
                "ElevenLabs",
            ),
            (ApiKey::Meshy, "meshy", "MESHY_API_KEY", &[][..], "Meshy"),
            (ApiKey::Tripo, "tripo", "TRIPO_API_KEY", &[][..], "Tripo"),
            (
                ApiKey::Gemini,
                "gemini",
                "GEMINI_API_KEY",
                &["GOOGLE_API_KEY"][..],
                "Gemini",
            ),
            (ApiKey::Fal, "fal", "FAL_KEY", &[][..], "Fal"),
            (
                ApiKey::Runway,
                "runway",
                "RUNWAYML_API_SECRET",
                &["RUNWAY_API_KEY"][..],
                "Runway",
            ),
            (
                ApiKey::Kling,
                "kling",
                "KLING_API_KEY",
                &["KLINGAI_API_KEY"][..],
                "Kling",
            ),
            (
                ApiKey::Bfl,
                "bfl",
                "BFL_API_KEY",
                &[][..],
                "Black Forest Labs",
            ),
            (
                ApiKey::Moonshot,
                "moonshot",
                "MOONSHOT_API_KEY",
                &[][..],
                "Moonshot",
            ),
            (ApiKey::Zai, "zai", "ZAI_API_KEY", &[][..], "Z.ai"),
            (
                ApiKey::KimiCode,
                "kimi-code",
                "KIMI_CODE_API_KEY",
                &[][..],
                "Kimi Code",
            ),
            (
                ApiKey::Boundless,
                "boundless",
                "BOUNDLESS_API_KEY",
                &[][..],
                "Boundless",
            ),
            (
                ApiKey::Venice,
                "venice",
                "VENICE_API_KEY",
                &[][..],
                "Venice",
            ),
            (ApiKey::Groq, "groq", "GROQ_API_KEY", &[][..], "Groq"),
            (
                ApiKey::Together,
                "together",
                "TOGETHER_API_KEY",
                &[][..],
                "Together",
            ),
            (
                ApiKey::Fireworks,
                "fireworks",
                "FIREWORKS_API_KEY",
                &[][..],
                "Fireworks",
            ),
            (
                ApiKey::DeepSeek,
                "deepseek",
                "DEEPSEEK_API_KEY",
                &[][..],
                "DeepSeek",
            ),
            (ApiKey::Subq, "subq", "SUBQ_API_KEY", &[][..], "SubQ"),
            (ApiKey::Xai, "xai", "XAI_API_KEY", &[][..], "xAI"),
            (
                ApiKey::Nvidia,
                "nvidia",
                "NVIDIA_API_KEY",
                &[][..],
                "NVIDIA",
            ),
            (
                ApiKey::MiniMax,
                "minimax",
                "MINIMAX_API_KEY",
                &[][..],
                "MiniMax",
            ),
            (
                ApiKey::MiniMaxTokenPlan,
                "minimax-token-plan",
                "MINIMAX_TOKEN_PLAN_API_KEY",
                &["MINIMAX_CODING_PLAN_API_KEY"][..],
                "MiniMax Token Plan",
            ),
            (
                ApiKey::Cerebras,
                "cerebras",
                "CEREBRAS_API_KEY",
                &[][..],
                "Cerebras",
            ),
            (
                ApiKey::Alibaba,
                "alibaba",
                "DASHSCOPE_API_KEY",
                &["ALIBABA_API_KEY"][..],
                "Alibaba",
            ),
            (
                ApiKey::AlibabaCoding,
                "alibaba-coding",
                "ALIBABA_CODING_API_KEY",
                &["DASHSCOPE_CODING_API_KEY", "BAILIAN_CODING_PLAN_API_KEY"][..],
                "Alibaba Coding",
            ),
            (
                ApiKey::Firecrawl,
                "firecrawl",
                "FIRECRAWL_API_KEY",
                &[][..],
                "Firecrawl",
            ),
        ];
        assert_eq!(ApiKey::VARIANTS.len(), expected.len());
        for (key, slug, env, aliases, name) in expected {
            assert_eq!(key.to_string(), slug);
            assert_eq!(slug.parse::<ApiKey>().unwrap(), key);
            assert_eq!(serde_json::to_value(key).unwrap(), slug);
            assert_eq!(
                serde_json::from_value::<ApiKey>(serde_json::json!(slug)).unwrap(),
                key
            );
            assert_eq!(key.env_var(), env);
            assert_eq!(key.env_aliases(), aliases);
            assert_eq!(key.human_readable_name(), name);
            assert!(ApiKey::VARIANTS.contains(&key));
        }
    }

    #[test]
    fn api_key_environment_lookup_preserves_precedence_and_empty_values() {
        for primary in [Some("primary"), Some(""), None] {
            let mut names = Vec::new();
            let value = ApiKey::Gemini.read_env_with(|name| {
                names.push(name.to_owned());
                match name {
                    "GEMINI_API_KEY" => primary.map(str::to_owned),
                    "GOOGLE_API_KEY" => Some("alias".to_owned()),
                    _ => panic!("unexpected environment variable"),
                }
            });
            assert_eq!(value.as_deref(), Some(primary.unwrap_or("alias")));
            assert_eq!(names.len(), if primary.is_some() { 1 } else { 2 });
        }
        for key in <ApiKey as strum::VariantArray>::VARIANTS {
            assert_eq!(key.read_env_with(|_| None), None);
            let value = key.read_env_with(|name| {
                assert_eq!(name, key.env_var());
                Some("example-key".to_owned())
            });
            assert_eq!(value.as_deref(), Some("example-key"));
        }
    }

    #[test]
    fn model_strings_keep_their_serde_format_and_validation() {
        for raw in ["example-model", "fast,example-model"] {
            let model: AliasedModel = raw.parse().unwrap();
            assert_eq!(serde_json::to_value(&model).unwrap(), raw);
            assert_eq!(
                serde_json::from_value::<AliasedModel>(serde_json::json!(raw)).unwrap(),
                model
            );
        }
        for raw in ["openai:example-model", "my-provider:fast,example-model"] {
            let model: Model = raw.parse().unwrap();
            assert_eq!(serde_json::to_value(&model).unwrap(), raw);
            assert_eq!(
                serde_json::from_value::<Model>(serde_json::json!(raw)).unwrap(),
                model
            );
        }
        for raw in ["", ",example-model", "fast,"] {
            assert!(serde_json::from_value::<AliasedModel>(serde_json::json!(raw)).is_err());
        }
        for raw in [
            "",
            "example-model",
            "openai:",
            ":example-model",
            "openai:fast,",
        ] {
            assert!(serde_json::from_value::<Model>(serde_json::json!(raw)).is_err());
        }
    }

    #[test]
    fn providers_serialize_as_names_and_deserialize_through_the_parser() {
        for provider in [
            Provider::OpenRouter,
            Provider::Ollama,
            Provider::Anthropic,
            Provider::OpenAi,
            Provider::Mistral,
            Provider::Connect,
            Provider::Custom("my-provider".into()),
            Provider::Custom("MyProvider".into()),
        ] {
            let value = serde_json::to_value(&provider).unwrap();
            assert_eq!(value, provider.to_string());
            assert_eq!(serde_json::from_value::<Provider>(value).unwrap(), provider);
        }
        assert_eq!(
            serde_json::from_value::<Provider>(serde_json::json!(" OpenAI ")).unwrap(),
            Provider::OpenAi
        );
        for raw in ["", " ", "invalid:provider", "invalid,provider"] {
            assert!(serde_json::from_value::<Provider>(serde_json::json!(raw)).is_err());
        }
    }

    #[test]
    fn parse_model_round_trip() {
        let model: Model = "openrouter:anthropic/claude-sonnet-4".parse().unwrap();
        assert_eq!(model.provider, Provider::OpenRouter);
        assert_eq!(model.model.name, "anthropic/claude-sonnet-4");
        assert_eq!(model.to_string(), "openrouter:anthropic/claude-sonnet-4");
    }

    #[test]
    fn parse_aliased_model() {
        let aliased: AliasedModel = "fast, gpt-4.1".parse().unwrap();
        assert_eq!(aliased.name, "fast");
        assert_eq!(aliased.real_name.as_deref(), Some("gpt-4.1"));
        assert_eq!(aliased.capability_name(), "gpt-4.1");
    }

    #[test]
    fn is_gemini_matches_gemini_models_only() {
        for raw in [
            "openrouter:google/gemini-4-carbon",
            "openrouter:~google/gemini-4-carbon",
            "openrouter:alias, google/gemini-3.1-pro",
            "gemini:gemini-2.5-pro",
            "google:gemini-2.5-flash",
        ] {
            let model: Model = raw.parse().unwrap();
            assert!(model.is_gemini(), "{raw} should match Gemini");
        }
        for raw in [
            "openrouter:google/gemma-4-31b-it",
            "openrouter:anthropic/claude-sonnet-4",
            "openrouter:openai/gpt-6-luna",
            "ollama:test",
        ] {
            let model: Model = raw.parse().unwrap();
            assert!(!model.is_gemini(), "{raw} should not match Gemini");
        }
    }

    #[test]
    fn parse_model_rejects_empty_names() {
        assert!("ollama:".parse::<Model>().is_err());
        assert!("ollama:alias,".parse::<Model>().is_err());
        assert!("ollama:,real".parse::<Model>().is_err());
    }

    #[test]
    fn parse_model_invalid_format() {
        let result = "no-colon-here".parse::<Model>();
        assert!(result.is_err());
    }

    #[test]
    fn mistral_model_strings_pick_the_mistral_provider() {
        let model: Model = "mistral:mistral-medium-3-5".parse().unwrap();
        assert_eq!(model.provider, Provider::Mistral);
        assert_eq!(model.name(), "mistral-medium-3-5");
        assert_eq!(model.to_string(), "mistral:mistral-medium-3-5");
        assert_eq!("Mistral".parse::<Provider>().unwrap(), Provider::Mistral);
        let json = serde_json::to_string(&Provider::Mistral).unwrap();
        assert_eq!(json, "\"mistral\"");
    }

    #[test]
    fn parse_model_unknown_provider() {
        let model: Model = "foobar:some-model".parse().unwrap();
        assert_eq!(model.provider, Provider::Custom("foobar".into()));
    }

    #[test]
    fn custom_provider_round_trips() {
        let provider: Provider = "my-provider".parse().unwrap();
        assert_eq!(provider.to_string(), "my-provider");
        assert_eq!(provider, Provider::Custom("my-provider".into()));
    }

    #[test]
    fn sampling_params_merge() {
        let base = SamplingParams {
            top_p: Some(dec!(0.9)),
            top_k: Some(40),
            ..Default::default()
        };
        let overlay = SamplingParams {
            top_p: Some(dec!(0.8)),
            min_p: Some(dec!(0.05)),
            ..Default::default()
        };
        let merged = base.merge(&overlay);
        assert_eq!(merged.top_p, Some(dec!(0.8)));
        assert_eq!(merged.top_k, Some(40));
        assert_eq!(merged.min_p, Some(dec!(0.05)));
    }

    #[test]
    fn sampling_params_display_empty() {
        let params = SamplingParams::default();
        assert_eq!(params.to_string(), "(none)");
    }

    #[test]
    fn agent_llm_config_display() {
        let config = AgentLlmConfig {
            model: "ollama:qwen3:8b".parse().unwrap(),
            max_tokens: None,
            reasoning: ReasoningLevel::Off,
            reasoning_summary: None,
            sampling: SamplingParams {
                temperature: Some(dec!(0.7)),
                top_p: Some(dec!(0.9)),
                ..Default::default()
            },
            user: None,
            provider_preferences: None,
            session_id: None,
        };
        let display = config.to_string();
        assert!(display.contains("t=0.7"));
        assert!(display.contains("top_p=0.9"));
    }

    #[test]
    fn agent_llm_config_with_model() {
        let config = AgentLlmConfig {
            model: "ollama:test".parse().unwrap(),
            max_tokens: Some(1000),
            reasoning: ReasoningLevel::Medium,
            reasoning_summary: Some(ReasoningSummary::Concise),
            sampling: SamplingParams {
                temperature: Some(dec!(0.5)),
                ..Default::default()
            },
            user: None,
            provider_preferences: None,
            session_id: Some("example-session".parse().unwrap()),
        };
        let new_model: Model = "anthropic:claude-sonnet-4-20250514".parse().unwrap();
        let updated = config.with_model(new_model.clone());
        assert_eq!(updated.model, new_model);
        assert_eq!(updated.sampling.temperature, Some(dec!(0.5)));
        assert_eq!(updated.max_tokens, Some(1000));
        assert_eq!(updated.reasoning_summary, Some(ReasoningSummary::Concise));
        assert_eq!(
            updated.session_id.as_ref().map(SessionId::as_str),
            Some("example-session")
        );
    }

    #[test]
    fn provider_default_models() {
        assert!(!Provider::Ollama.default_model().is_empty());
        assert!(!Provider::OpenRouter.default_model().is_empty());
        assert!(!Provider::Anthropic.default_model().is_empty());
        assert!(!Provider::OpenAi.default_model().is_empty());
    }

    #[test]
    fn reasoning_level_variants() {
        assert!(!ReasoningLevel::Off.is_on());
        assert!(ReasoningLevel::Low.is_on());
        assert!(ReasoningLevel::Medium.is_on());
        assert!(ReasoningLevel::High.is_on());
    }

    #[test]
    fn reasoning_level_names_are_a_storage_contract() {
        use strum::VariantArray;

        let names: Vec<_> = ReasoningLevel::VARIANTS
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            names,
            ["off", "minimal", "low", "medium", "high", "xhigh", "max"]
        );
        for level in ReasoningLevel::VARIANTS {
            let json = serde_json::to_string(level).unwrap();
            assert_eq!(json, format!("\"{level}\""));
            assert_eq!(level.to_string().parse::<ReasoningLevel>().unwrap(), *level);
        }
    }

    #[test]
    fn reasoning_level_lower_steps_down_and_never_reaches_off() {
        use ReasoningLevel::*;
        assert_eq!(Max.lower(), Some(XHigh));
        assert_eq!(Medium.lower(), Some(Low));
        assert_eq!(Low.lower(), Some(Minimal));
        assert_eq!(Minimal.lower(), None);
        assert_eq!(Off.lower(), None);
    }

    #[test]
    fn reasoning_level_nearest_picks_closest_supported_level() {
        use ReasoningLevel::*;
        assert_eq!(Max.nearest([Low, Medium, High]), Some(High));
        assert_eq!(Minimal.nearest([Low, Medium, High]), Some(Low));
        assert_eq!(XHigh.nearest([Low, High, Max]), Some(High));
        assert_eq!(Medium.nearest([Low, High]), Some(Low));
        assert_eq!(Medium.nearest([]), None);
    }

    #[test]
    fn reasoning_level_on_deserialises_as_medium() {
        let level: ReasoningLevel = serde_json::from_str(r#""on""#).unwrap();
        assert_eq!(level, ReasoningLevel::Medium);
    }

    #[test]
    fn model_serde_round_trip() {
        let model: Model = "ollama:llama3.2".parse().unwrap();
        let json = serde_json::to_string(&model).unwrap();
        let deserialized: Model = serde_json::from_str(&json).unwrap();
        assert_eq!(model, deserialized);
    }

    #[test]
    fn reasoning_summary_names_round_trip() {
        use strum::VariantArray;

        let names: Vec<_> = ReasoningSummary::VARIANTS
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(names, ["auto", "concise", "detailed"]);
        for summary in ReasoningSummary::VARIANTS {
            let json = serde_json::to_string(summary).unwrap();
            assert_eq!(json, format!("\"{summary}\""));
            assert_eq!(
                summary.to_string().parse::<ReasoningSummary>().unwrap(),
                *summary
            );
            assert_eq!(
                serde_json::from_str::<ReasoningSummary>(&json).unwrap(),
                *summary
            );
        }
    }

    #[test]
    fn unknown_quantization_round_trip() {
        let quantization: Quantization = serde_json::from_str(r#""unknown""#).unwrap();
        assert_eq!(quantization, Quantization::Unknown);
        assert_eq!(
            serde_json::to_string(&quantization).unwrap(),
            r#""unknown""#
        );

        let quantization: Quantization = serde_json::from_str(r#""mxfp8""#).unwrap();
        assert_eq!(quantization, Quantization::Other("mxfp8".into()));
    }
}
