//! LLM wire types — request / response structures and the [`LlmProvider`] trait.
//!
//! This module defines everything needed to communicate with an LLM backend:
//! the provider trait, completion requests and responses, streaming events,
//! model capabilities, and multimodal support (audio, images, video).
//!
//! # Key types
//!
//! | Type | Role |
//! |------|------|
//! | [`LlmProvider`] | Trait implemented by each LLM backend (OpenRouter, Anthropic, Ollama…) |
//! | [`CompletionRequest`] | Single completion request sent to a provider |
//! | [`CompletionResponse`] | Non-streaming response wrapper |
//! | [`StreamEvent`] | Incremental events from the provider's stream |
//! | [`CompletionStream`] | Alias for `Pin<Box<dyn Stream<Item = Result<StreamEvent>>>>` |
//! | [`FinishReason`] | Why generation stopped (stop, length, tool_calls, content_filter) |
//! | [`ToolDefinition`] | OpenAI-compatible JSON schema for tool calling |
//! | [`ModelCapabilities`] | Feature flags (tool_calling, images, reasoning, audio…) |
//! | [`TokenUsage`] | Token consumption reported by the provider |
//! | [`Modality`] | Output modality: text, audio, or image |
//! | [`TtsRequest`], [`SttRequest`], [`VideoGenRequest`] | Multimodal operation requests |

use std::collections::{BTreeMap, HashMap};
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use serde_with::{DeserializeFromStr, SerializeDisplay};

use rust_decimal::Decimal;

use crate::message::{ContentPart, Message};
use crate::model::{
    AgentLlmConfig, Model, Provider, ProviderPreferences, ReasoningLevel, ReasoningSummary,
    SamplingParams,
};
use crate::session_id::SessionId;

/// OpenAI-compatible JSON schema for a tool exposed to the LLM.
///
/// Mirrors the structure sent in the `tools` array of chat completion requests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool name — must match the [`Tool::name`](crate::tool::Tool::name) implementation.
    pub name: String,
    /// Description shown to the model to help it decide when to call this tool.
    pub description: String,
    /// JSON Schema object describing the parameters this tool accepts.
    pub parameters: serde_json::Value,
    /// Kept out of the model's context until a tool named `tool_search`
    /// loads it. Sent as usual when the request has no such tool.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub deferred: bool,
    /// The group a deferred tool loads with, such as an app or an MCP
    /// server. Providers with hosted tool search show the model only the
    /// group's name and description until it loads the group's tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<ToolNamespace>,
}

/// A named group of deferred tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolNamespace {
    /// Letters, digits, `_` and `-` only, as the Responses API takes them.
    pub name: String,
    /// What the group's tools do, so the model knows when to load them.
    pub description: String,
}

/// A single completion request sent to an LLM provider.
///
/// This is the primary input type for [`LlmProvider::complete`]. The agent runtime
/// assembles this from the conversation history, active tools, and LLM config.
#[derive(Debug)]
pub struct CompletionRequest {
    /// Model to use (includes provider prefix).
    pub model: Model,
    /// Message history in wire format.
    pub messages: Vec<Message>,
    /// Tools available to the model in this turn.
    pub tools: Vec<ToolDefinition>,
    /// Maximum output tokens. If `None`, the provider decides.
    pub max_tokens: Option<u32>,
    /// Whether reasoning/thinking mode is enabled.
    pub reasoning: ReasoningLevel,
    /// Reasoning summary style for providers that support summary selection.
    /// `None` uses the provider default.
    pub reasoning_summary: Option<ReasoningSummary>,
    /// Sampling parameters (temperature, top_p, top_k, min_p, penalties).
    pub sampling: SamplingParams,
    /// Output modalities (e.g. text+audio, image). Empty means text-only.
    pub modalities: Vec<Modality>,
    /// Audio output configuration. Only used when modalities includes [`Modality::Audio`].
    pub audio_config: Option<AudioOutputConfig>,
    /// Image generation configuration. Only used when modalities includes [`Modality::Image`].
    pub image_config: Option<ImageGenConfig>,
    /// Opaque user identifier for per-user tracking in provider dashboards.
    pub user: Option<String>,
    /// Provider routing preferences (used by OpenRouter).
    pub provider_preferences: Option<ProviderPreferences>,
    /// Stable conversation identifier for provider cache routing.
    pub session_id: Option<SessionId>,
}

/// A provider-issued context window to replay without editing its contents.
#[derive(Debug, Clone)]
pub struct NativeCompaction {
    pub context: crate::ReasoningDetails,
    pub summary: String,
    pub usage: TokenUsage,
}

impl CompletionRequest {
    /// Whether any message carries audio.
    pub fn has_audio(&self) -> bool {
        self.messages
            .iter()
            .flat_map(|message| message.parts.iter().flatten())
            .any(|part| matches!(part, ContentPart::Audio { .. }))
    }

    /// Replace audio with a note, for a model that refuses requests carrying any.
    pub fn leave_out_audio(&mut self) {
        let parts = self
            .messages
            .iter_mut()
            .flat_map(|message| message.parts.iter_mut().flatten());

        for part in parts {
            if let ContentPart::Audio { filename, .. } = part {
                *part = ContentPart::Text {
                    text: format!("[Audio file {filename}: this model does not take audio.]"),
                };
            }
        }
    }

    /// Build a request with default settings and the supplied messages.
    pub fn new(model: Model, messages: Vec<Message>) -> Self {
        Self::from_config(&AgentLlmConfig::new(model), messages)
    }

    /// Keep the agent's session ID, routing, user and generation settings.
    ///
    /// ```
    /// use flashmind_types::{AgentLlmConfig, CompletionRequest, Message, SessionId};
    ///
    /// let session = SessionId::new();
    /// let llm = AgentLlmConfig::new("openrouter:example/model".parse()?)
    ///     .with_session_id(session);
    /// let request = CompletionRequest::from_config(&llm, vec![Message::user("Hello")]);
    /// assert_eq!(request.session_id, llm.session_id);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn from_config(config: &AgentLlmConfig, messages: Vec<Message>) -> Self {
        Self {
            model: config.model.clone(),
            messages,
            tools: Vec::new(),
            max_tokens: config.max_tokens,
            reasoning: config.reasoning,
            reasoning_summary: config.reasoning_summary,
            sampling: config.sampling.clone(),
            modalities: Vec::new(),
            audio_config: None,
            image_config: None,
            user: config.user.clone(),
            provider_preferences: config.provider_preferences.clone(),
            session_id: config.session_id.clone(),
        }
    }

    /// Use an existing session identity for this request.
    pub fn with_session_id(mut self, session_id: impl Into<SessionId>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    /// Set the reasoning summary style for providers that support summary selection.
    pub fn with_reasoning_summary(mut self, summary: ReasoningSummary) -> Self {
        self.reasoning_summary = Some(summary);
        self
    }
}

/// Why the LLM stopped generating (used in stream and non-stream responses).
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
#[strum(serialize_all = "snake_case")]
pub enum FinishReason {
    /// Natural stop token or end of response.
    Stop,
    /// Model requested one or more tool calls.
    ToolCalls,
    /// Hit `max_tokens` limit without natural stopping point.
    Length,
    /// Output was filtered by content policy.
    ContentFilter,
}

/// High-level category for filtering models by use-case.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    strum::Display,
    strum::EnumString,
    strum::VariantArray,
    SerializeDisplay,
    DeserializeFromStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum ModelCategory {
    /// General text chat / instruction-following.
    Chat,
    /// Can call tools.
    Tools,
    /// Advanced reasoning / chain-of-thought.
    Reasoning,
    /// Can accept images as input.
    Vision,
    /// Can accept documents as input.
    Documents,
    /// Accepts audio as input.
    #[strum(to_string = "audio_input", serialize = "audio-input")]
    AudioInput,
    /// Accepts video as input.
    #[strum(to_string = "video_input", serialize = "video-input")]
    VideoInput,
    /// Generates images from text.
    #[strum(to_string = "image_generation", serialize = "image")]
    ImageGeneration,
    /// Generates video.
    #[strum(to_string = "video_generation", serialize = "video")]
    VideoGeneration,
    /// Generates video from an image.
    #[strum(to_string = "image_to_video", serialize = "image-to-video")]
    ImageToVideo,
    /// Generates audio / text-to-speech.
    #[strum(to_string = "tts", serialize = "speech")]
    Tts,
    /// Speech-to-text transcription.
    #[strum(to_string = "stt", serialize = "transcribe")]
    Stt,
    /// Edits existing images.
    #[strum(to_string = "image_editing", serialize = "image-edit")]
    ImageEditing,
    /// Accepts style reference images.
    #[strum(to_string = "style_reference", serialize = "style-reference")]
    StyleReference,
    /// Generates 3D assets.
    #[strum(serialize = "3d")]
    ThreeD,
}

impl ModelCategory {
    /// Match explicit catalog categories or equivalent provider capability flags.
    pub fn matches(self, model: &ModelInfo) -> bool {
        let c = &model.capabilities;
        model.categories.contains(&self)
            || match self {
                Self::Tools => c.tool_calling,
                Self::Reasoning => c.reasoning,
                Self::Vision => c.images,
                Self::Documents => c.documents,
                Self::AudioInput => c.audio,
                Self::VideoInput => c.video,
                Self::ImageGeneration => c.image_generation,
                Self::VideoGeneration => c.video_generation,
                Self::Tts => c.audio_output,
                Self::ImageEditing => model.image.editing,
                Self::StyleReference => model.image.style_references == Some(true),
                Self::Chat | Self::ImageToVideo | Self::Stt | Self::ThreeD => false,
            }
    }
}

/// Billing unit for [`ModelPricing::image`].
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    strum::Display,
    strum::EnumString,
    Serialize,
    Deserialize,
)]
#[strum(serialize_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum ImagePriceUnit {
    /// Price per generated or edited output image at the model's default settings.
    #[default]
    Image,
    /// Price per output megapixel.
    Megapixel,
}

/// Pricing information for a model, including token, media, and caching rates.
///
/// Token costs are per-token in USD; media costs are per unit in USD. Use
/// [`TokenUsage::cost`] to compute the total cost of a request from token counts and pricing.
#[derive(Debug, Clone, Default)]
pub struct ModelPricing {
    /// Cost per input token (USD).
    pub prompt: Option<Decimal>,
    /// Cost per output token (USD).
    pub completion: Option<Decimal>,
    /// Cost per generated or edited image in USD, billed per [`image_unit`](Self::image_unit).
    pub image: Option<Decimal>,
    /// Billing unit for [`image`](Self::image).
    pub image_unit: ImagePriceUnit,
    /// Cost per second of output video in USD at the model's default resolution and audio setting.
    pub video_second: Option<Decimal>,
    /// Cost per cached input token read (USD).
    pub cache_read: Option<Decimal>,
    /// Cost per cache creation (write) input token (USD).
    pub cache_write: Option<Decimal>,
    /// Cost per input token written to a one-hour cache (USD), where it
    /// differs from `cache_write`.
    pub cache_write_1h: Option<Decimal>,
    /// The higher prices of a long prompt, where the model has them.
    pub long_prompt: Option<LongPromptPricing>,
    /// Published reference rates, which may differ from the provider's charges.
    pub reference: Option<ReferencePricing>,
}

/// What a request costs when its prompt is long.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LongPromptPricing {
    /// The most prompt tokens, cached ones included, at the normal prices.
    pub max_normal_tokens: u32,
    /// What every token price of a longer request is multiplied by.
    pub multiplier: Decimal,
}

/// Reference token rates from a separately identified source.
#[derive(Debug, Clone)]
pub struct ReferencePricing {
    /// Source of the reference rates.
    pub source: ReferencePricingSource,
    /// Reference input price per token in USD.
    pub prompt: Option<Decimal>,
    /// Reference output price per token in USD.
    pub completion: Option<Decimal>,
}

/// Source of a model's reference rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display)]
pub enum ReferencePricingSource {
    /// Prices published by OpenRouter.
    OpenRouter,
    /// Prices published by models.dev.
    #[strum(to_string = "models.dev")]
    ModelsDev,
}

/// Metadata about an available LLM model, including capabilities, pricing, and context window.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// Model ID used in API requests.
    pub id: String,
    /// Human-readable display name.
    pub name: Option<String>,
    /// Model creation time, when supplied by the provider.
    pub created_at: Option<DateTime<Utc>>,
    /// Context window size in tokens.
    pub context_length: Option<u32>,
    /// Maximum output tokens allowed.
    pub max_completion_tokens: Option<u32>,
    /// Capability flags.
    pub capabilities: ModelCapabilities,
    /// High-level categories (chat, vision, reasoning, etc.).
    pub categories: Vec<ModelCategory>,
    /// Per-token pricing.
    pub pricing: ModelPricing,
    /// Image-specific capability metadata from the provider.
    pub image: ImageModelCapabilities,
    /// Inputs a video generation model takes.
    pub video: VideoModelCapabilities,
}

impl ModelInfo {
    /// All reported categories and capability-based features, in catalog display order.
    pub fn features(&self) -> Vec<ModelCategory> {
        use strum::VariantArray;
        ModelCategory::VARIANTS
            .iter()
            .copied()
            .filter(|category| category.matches(self))
            .collect()
    }
}

/// Image capability metadata, when provided in a model catalog.
#[derive(Debug, Clone, Default)]
pub struct ImageModelCapabilities {
    /// Supports image editing.
    pub editing: bool,
    /// Whether style references are supported, if reported.
    pub style_references: Option<bool>,
    /// Maximum number of images for an edit, if reported.
    pub max_edit_images: Option<u32>,
    /// Provider-reported image options and their allowed values or ranges.
    pub parameters: BTreeMap<String, serde_json::Value>,
}

/// The inputs `generate_video` can send for a model. `None` means unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VideoModelCapabilities {
    /// Takes a `first_frame` image.
    pub first_frame: Option<bool>,
    /// Takes [`VideoGenRequest::input_references`].
    pub reference_images: Option<bool>,
    /// Most reference images with no other inputs, if the provider states it.
    pub max_reference_images: Option<u32>,
    /// Takes [`VideoGenRequest::audio_references`].
    pub audio_references: Option<bool>,
}

/// The most native local-correction artifact a model accepts for region-guided editing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageLocalEditMode {
    /// Transparent PNG annotation overlay (same dimensions as `images[0]`),
    /// sent via `markup` (for example OpenRouter `openai/gpt-image-2.6*`).
    Markup,
    /// Transparent PNG mask where alpha=0 pixels mark editable areas, sent via
    /// `mask` (for example OpenAI direct `gpt-image-*`).
    Mask,
    /// Clean base image (`image 1`) paired with a color-marked guide copy (`image 2`),
    /// supported universally as a fallback across image-editing models.
    Guide,
}

/// Native image editing capability profile for a `(Provider, model)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageEditProfile {
    /// Whether the provider/model supports editing existing images.
    pub supports_editing: bool,
    /// Most native local-correction artifact mode for region-guided editing.
    pub local_edit_mode: ImageLocalEditMode,
    /// Whether transparent PNG `markup` overlays are accepted.
    pub supports_markup: bool,
    /// Whether a `mask` image is accepted natively (or via provider passthrough).
    pub supports_mask: bool,
    /// Expected `image_edit_details[].format` for multi-turn edit continuity, if supported.
    pub edit_continuity_format: Option<&'static str>,
    /// Whether `aspect_ratio` is accepted on edits.
    pub supports_aspect_ratio: bool,
    /// Whether `resolution` or pixel `size` is accepted on edits.
    pub supports_resolution: bool,
    /// Whether `quality` is accepted on edits.
    pub supports_quality: bool,
    /// Whether `output_format` is accepted on edits.
    pub supports_output_format: bool,
}

impl ImageEditProfile {
    /// Returns the native image editing profile for `provider` and `model`.
    pub fn for_model(provider: &crate::model::Provider, model: &str) -> Self {
        match provider {
            crate::model::Provider::OpenRouter => {
                let supports_markup = model.starts_with("openai/gpt-image-2.6");
                let supports_mask = model == "black-forest-labs/flux-3-1-image";
                let edit_continuity_format = if model.starts_with("openai/gpt-image") {
                    Some("openai-images-v1")
                } else if model.starts_with("google/gemini-") {
                    Some("google-gemini-v1")
                } else {
                    None
                };
                let is_gemini = model.starts_with("google/gemini-");
                Self {
                    supports_editing: true,
                    local_edit_mode: if supports_markup {
                        ImageLocalEditMode::Markup
                    } else {
                        ImageLocalEditMode::Guide
                    },
                    supports_markup,
                    supports_mask,
                    edit_continuity_format,
                    supports_aspect_ratio: true,
                    supports_resolution: true,
                    supports_quality: !is_gemini,
                    supports_output_format: !is_gemini,
                }
            }
            crate::model::Provider::OpenAi => Self {
                supports_editing: true,
                local_edit_mode: ImageLocalEditMode::Mask,
                supports_markup: false,
                supports_mask: true,
                edit_continuity_format: None,
                supports_aspect_ratio: false,
                supports_resolution: true,
                supports_quality: true,
                supports_output_format: true,
            },
            crate::model::Provider::Custom(slug) => match slug.as_str() {
                "openai" => Self::for_model(&crate::model::Provider::OpenAi, model),
                "google" | "kling" => Self {
                    supports_editing: slug == "google" || model == "kling-4.0",
                    local_edit_mode: ImageLocalEditMode::Guide,
                    supports_markup: false,
                    supports_mask: false,
                    edit_continuity_format: None,
                    supports_aspect_ratio: true,
                    supports_resolution: true,
                    supports_quality: false,
                    supports_output_format: false,
                },
                "fal" => Self {
                    supports_editing: true,
                    local_edit_mode: ImageLocalEditMode::Guide,
                    supports_markup: false,
                    supports_mask: false,
                    edit_continuity_format: None,
                    supports_aspect_ratio: false,
                    supports_resolution: false,
                    supports_quality: false,
                    supports_output_format: true,
                },
                "venice" => Self {
                    supports_editing: true,
                    local_edit_mode: ImageLocalEditMode::Guide,
                    supports_markup: false,
                    supports_mask: false,
                    edit_continuity_format: None,
                    supports_aspect_ratio: true,
                    supports_resolution: true,
                    supports_quality: true,
                    supports_output_format: true,
                },
                "bfl" => {
                    let supports_mask = matches!(
                        model,
                        "flux-3.1-image" | "flux-pro-1.0-fill" | "flux-tools/erase-v1"
                    );
                    let supports_editing = !matches!(model, "flux-pro-1.1" | "flux-pro-1.1-ultra");
                    Self {
                        supports_editing,
                        local_edit_mode: ImageLocalEditMode::Guide,
                        supports_markup: false,
                        supports_mask,
                        edit_continuity_format: None,
                        supports_aspect_ratio: true,
                        supports_resolution: true,
                        supports_quality: model == "flux-3.1-image",
                        supports_output_format: true,
                    }
                }
                "zai" => Self {
                    supports_editing: false,
                    local_edit_mode: ImageLocalEditMode::Guide,
                    supports_markup: false,
                    supports_mask: false,
                    edit_continuity_format: None,
                    supports_aspect_ratio: false,
                    supports_resolution: false,
                    supports_quality: false,
                    supports_output_format: false,
                },
                _ => Self {
                    supports_editing: true,
                    local_edit_mode: ImageLocalEditMode::Guide,
                    supports_markup: false,
                    supports_mask: false,
                    edit_continuity_format: None,
                    supports_aspect_ratio: true,
                    supports_resolution: true,
                    supports_quality: true,
                    supports_output_format: true,
                },
            },
            _ => Self {
                supports_editing: true,
                local_edit_mode: ImageLocalEditMode::Guide,
                supports_markup: false,
                supports_mask: false,
                edit_continuity_format: None,
                supports_aspect_ratio: true,
                supports_resolution: true,
                supports_quality: true,
                supports_output_format: true,
            },
        }
    }

    /// Returns the nearest native square context crop side in
    /// `requested_side..=available_side` without altering output resolution.
    ///
    /// Prefers reported `resolution` tiers (`1024` pixels per `K`) and square
    /// `size` (`WxH`) values when present in `parameters`, falling back to
    /// model profile tiers otherwise. Honors `input_references.min_edge` and
    /// `max_pixels` hard input limits while treating output tiers as hints
    /// rather than upper bounds on input size.
    pub fn context_tile_side(
        provider: &Provider,
        model: &str,
        parameters: Option<&BTreeMap<String, serde_json::Value>>,
        requested_side: u32,
        available_side: u32,
    ) -> Option<u32> {
        if requested_side == 0 || requested_side > available_side {
            return None;
        }

        let mut min_side = requested_side;
        let mut max_side = available_side;
        let mut reported = Vec::new();

        if let Some(params) = parameters {
            let input_refs = params.get("input_references");
            if let Some(min_edge) = input_refs
                .and_then(|value| value.get("min_edge"))
                .or_else(|| params.get("min_edge"))
                .and_then(parse_parameter_u64)
            {
                let min_edge = u32::try_from(min_edge).ok()?;
                min_side = min_side.max(min_edge);
            }
            if let Some(max_pixels) = input_refs
                .and_then(|value| value.get("max_pixels"))
                .or_else(|| params.get("max_pixels"))
                .and_then(parse_parameter_u64)
            {
                let max_edge = u32::try_from(max_pixels.isqrt()).unwrap_or(u32::MAX);
                max_side = max_side.min(max_edge);
            }
            reported = reported_context_tile_tiers(params);
        }

        if min_side > max_side {
            return None;
        }

        let tiers = if reported.is_empty() {
            fallback_context_tile_tiers(provider, model)
        } else {
            reported.as_slice()
        };

        tiers
            .iter()
            .copied()
            .find(|&side| side >= min_side && side <= max_side)
            .or(Some(min_side))
    }
}

/// Feature flags describing what a model supports.
///
/// Defaults to all `false` via `#[derive(Default)]` — nothing is assumed.
/// Providers override these after inspecting the model's actual capabilities.
/// Use [`all()`](Self::all()) for a curated "full-featured text model" preset.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelCapabilities {
    /// Can invoke tools/function calling.
    pub tool_calling: bool,
    /// Can accept images as input (vision).
    pub images: bool,
    /// Can accept documents (PDFs, etc.) as input.
    pub documents: bool,
    /// Can accept video as input.
    pub video: bool,
    /// Can accept audio as input (speech-to-text).
    pub audio: bool,
    /// Supports extended chain-of-thought / reasoning mode.
    pub reasoning: bool,
    // Output capabilities
    /// Can generate audio output (text-to-speech inline).
    pub audio_output: bool,
    /// Can generate images as output.
    pub image_generation: bool,
    /// Can generate video as output.
    pub video_generation: bool,
}

impl ModelCapabilities {
    /// Derive high-level categories from capability flags.
    pub fn categories(&self) -> Vec<ModelCategory> {
        let mut cats = vec![ModelCategory::Chat];
        if self.reasoning {
            cats.push(ModelCategory::Reasoning);
        }
        if self.images {
            cats.push(ModelCategory::Vision);
        }
        if self.image_generation {
            cats.push(ModelCategory::ImageGeneration);
        }
        if self.audio_output {
            cats.push(ModelCategory::Tts);
        }
        if self.audio {
            cats.push(ModelCategory::Stt);
        }
        if self.video_generation {
            cats.push(ModelCategory::VideoGeneration);
        }
        if self.video {
            cats.push(ModelCategory::VideoInput);
        }
        cats
    }

    /// Curated "full-featured text model" capability preset.
    ///
    /// Enables common features (tool calling, vision, reasoning, audio input)
    /// but keeps output-generation capabilities (`audio_output`, `image_generation`,
    /// `video_generation`) disabled, as those require dedicated models.
    pub fn all() -> Self {
        Self {
            tool_calling: true,
            images: true,
            documents: true,
            video: false,
            audio: true,
            reasoning: true,
            audio_output: false,
            image_generation: false,
            video_generation: false,
        }
    }
}

/// Token usage counts for a single completion request or turn.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct TokenUsage {
    /// USD charged by the provider for this request, including discounts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billed_usd: Option<Decimal>,
    /// Model identifier returned with the provider's usage report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_model: Option<String>,
    /// Upstream that served the request, when a router reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Tokens consumed by the prompt (input messages).
    pub prompt_tokens: u32,
    /// Tokens generated by the model (output/response).
    pub completion_tokens: u32,
    /// Total tokens (prompt + completion).
    pub total_tokens: u32,
    /// Prompt tokens served from the provider's cache.
    pub cache_read_tokens: u32,
    /// Prompt tokens written to the provider's cache.
    pub cache_creation_tokens: u32,
    /// Tokens written to a one-hour cache, already counted in
    /// `cache_creation_tokens`. Zero when the provider does not report them.
    #[serde(default)]
    pub cache_creation_1h_tokens: u32,
    /// Output tokens spent on reasoning, already counted in `completion_tokens`.
    /// Zero when the provider does not report them.
    #[serde(default)]
    pub reasoning_tokens: u32,
}

impl TokenUsage {
    /// Return the provider charge when available, otherwise estimate from token prices.
    ///
    /// Non-cached input tokens are charged at the `prompt` rate, cached reads at
    /// `cache_read` (falling back to `prompt`), and cache writes at `cache_write`
    /// (falling back to `prompt`), or `cache_write_1h` where it is known. All
    /// prices rise for a prompt over `long_prompt`, so pass the usage of one
    /// request and not a sum. Returns `None` if pricing has no prompt or
    /// completion prices.
    pub fn cost(&self, pricing: &ModelPricing) -> Option<Decimal> {
        if let Some(cost) = self.billed_usd {
            return Some(cost);
        }

        let prompt_price = pricing.prompt?;
        let completion_price = pricing.completion?;
        let cache_read_price = pricing.cache_read.unwrap_or(prompt_price);
        let cache_write_price = pricing.cache_write.unwrap_or(prompt_price);
        let cache_write_1h_price = pricing.cache_write_1h.unwrap_or(cache_write_price);
        let multiplier = pricing
            .long_prompt
            .filter(|long| self.prompt_tokens > long.max_normal_tokens)
            .map_or(Decimal::ONE, |long| long.multiplier);

        let non_cached = self
            .prompt_tokens
            .saturating_sub(self.cache_read_tokens + self.cache_creation_tokens);

        let short_writes = self
            .cache_creation_tokens
            .saturating_sub(self.cache_creation_1h_tokens);

        Some(
            (Decimal::from(non_cached) * prompt_price
                + Decimal::from(self.completion_tokens) * completion_price
                + Decimal::from(self.cache_read_tokens) * cache_read_price
                + Decimal::from(short_writes) * cache_write_price
                + Decimal::from(self.cache_creation_1h_tokens) * cache_write_1h_price)
                * multiplier,
        )
    }
}

/// Non-streaming completion response wrapper.
#[derive(Debug, Clone)]
pub struct CompletionResponse {
    /// The assistant's response message.
    pub message: Message,
    /// Token usage for this completion.
    pub usage: TokenUsage,
    /// Why generation stopped.
    pub finish_reason: FinishReason,
}

/// Events emitted incrementally by the provider's stream.
///
/// Each variant corresponds to a server-side SSE/data-line event type.
/// Consumers assemble these into higher-level [`AgentEvent`](crate::event::AgentEvent)s.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// Incremental reasoning/chain-of-thought token.
    ReasoningDelta(String),
    /// Provider reasoning fragments, including signatures and encrypted state.
    ReasoningDetailsDelta(crate::ReasoningDetails),
    /// Incremental assistant text token.
    ContentDelta(String),
    /// The LLM started requesting a tool call at `index`.
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// Incremental JSON argument string for the tool at `index`.
    ToolCallDelta { index: usize, arguments: String },
    /// Token usage snapshot mid-stream (some providers emit this).
    Usage(TokenUsage),
    /// Incremental audio output chunk (raw PCM/MP3 bytes).
    AudioDelta { data: Vec<u8>, format: String },
    /// Out-of-band file delivered by the provider (e.g. generated image).
    FileAttachment {
        filename: String,
        media_type: String,
        data: Vec<u8>,
    },
    /// Stream has ended; payload is the final finish reason.
    Finished(FinishReason),
}

/// Type alias for a stream of completion events from an LLM provider.
///
/// The stream yields `StreamEvent`s (content deltas, tool calls, finish reasons) and is consumed by the agent loop.
pub type CompletionStream =
    Pin<Box<dyn Stream<Item = anyhow::Result<StreamEvent>> + Send + 'static>>;

/// A voice available for text-to-speech generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Voice {
    /// Unique voice identifier (e.g., `"alloy"`).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
}

/// Parameters for a text-to-speech request.
pub struct TtsRequest {
    /// TTS model identifier (e.g., `"tts-1"`).
    pub model: String,
    /// Text to synthesize into speech.
    pub input: String,
    /// Voice preset ID (e.g., `"alloy"`, `"echo"`).
    pub voice: String,
    /// Desired output audio format.
    pub response_format: AudioFormat,
}

/// Parameters for a speech-to-text (transcription) request.
pub struct SttRequest {
    /// STT model identifier (e.g., `"whisper-1"`).
    pub model: String,
    /// Raw audio bytes.
    pub audio: Vec<u8>,
    /// MIME type of the audio (e.g. "audio/mp3", "audio/wav").
    pub media_type: String,
    /// Optional language hint (ISO 639-1, e.g. "en").
    pub language: Option<String>,
}

/// Output audio format for TTS responses.
///
/// Serialises to lowercase strings matching common audio file extensions.
#[derive(
    Debug, Clone, Copy, Default, strum::EnumString, strum::Display, Serialize, Deserialize,
)]
#[strum(serialize_all = "lowercase")]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    /// MP3 — most widely supported, good compression.
    #[default]
    Mp3,
    /// WAV — uncompressed PCM, highest quality.
    Wav,
    /// Opus — efficient codec optimized for speech.
    Opus,
    /// AAC — Advanced Audio Coding, common in mobile ecosystems.
    Aac,
    /// FLAC — lossless compression.
    Flac,
}

/// Format of an audio file given to a model, from its MIME type or file extension.
///
/// ```
/// use flashmind_types::AudioInputFormat;
///
/// let format = AudioInputFormat::of_file("audio/x-m4a", "memo.m4a");
/// assert_eq!(format, Some(AudioInputFormat::M4a));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
#[strum(ascii_case_insensitive)]
pub enum AudioInputFormat {
    /// WAV.
    #[strum(
        to_string = "wav",
        serialize = "audio/wav",
        serialize = "audio/x-wav",
        serialize = "audio/wave",
        serialize = "audio/vnd.wave"
    )]
    Wav,
    /// MP3.
    #[strum(to_string = "mp3", serialize = "audio/mpeg", serialize = "audio/mp3")]
    Mp3,
    /// AAC in an MP4 container.
    #[strum(
        to_string = "m4a",
        serialize = "audio/mp4",
        serialize = "audio/m4a",
        serialize = "audio/x-m4a"
    )]
    M4a,
    /// Ogg, usually holding Opus.
    #[strum(
        to_string = "ogg",
        serialize = "oga",
        serialize = "opus",
        serialize = "audio/ogg",
        serialize = "audio/opus"
    )]
    Ogg,
    /// WebM. Its extension is left out: a `.webm` file is usually a video.
    #[strum(to_string = "audio/webm")]
    Webm,
    /// Bare AAC.
    #[strum(to_string = "aac", serialize = "audio/aac", serialize = "audio/x-aac")]
    Aac,
    /// FLAC.
    #[strum(
        to_string = "flac",
        serialize = "audio/flac",
        serialize = "audio/x-flac"
    )]
    Flac,
}

impl AudioInputFormat {
    /// The format of a file by its MIME type, or by its name's extension when the type is
    /// empty or generic. `None` when it is not a known audio format.
    pub fn of_file(media_type: &str, name: &str) -> Option<Self> {
        let media_type = media_type.split(';').next().unwrap_or_default().trim();

        if media_type.is_empty() || media_type == "application/octet-stream" {
            return name.rsplit_once('.')?.1.parse().ok();
        }

        media_type.parse().ok()
    }

    /// MIME type corresponding to the format.
    pub fn media_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Mp3 => "audio/mpeg",
            Self::M4a => "audio/mp4",
            Self::Ogg => "audio/ogg",
            Self::Webm => "audio/webm",
            Self::Aac => "audio/aac",
            Self::Flac => "audio/flac",
        }
    }

    /// Name of the format in an OpenAI-compatible `input_audio` part.
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::Webm => "webm",
            other => other.into(),
        }
    }

    /// Whether every major model that takes audio takes this format. OpenAI models refuse
    /// AAC and FLAC, and no catalog lists formats.
    pub fn widely_accepted(self) -> bool {
        !matches!(self, Self::Aac | Self::Flac)
    }
}

/// Output modality requested in a completion.
///
/// Multiple modalities can be requested simultaneously (e.g., text + audio).
/// An empty list means text-only output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, strum::Display)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum Modality {
    /// Plain text output (default when no modalities specified).
    Text,
    /// Inline audio output (real-time voice).
    Audio,
    /// Image output (generated during completion).
    Image,
}

/// Configuration for audio output in multimodal completions.
#[derive(Debug, Clone)]
pub struct AudioOutputConfig {
    /// Voice preset ID (e.g., `"alloy"`).
    pub voice: String,
    /// Output audio format.
    pub format: AudioFormat,
}

/// Configuration for image generation requests.
#[derive(Debug, Clone, Default)]
pub struct ImageGenConfig {
    /// Aspect ratio for the generated image (e.g., `"16:9"`).
    pub aspect_ratio: Option<String>,
    /// Absolute dimensions (e.g., `"1024x1024"`).
    pub size: Option<String>,
}

impl ImageGenConfig {
    /// Read an image file and return it as a `data:<mime>;base64,...` URI.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the image file on disk.
    ///
    /// # Returns
    ///
    /// A data URI string with auto-detected MIME type, or an I/O error if the file cannot be read.
    pub fn data_uri_from_path(path: &std::path::Path) -> std::io::Result<String> {
        let bytes = std::fs::read(path)?;
        let mime = mime_from_extension(path);
        Ok(Self::data_uri_from_bytes(&bytes, mime))
    }

    /// Encode raw bytes as a `data:<mime>;base64,...` URI.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Raw binary data (e.g., image file contents).
    /// * `mime` - MIME type string (e.g., `"image/png"`).
    ///
    /// # Returns
    ///
    /// A data URI string with the provided MIME type and base64-encoded payload.
    pub fn data_uri_from_bytes(bytes: &[u8], mime: &str) -> String {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
        format!("data:{mime};base64,{b64}")
    }
}

/// Infer MIME type from a file path's extension.
///
/// # Arguments
///
/// * `path` - File path whose extension is inspected.
///
/// # Returns
///
/// A static MIME type string corresponding to the extension, or `"application/octet-stream"`
/// if the extension is unrecognized or missing.
pub fn mime_from_extension(path: &std::path::Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("bmp") => "image/bmp",
        Some("svg") => "image/svg+xml",
        _ => "application/octet-stream",
    }
}

/// Image format requested from a provider.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    strum::Display,
    strum::EnumString,
)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum ImageOutputFormat {
    /// PNG image.
    Png,
    /// JPEG image.
    Jpeg,
    /// WebP image.
    Webp,
}

impl ImageOutputFormat {
    /// MIME type corresponding to the format.
    pub fn media_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
        }
    }
}

/// Parameters for generating an image via a generative model.
#[derive(Debug, Clone, Default)]
pub struct ImageGenRequest {
    /// Image generation model identifier.
    pub model: String,
    /// Text description of the desired image.
    pub prompt: String,
    /// Image dimensions (e.g., `"1024x1024"`).
    pub size: Option<String>,
    /// Aspect ratio (e.g., `"16:9"`).
    pub aspect_ratio: Option<String>,
    /// Quality preset (e.g., `"standard"`, `"hd"`).
    pub quality: Option<String>,
    /// Style preset (e.g., `"natural"`, `"vivid"`).
    pub style: Option<String>,
    /// Number of images to generate.
    pub n: Option<u32>,
    /// Reference images as URLs or data URIs.
    pub input_references: Vec<String>,
    /// Requested output format, if supported by the provider.
    pub output_format: Option<ImageOutputFormat>,
}

/// Coordinate scale (`0..=1000`) for [`EditBox`] region bounds.
pub const EDIT_BOX_SCALE: u16 = 1000;

/// Maximum number of [`EditBox`] regions accepted in one edit call.
pub const MAX_EDIT_BOXES: usize = 16;

/// Normalized `0..=1000` `[ymin, xmin, ymax, xmax]` region box on a base image
/// whose interior may change while pixels outside feathered bounds stay locked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditBox {
    /// Top edge (`0..=1000`, strictly less than `ymax`).
    pub ymin: u16,
    /// Left edge (`0..=1000`, strictly less than `xmax`).
    pub xmin: u16,
    /// Bottom edge (`0..=1000`, strictly greater than `ymin`).
    pub ymax: u16,
    /// Right edge (`0..=1000`, strictly greater than `xmin`).
    pub xmax: u16,
}

impl EditBox {
    /// Validates that coordinates lie within `0..=1000` and form a non-empty rectangle.
    pub fn validate(self, index: usize) -> Result<(), String> {
        if self.ymax > EDIT_BOX_SCALE || self.xmax > EDIT_BOX_SCALE {
            return Err(format!(
                "edit_boxes[{index}] coordinates must be between 0 and {EDIT_BOX_SCALE}."
            ));
        }

        if self.ymin >= self.ymax || self.xmin >= self.xmax {
            return Err(format!(
                "edit_boxes[{index}] must have ymin < ymax and xmin < xmax."
            ));
        }

        Ok(())
    }
}

impl std::fmt::Display for EditBox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}, {}, {}, {}]",
            self.ymin, self.xmin, self.ymax, self.xmax
        )
    }
}

impl std::str::FromStr for EditBox {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();

        if parts.len() != 4 {
            return Err("expected ymin,xmin,ymax,xmax (four integers in 0..=1000)".to_owned());
        }

        let parse_coord = |part: &str, name: &str| -> Result<u16, String> {
            part.parse::<u16>()
                .map_err(|_| format!("invalid {name} '{part}': expected integer in 0..=1000"))
        };
        let region = Self {
            ymin: parse_coord(parts[0], "ymin")?,
            xmin: parse_coord(parts[1], "xmin")?,
            ymax: parse_coord(parts[2], "ymax")?,
            xmax: parse_coord(parts[3], "xmax")?,
        };
        region.validate(0)?;
        Ok(region)
    }
}

/// Validates a slice of [`EditBox`] regions against [`MAX_EDIT_BOXES`] and `0..=1000` bounds.
pub fn validate_edit_boxes(boxes: &[EditBox]) -> Result<(), String> {
    if boxes.len() > MAX_EDIT_BOXES {
        return Err(format!("At most {MAX_EDIT_BOXES} edit_boxes are allowed."));
    }

    for (index, region) in boxes.iter().enumerate() {
        region.validate(index)?;
    }

    Ok(())
}

/// Composites `edited_bytes` onto `base_bytes` inside `boxes` (normalized `0..=1000`) with
/// padding and smoothstep feathering, keeping untouched pixels outside `boxes` identical
/// to `base_bytes`.
#[cfg(feature = "image-edit")]
#[cfg_attr(docsrs, doc(cfg(feature = "image-edit")))]
pub fn stitch_edit_boxes(
    base_bytes: &[u8],
    edited_bytes: &[u8],
    boxes: &[EditBox],
    output_format: Option<ImageOutputFormat>,
) -> anyhow::Result<(Vec<u8>, &'static str)> {
    use std::io::Cursor;

    use anyhow::Context;
    use image::{DynamicImage, ImageFormat, imageops::FilterType};

    validate_edit_boxes(boxes).map_err(anyhow::Error::msg)?;

    let base = image::load_from_memory(base_bytes)
        .context("could not decode base image for edit_boxes")?
        .to_rgba8();
    let (width, height) = base.dimensions();
    let edited_raw = image::load_from_memory(edited_bytes)
        .context("could not decode edited image for edit_boxes")?
        .to_rgba8();
    let edited = if edited_raw.dimensions() == (width, height) {
        edited_raw
    } else {
        image::imageops::resize(&edited_raw, width, height, FilterType::Lanczos3)
    };

    let max_dim = width.max(height) as f32;
    let pad = (max_dim * 0.025).max(8.0);
    let feather = (max_dim * 0.035).max(12.0);
    let scale = f32::from(EDIT_BOX_SCALE);

    struct PixelBounds {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    }

    let pixel_boxes: Vec<PixelBounds> = boxes
        .iter()
        .map(|b| PixelBounds {
            x0: (f32::from(b.xmin) / scale) * (width as f32) - pad,
            y0: (f32::from(b.ymin) / scale) * (height as f32) - pad,
            x1: (f32::from(b.xmax) / scale) * (width as f32) + pad,
            y1: (f32::from(b.ymax) / scale) * (height as f32) + pad,
        })
        .collect();

    let mut out = base;

    for (x, y, base_px) in out.enumerate_pixels_mut() {
        let fx = x as f32 + 0.5;
        let fy = y as f32 + 0.5;
        let mut alpha = 0.0_f32;

        for region in &pixel_boxes {
            let dx = (region.x0 - fx).max(0.0).max(fx - region.x1);
            let dy = (region.y0 - fy).max(0.0).max(fy - region.y1);
            let dist = dx.hypot(dy);

            if dist <= 0.0 {
                alpha = 1.0;
                break;
            }

            if dist < feather {
                let t = dist / feather;
                let smooth = 1.0 - t * t * (3.0 - 2.0 * t);
                alpha = alpha.max(smooth);
            }
        }

        if alpha <= 0.0 {
            continue;
        }

        let ed_px = edited.get_pixel(x, y);

        if alpha >= 1.0 {
            *base_px = *ed_px;
            continue;
        }

        for ch in 0..4 {
            let b = f32::from(base_px.0[ch]);
            let e = f32::from(ed_px.0[ch]);
            base_px.0[ch] = (b + (e - b) * alpha).round().clamp(0.0, 255.0) as u8;
        }
    }

    let chosen = output_format.unwrap_or(ImageOutputFormat::Png);
    let mut encoded = Vec::new();
    match chosen {
        ImageOutputFormat::Png => {
            out.write_to(&mut Cursor::new(&mut encoded), ImageFormat::Png)
                .context("could not encode stitched PNG")?;
            Ok((encoded, "image/png"))
        }
        ImageOutputFormat::Jpeg => {
            DynamicImage::ImageRgba8(out)
                .to_rgb8()
                .write_to(&mut Cursor::new(&mut encoded), ImageFormat::Jpeg)
                .context("could not encode stitched JPEG")?;
            Ok((encoded, "image/jpeg"))
        }
        ImageOutputFormat::Webp => {
            out.write_to(&mut Cursor::new(&mut encoded), ImageFormat::WebP)
                .context("could not encode stitched WebP")?;
            Ok((encoded, "image/webp"))
        }
    }
}

/// Encrypted provider state returned alongside a generated image and passed
/// back unchanged on a follow-up edit of that image for multi-turn continuity
/// (for example OpenAI `encrypted_edit_state` or Gemini `thoughtSignature`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageEditDetail {
    /// Entry type, e.g. `"image_edit.encrypted"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Provider state format, e.g. `"openai-images-v1"` or `"google-gemini-v1"`.
    pub format: String,
    /// Opaque provider state passed back unchanged.
    pub data: String,
    /// Optional provider identifier of the generation the state belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

/// Receives opaque continuity data immediately before the corresponding image.
pub type ImageEditReceiver = Arc<dyn Fn(Vec<ImageEditDetail>) + Send + Sync>;

/// Optional native provider controls for editing an image.
#[derive(Clone, Default)]
pub struct ImageEditOptions {
    /// Transparent PNG annotation overlay (same dimensions as `images[0]`) as a
    /// URL or data URI, guiding where an edit applies on models that support
    /// markup-guided editing (such as OpenRouter `openai/gpt-image-2.6*`).
    pub markup: Option<String>,
    /// Previous turn edit continuity state passed back unchanged alongside the
    /// edited image.
    pub image_edit_details: Vec<ImageEditDetail>,
    /// Receives provider state for the next edit, when available.
    pub on_details: Option<ImageEditReceiver>,
}

/// Parameters for editing one or more images.
#[derive(Debug, Clone, Default)]
pub struct ImageEditRequest {
    /// Provider model identifier.
    pub model: String,
    /// Instructions describing the edit.
    pub prompt: String,
    /// Input images as URLs or data URIs, beginning with the base image.
    pub images: Vec<String>,
    /// Output resolution tier.
    pub resolution: Option<String>,
    /// Output aspect ratio.
    pub aspect_ratio: Option<String>,
    /// Provider-specific quality tier.
    pub quality: Option<String>,
    /// Mask as a URL or data URI. Transparent pixels indicate editable areas.
    pub mask: Option<String>,
    /// Requested output format, if supported by the provider.
    pub output_format: Option<ImageOutputFormat>,
    /// Optional normalized `0..=1000` rectangles on `images[0]` whose interiors may change while
    /// untouched pixels outside feathered bounds stay locked to `images[0]`.
    pub edit_boxes: Vec<EditBox>,
}

/// Parameters for generating a video from text prompts or image frames.
#[derive(Debug, Clone)]
pub struct VideoGenRequest {
    /// Video generation model identifier.
    pub model: String,
    /// Text description of the desired video.
    pub description: String,
    /// Video resolution (e.g., `"720p"`, `"1080p"`).
    pub resolution: Option<String>,
    /// Aspect ratio (e.g., `"16:9"`).
    pub aspect_ratio: Option<String>,
    /// Duration in seconds.
    pub duration: Option<u32>,
    /// Whether to generate accompanying audio.
    pub generate_audio: Option<bool>,
    /// Image URLs for first/last frame (image-to-video).
    pub frame_images: Vec<FrameImage>,
    /// Reference image URLs for style guidance.
    pub input_references: Vec<String>,
    /// Reference videos as URLs or data URIs.
    pub video_references: Vec<String>,
    /// Audio to guide the video, as URLs or data URIs.
    pub audio_references: Vec<String>,
}

/// An image used as a frame reference in video generation.
#[derive(Debug, Clone)]
pub struct FrameImage {
    /// URL or data URI of the frame image.
    pub url: String,
    /// Frame position — `"first_frame"` or `"last_frame"`.
    pub frame_type: String,
}

/// Trait implemented by each LLM backend (OpenRouter, Anthropic, Ollama, etc.).
///
/// Providers are registered in a [`ProviderRegistry`] at startup and selected
/// per-turn based on the active model's [`Model::provider`](crate::model::Model::provider) field.
///
/// # Required method
///
/// Only [`complete`](Self::complete) is required — it returns a stream of [`StreamEvent`]s.
/// All other methods have default implementations suitable for simple providers.
///
/// # Concurrency
///
/// Implementations must be `Send + Sync` since they're shared via `Arc` across async tasks.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Human-readable name of this provider (for logs and error messages).
    fn name(&self) -> &str;

    /// Which [`crate::model::Provider`] variant this instance implements.
    fn provider(&self) -> Provider;

    /// Query credit balances when supported. Failure must not fail a completed turn.
    async fn credit_balance(&self) -> anyhow::Result<Option<crate::CreditBalance>> {
        Ok(None)
    }

    /// Query the provider for the context window size of `model`. Return `None`
    /// if the provider doesn't expose this information.
    async fn context_window(&self, _model: &Model) -> Option<u32> {
        None
    }

    /// Probe or return hard-coded capabilities for `model`. Used to detect features like reasoning or multimodal support.
    async fn capabilities(&self, _model: &Model) -> ModelCapabilities {
        ModelCapabilities {
            tool_calling: true,
            images: true,
            documents: true,
            video: false,
            audio: false,
            reasoning: false,
            ..Default::default()
        }
    }

    /// List models available from this provider. Return `None` if unsupported.
    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        None
    }

    /// The inputs of one video model. Use it when [`list_models`](Self::list_models)
    /// leaves them unknown: some providers publish them one model at a time.
    async fn video_capabilities(&self, model: &str) -> Option<VideoModelCapabilities> {
        let models = self.list_models().await?;
        models
            .into_iter()
            .find(|info| info.id == model)
            .map(|info| info.video)
    }

    /// Issue a completion request and return a stream of [`StreamEvent`]s.
    ///
    /// This is the core method that every provider must implement. The returned
    /// stream should yield incremental events (text deltas, tool calls, usage)
    /// and terminate with a [`StreamEvent::Finished`] event.
    fn complete(&self, request: CompletionRequest) -> CompletionStream;

    /// Whether the selected transport can replay this request's native checkpoints.
    fn supports_native_context(&self, _request: &CompletionRequest) -> bool {
        true
    }

    /// Compact using the provider's native API. `None` selects local summarization.
    async fn compact(
        &self,
        _request: CompletionRequest,
        _instructions: &str,
    ) -> anyhow::Result<Option<NativeCompaction>> {
        Ok(None)
    }

    /// Synthesise speech from text as a stream of [`StreamEvent::AudioDelta`] chunks,
    /// ending with [`StreamEvent::Finished`]. Consumers can play chunks as they arrive
    /// for real-time playback.
    fn text_to_speech(&self, _request: TtsRequest) -> CompletionStream {
        let name = self.name().to_string();
        Box::pin(futures_util::stream::once(async move {
            Err(anyhow::anyhow!(
                "Provider '{name}' does not support text-to-speech"
            ))
        }))
    }

    /// Transcribe audio to text. Returns a stream of [`StreamEvent::ContentDelta`] chunks,
    /// ending with [`StreamEvent::Finished`].
    fn transcribe(&self, _request: SttRequest) -> CompletionStream {
        let name = self.name().to_string();
        Box::pin(futures_util::stream::once(async move {
            Err(anyhow::anyhow!(
                "Provider '{name}' does not support speech-to-text"
            ))
        }))
    }

    /// List available voices for TTS. Return `None` if unsupported.
    async fn list_voices(&self, _model: &str) -> Option<Vec<Voice>> {
        None
    }

    /// Generate an image via a dedicated image API (e.g. GPT Image).
    /// Default implementation returns an error.
    fn generate_image(&self, _request: ImageGenRequest) -> CompletionStream {
        Box::pin(futures_util::stream::once(async move {
            Err(anyhow::anyhow!(
                "Provider does not support image generation"
            ))
        }))
    }

    /// Edit an existing image using a provider's image editing API.
    fn edit_image(&self, _request: ImageEditRequest) -> CompletionStream {
        Box::pin(futures_util::stream::once(async move {
            Err(anyhow::anyhow!("Provider does not support image editing"))
        }))
    }

    /// Edit with provider-specific controls, rejecting unsupported inputs before billing.
    fn edit_image_with_options(
        &self,
        request: ImageEditRequest,
        options: ImageEditOptions,
    ) -> CompletionStream {
        if options.markup.is_some() || !options.image_edit_details.is_empty() {
            return Box::pin(futures_util::stream::once(async {
                Err(anyhow::anyhow!(
                    "Provider does not support markup or image_edit_details"
                ))
            }));
        }
        self.edit_image(request)
    }

    /// Generate a video. Returns a stream that yields progress updates as
    /// [`StreamEvent::ContentDelta`] and the final video as [`StreamEvent::FileAttachment`].
    /// A provider that reports the charge yields it as `billed_usd` in a
    /// [`StreamEvent::Usage`], before the video.
    /// Default implementation returns an error.
    fn generate_video(&self, _request: VideoGenRequest) -> CompletionStream {
        Box::pin(futures_util::stream::once(async move {
            Err(anyhow::anyhow!(
                "Provider does not support video generation"
            ))
        }))
    }

    /// Update URL routing table (for providers like Ollama with multiple backends).
    fn update_routing(&self, _routing: &HashMap<String, String>) {}

    /// Wrap `self` in an `Arc<dyn LlmProvider>` for use with [`Agent`](crate) builders.
    fn into_arc(self) -> Arc<dyn LlmProvider>
    where
        Self: Sized + 'static,
    {
        Arc::new(self)
    }
}

/// Shared registry mapping each [`crate::model::Provider`] to its concrete instance.
///
/// Created once at startup via the CLI; cloned into every agent so they can
/// switch providers without reconnecting.
pub type ProviderRegistry = Arc<HashMap<Provider, Arc<dyn LlmProvider>>>;

fn parse_parameter_u64(value: &serde_json::Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|raw| raw.trim().parse().ok()))
}

fn parameter_values(param: &serde_json::Value) -> Option<&[serde_json::Value]> {
    param
        .get("values")
        .or_else(|| param.get("enum"))
        .and_then(serde_json::Value::as_array)
        .or_else(|| param.as_array())
        .map(Vec::as_slice)
}

fn parse_square_size(raw: &str) -> Option<u32> {
    let (width, height) = raw.trim().split_once(['x', 'X', '*'])?;
    let width: u32 = width.trim().parse().ok()?;
    let height: u32 = height.trim().parse().ok()?;
    (width > 0 && width == height).then_some(width)
}

fn parse_resolution_tier(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if let Some(k_raw) = trimmed.strip_suffix(['k', 'K']) {
        let factor: Decimal = k_raw.trim().parse().ok()?;
        if factor <= Decimal::ZERO {
            return None;
        }
        let pixels = factor.checked_mul(Decimal::from(1024_u32))?.round();
        return u32::try_from(pixels).ok().filter(|&side| side > 0);
    }
    let digits = trimmed
        .strip_suffix("sq")
        .or_else(|| trimmed.strip_suffix("SQ"))
        .unwrap_or(trimmed)
        .trim();
    digits
        .parse::<u32>()
        .ok()
        .filter(|&side| side > 0)
        .or_else(|| parse_square_size(trimmed))
}

fn reported_context_tile_tiers(params: &BTreeMap<String, serde_json::Value>) -> Vec<u32> {
    let mut tiers = Vec::new();
    if let Some(values) = params.get("resolution").and_then(parameter_values) {
        for value in values {
            let parsed = value
                .as_str()
                .and_then(parse_resolution_tier)
                .or_else(|| value.as_u64().and_then(|n| u32::try_from(n).ok()))
                .filter(|&side| side > 0);
            if let Some(side) = parsed {
                tiers.push(side);
            }
        }
    }
    if let Some(values) = params.get("size").and_then(parameter_values) {
        for value in values {
            if let Some(side) = value.as_str().and_then(parse_square_size) {
                tiers.push(side);
            }
        }
    }
    tiers.sort_unstable();
    tiers.dedup();
    tiers
}

fn fallback_context_tile_tiers(provider: &Provider, model: &str) -> &'static [u32] {
    const GENERIC: &[u32] = &[512, 1024, 2048, 4096];
    let model = model.trim();

    match provider {
        Provider::OpenRouter => match model {
            "qwen/qwen-image-3"
            | "qwen/qwen-image-3-pro"
            | "qwen/qwen-image-2.1-pro"
            | "qwen/qwen-image-2.1-turbo"
            | "x-ai/grok-imagine-image-2.0" => &[1024, 2048],
            "google/gemini-nano-banana-3"
            | "google/gemini-nano-banana-2.1"
            | "google/gemini-3-pro-image"
            | "minimax/minimax-h3-image"
            | "minimax/minimax-h3-image-highspeed" => &[1024, 2048, 4096],
            "google/gemini-3.1-flash-image" => &[512, 1024, 2048, 4096],
            "google/gemini-3.1-flash-lite-image"
            | "google/gemini-2.5-flash-image"
            | "openai/gpt-5.4-image-2" => &[1024],
            "black-forest-labs/flux-3-1-image" => &[1024, 1536, 2048, 2560, 3584, 4096],
            "black-forest-labs/flux-3-image" | "black-forest-labs/flux-3-image-klein" => {
                &[768, 1024, 1536, 2048, 4096]
            }
            "black-forest-labs/flux.2-pro"
            | "black-forest-labs/flux.2-max"
            | "black-forest-labs/flux.2-flex"
            | "black-forest-labs/flux.2-klein-4b" => &[1024, 2048],
            _ if model.starts_with("openai/gpt-image-") => &[1024],
            _ => GENERIC,
        },
        Provider::OpenAi => match model {
            "gpt-5.4-image-2" => &[1024],
            _ if model.starts_with("gpt-image-") => &[1024],
            _ => GENERIC,
        },
        Provider::Custom(slug) => match slug.as_str() {
            "openrouter" => fallback_context_tile_tiers(&Provider::OpenRouter, model),
            "openai" => fallback_context_tile_tiers(&Provider::OpenAi, model),
            "google" => match model {
                "gemini-nano-banana-3" | "gemini-nano-banana-2.1" | "gemini-3-pro-image" => {
                    &[1024, 2048, 4096]
                }
                "gemini-3.1-flash-image" => &[512, 1024, 2048, 4096],
                "gemini-3.1-flash-lite-image" | "gemini-2.5-flash-image" => &[1024],
                _ => GENERIC,
            },
            "kling" => match model {
                "kling-4.0" => &[2048, 4096, 8192],
                _ => GENERIC,
            },
            "alibaba" => match model {
                "qwen-image-3.5"
                | "qwen-image-3.0"
                | "qwen-image-3.0-pro"
                | "qwen-image-2.1-pro"
                | "qwen-image-2.1-turbo"
                | "qwen-image-2.0-pro"
                | "wan2.7-image" => &[1024, 2048],
                "wan2.7-image-pro" => &[1024, 2048, 4096],
                _ => GENERIC,
            },
            "xai" => match model {
                "grok-imagine-image" | "grok-imagine-image-2.0" => &[1024, 1536, 2048],
                _ => GENERIC,
            },
            "bfl" => match model {
                "flux-3.1-image" => &[1024, 2048, 4096],
                "flux-3-image" | "flux-3-image-klein" => &[768, 1024, 1536, 2048, 4096],
                "flux-2-pro" | "flux-2-max" | "flux-2-flex" | "flux-2-klein-4b"
                | "flux-2-klein-9b" | "flux-kontext-pro" | "flux-kontext-max" => &[1024, 2048],
                _ => GENERIC,
            },
            "fal" => match model {
                "alibaba/qwen-image-3.5/edit" | "fal-ai/flux-2" | "fal-ai/flux-2/edit" => {
                    &[1024, 2048]
                }
                _ => GENERIC,
            },
            "venice" => match model {
                "qwen-image-3-5-edit" => &[1024, 2048],
                "flux-3-1-image-fast" | "flux-3-1-image-fast-edit" => &[1024, 2048, 4096],
                _ => GENERIC,
            },
            "minimax" | "minimax-token-plan" => match model {
                "MiniMax-H3-Image" | "MiniMax-H3-Image-Highspeed" => &[1024, 2048, 4096],
                _ => GENERIC,
            },
            "runway" => match model {
                "gen4_image" | "gen4_image_turbo" => &[1024, 2048, 4096],
                _ => GENERIC,
            },
            _ => GENERIC,
        },
        _ => GENERIC,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_input_format_reads_types_then_names() {
        use AudioInputFormat::{Flac, M4a, Mp3, Ogg, Wav, Webm};

        for (media_type, name, format) in [
            ("audio/mpeg", "a", Some(Mp3)),
            ("audio/mp4", "a", Some(M4a)),
            ("audio/ogg; codecs=opus", "a", Some(Ogg)),
            ("audio/webm", "a.webm", Some(Webm)),
            ("", "A.WAV", Some(Wav)),
            ("application/octet-stream", "a.flac", Some(Flac)),
            ("", "a.webm", None),
            ("", "mp3", None),
            ("text/plain", "a.mp3", None),
        ] {
            assert_eq!(AudioInputFormat::of_file(media_type, name), format);
        }

        assert_eq!(M4a.wire_name(), "m4a");
        assert_eq!(Webm.wire_name(), "webm");
        assert!(M4a.widely_accepted() && !Flac.widely_accepted());
    }

    #[test]
    fn token_usage_without_reasoning_tokens_still_deserializes() {
        let usage: TokenUsage = serde_json::from_str(
            r#"{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"cache_read_tokens":0,"cache_creation_tokens":0}"#,
        )
        .unwrap();
        assert_eq!(usage.reasoning_tokens, 0);
    }

    #[test]
    fn cost_counts_one_hour_writes_and_long_prompts_at_their_own_prices() {
        let pricing = ModelPricing {
            prompt: Some(Decimal::from(4)),
            completion: Some(Decimal::from(20)),
            cache_read: Some(Decimal::ONE),
            cache_write: Some(Decimal::from(5)),
            cache_write_1h: Some(Decimal::from(8)),
            long_prompt: Some(LongPromptPricing {
                max_normal_tokens: 100,
                multiplier: Decimal::from(5),
            }),
            ..ModelPricing::default()
        };
        let usage = |prompt_tokens| TokenUsage {
            prompt_tokens,
            completion_tokens: 1,
            cache_read_tokens: 40,
            cache_creation_tokens: 30,
            cache_creation_1h_tokens: 10,
            ..TokenUsage::default()
        };
        // 30 uncached, 40 read, 20 written for five minutes, 10 for an hour.
        let normal = 30 * 4 + 40 + 20 * 5 + 10 * 8 + 20;
        assert_eq!(usage(100).cost(&pricing), Some(Decimal::from(normal)));
        assert_eq!(
            usage(101).cost(&pricing),
            Some(Decimal::from((normal + 4) * 5))
        );

        // Without a price of its own, a one-hour write costs what any write does.
        let one_rate = ModelPricing {
            cache_write_1h: None,
            long_prompt: None,
            ..pricing
        };
        assert_eq!(
            usage(100).cost(&one_rate),
            Some(Decimal::from(normal - 10 * 3))
        );
    }

    #[test]
    fn catalog_filters_keep_cli_spellings_and_category_aliases() {
        use strum::VariantArray;
        let canonical = [
            "chat",
            "tools",
            "reasoning",
            "vision",
            "documents",
            "audio_input",
            "video_input",
            "image_generation",
            "video_generation",
            "image_to_video",
            "tts",
            "stt",
            "image_editing",
            "style_reference",
            "3d",
        ];
        assert_eq!(ModelCategory::VARIANTS.len(), canonical.len());
        for (category, canonical) in ModelCategory::VARIANTS.iter().zip(canonical) {
            assert_eq!(category.to_string(), canonical);
            assert_eq!(
                serde_json::to_value(category).unwrap(),
                serde_json::json!(canonical)
            );
            assert_eq!(canonical.parse::<ModelCategory>().unwrap(), *category);
            assert_eq!(
                serde_json::from_value::<ModelCategory>(serde_json::json!(canonical)).unwrap(),
                *category
            );
        }
        for (slug, category) in [
            ("chat", ModelCategory::Chat),
            ("tools", ModelCategory::Tools),
            ("reasoning", ModelCategory::Reasoning),
            ("vision", ModelCategory::Vision),
            ("documents", ModelCategory::Documents),
            ("audio-input", ModelCategory::AudioInput),
            ("video-input", ModelCategory::VideoInput),
            ("image", ModelCategory::ImageGeneration),
            ("video", ModelCategory::VideoGeneration),
            ("image-to-video", ModelCategory::ImageToVideo),
            ("speech", ModelCategory::Tts),
            ("transcribe", ModelCategory::Stt),
            ("image-edit", ModelCategory::ImageEditing),
            ("style-reference", ModelCategory::StyleReference),
            ("image_generation", ModelCategory::ImageGeneration),
            ("video_generation", ModelCategory::VideoGeneration),
            ("image_to_video", ModelCategory::ImageToVideo),
            ("image_editing", ModelCategory::ImageEditing),
            ("tts", ModelCategory::Tts),
            ("stt", ModelCategory::Stt),
            ("video_input", ModelCategory::VideoInput),
            ("3d", ModelCategory::ThreeD),
        ] {
            assert_eq!(slug.parse::<ModelCategory>().unwrap(), category);
        }
        assert!("unknown".parse::<ModelCategory>().is_err());
    }

    #[test]
    fn catalog_filters_use_provider_capabilities_and_categories() {
        use strum::VariantArray;
        let mut model = ModelInfo {
            video: Default::default(),
            id: "example".into(),
            name: None,
            created_at: None,
            context_length: None,
            max_completion_tokens: None,
            categories: vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
            capabilities: Default::default(),
            pricing: Default::default(),
            image: Default::default(),
        };
        assert!(ModelCategory::VideoGeneration.matches(&model));
        assert!(ModelCategory::ImageToVideo.matches(&model));
        assert!(!ModelCategory::ImageGeneration.matches(&model));
        assert!(!ModelCategory::StyleReference.matches(&model));
        model.capabilities = ModelCapabilities {
            tool_calling: true,
            reasoning: true,
            images: true,
            documents: true,
            audio: true,
            video: true,
            image_generation: true,
            video_generation: true,
            audio_output: true,
        };
        model.image.editing = true;
        model.image.style_references = Some(true);
        model.categories.extend([
            ModelCategory::Chat,
            ModelCategory::Stt,
            ModelCategory::ThreeD,
        ]);
        assert_eq!(model.features(), ModelCategory::VARIANTS);
        model.image.style_references = Some(false);
        assert!(!ModelCategory::StyleReference.matches(&model));
    }

    #[test]
    fn three_d_category_round_trips() {
        assert_eq!(ModelCategory::ThreeD.to_string(), "3d");
        assert_eq!(
            "3d".parse::<ModelCategory>().unwrap(),
            ModelCategory::ThreeD
        );
    }

    #[test]
    fn requests_keep_the_sessions_config_and_identity() {
        use uuid::Uuid;

        let uuid = Uuid::new_v4();
        let mut config = AgentLlmConfig::new("openrouter:example/model".parse().unwrap())
            .with_session_id(uuid)
            .with_user("example-user")
            .with_reasoning(ReasoningLevel::Low)
            .with_reasoning_summary(ReasoningSummary::Concise)
            .with_provider_preferences(ProviderPreferences {
                zdr: Some(true),
                ..Default::default()
            });
        config.max_tokens = Some(100);
        config.sampling.temperature = Some(Decimal::ONE);
        let first = CompletionRequest::from_config(&config, vec![Message::user("hello")]);
        let second = CompletionRequest::from_config(&config, vec![Message::user("continue")]);
        assert_eq!(first.session_id, second.session_id);
        assert_eq!(
            first.session_id.as_ref().map(SessionId::as_str),
            Some(uuid.to_string().as_str())
        );
        assert_eq!(first.user, config.user);
        assert_eq!(first.reasoning, config.reasoning);
        assert_eq!(first.reasoning_summary, Some(ReasoningSummary::Concise));
        assert_eq!(first.max_tokens, config.max_tokens);
        assert_eq!(first.sampling.temperature, config.sampling.temperature);
        assert_eq!(first.provider_preferences.unwrap().zdr, Some(true));

        let one_off = CompletionRequest::new(config.model.clone(), vec![Message::user("hello")]);
        assert!(one_off.session_id.is_none());
        assert!(one_off.reasoning_summary.is_none());
        let one_off = one_off
            .with_session_id(uuid)
            .with_reasoning_summary(ReasoningSummary::Detailed);
        assert_eq!(one_off.session_id, second.session_id);
        assert_eq!(one_off.reasoning_summary, Some(ReasoningSummary::Detailed));
    }
    use crate::event::TurnUsage;

    #[test]
    fn token_usage_from_turn_usage() {
        let turn = TurnUsage {
            prompt_tokens: 100,
            completion_tokens: 50,
            ..TurnUsage::default()
        };
        let token: TokenUsage = turn.into();
        assert_eq!(token.prompt_tokens, 100);
        assert_eq!(token.completion_tokens, 50);
        assert_eq!(token.total_tokens, 150);
    }

    #[test]
    fn token_usage_default_is_zero() {
        let usage = TokenUsage::default();
        assert_eq!(usage.total_tokens, 0);
    }

    #[test]
    fn model_capabilities_all() {
        let caps = ModelCapabilities::all();
        assert!(caps.tool_calling);
        assert!(caps.images);
        assert!(caps.reasoning);
    }

    #[test]
    fn model_capabilities_default_is_conservative() {
        let caps = ModelCapabilities::default();
        assert!(!caps.tool_calling);
        assert!(!caps.reasoning);
    }

    #[test]
    fn finish_reason_display() {
        assert_eq!(FinishReason::Stop.to_string(), "stop");
        assert_eq!(FinishReason::ToolCalls.to_string(), "tool_calls");
        assert_eq!(FinishReason::Length.to_string(), "length");
    }

    #[test]
    fn finish_reason_from_str() {
        let stop: FinishReason = "stop".parse().unwrap();
        assert_eq!(stop, FinishReason::Stop);
        let tc: FinishReason = "tool_calls".parse().unwrap();
        assert_eq!(tc, FinishReason::ToolCalls);
    }

    #[test]
    fn tool_definition_serde() {
        let def = ToolDefinition {
            name: "file_read".into(),
            description: "Read a file".into(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
            deferred: false,
            namespace: None,
        };
        let json = serde_json::to_string(&def).unwrap();
        let parsed: ToolDefinition = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.name, "file_read");
    }

    #[test]
    fn audio_format_default() {
        assert_eq!(AudioFormat::default().to_string(), "mp3");
    }

    #[test]
    fn edit_box_and_image_output_format_validate_and_round_trip() {
        let region: EditBox = "[100, 200, 800, 900]".parse().unwrap();
        assert_eq!(region.to_string(), "[100, 200, 800, 900]");
        assert_eq!(
            serde_json::from_value::<EditBox>(serde_json::json!({
                "ymin": 100, "xmin": 200, "ymax": 800, "xmax": 900
            }))
            .unwrap(),
            region
        );
        assert!("100,200,1001,900".parse::<EditBox>().is_err());
        assert!("500,200,500,900".parse::<EditBox>().is_err());
        assert!(
            serde_json::from_value::<EditBox>(serde_json::json!({
                "ymin": 10, "xmin": 20, "ymax": 80, "xmax": 90, "extra": true
            }))
            .is_err()
        );
        assert_eq!(
            serde_json::from_str::<ImageOutputFormat>(r#""webp""#).unwrap(),
            ImageOutputFormat::Webp
        );
    }

    #[cfg(feature = "image-edit")]
    #[test]
    fn stitch_edit_boxes_locks_outside_pixels_and_applies_inside_pixels() {
        use std::io::Cursor;

        let make_png = |rgba: [u8; 4]| {
            let img = image::ImageBuffer::from_pixel(200, 200, image::Rgba(rgba));
            let mut out = Vec::new();
            img.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
                .unwrap();
            out
        };
        let base = make_png([10, 20, 30, 255]);
        let edited = make_png([240, 180, 60, 255]);
        let boxes = [EditBox {
            ymin: 400,
            xmin: 400,
            ymax: 600,
            xmax: 600,
        }];
        let (stitched, mime) =
            stitch_edit_boxes(&base, &edited, &boxes, Some(ImageOutputFormat::Png)).unwrap();
        assert_eq!(mime, "image/png");
        let decoded = image::load_from_memory(&stitched).unwrap().to_rgba8();
        assert_eq!(decoded.get_pixel(5, 5).0, [10, 20, 30, 255]);
        assert_eq!(decoded.get_pixel(195, 195).0, [10, 20, 30, 255]);
        assert_eq!(decoded.get_pixel(100, 100).0, [240, 180, 60, 255]);
    }

    fn param_map(value: serde_json::Value) -> BTreeMap<String, serde_json::Value> {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn context_tile_side_normalizes_openrouter_resolutions_and_square_sizes() {
        let all_tiers = param_map(serde_json::json!({
            "resolution": {
                "type": "enum",
                "values": [
                    "512",
                    "768",
                    "1K",
                    "1.5K",
                    "2K",
                    "2.5K",
                    "3.5K",
                    "4K",
                    "8K",
                    "9999999999K",
                    "79228162514264337593543950335K"
                ]
            },
            "size": { "type": "boolean" }
        }));
        for (requested, expected) in [
            (300, 512),
            (512, 512),
            (513, 768),
            (900, 1024),
            (1200, 1536),
            (1600, 2048),
            (2200, 2560),
            (3000, 3584),
            (3900, 4096),
            (5000, 8192),
        ] {
            assert_eq!(
                ImageEditProfile::context_tile_side(
                    &Provider::OpenRouter,
                    "qwen/qwen-image-3",
                    Some(&all_tiers),
                    requested,
                    9000,
                ),
                Some(expected)
            );
        }

        // Square size.values override profile fallbacks while non-square sizes are ignored.
        let square_sizes = param_map(serde_json::json!({
            "size": {
                "type": "enum",
                "values": ["auto", "1536x1024", "1024x1536", "768x768", "1536x1536"]
            }
        }));
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                Some(&square_sizes),
                600,
                3000,
            ),
            Some(768)
        );
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                Some(&square_sizes),
                900,
                3000,
            ),
            Some(1536)
        );
    }

    #[test]
    fn context_tile_side_uses_standardized_fallbacks_when_tiers_are_absent() {
        let no_tiers = param_map(serde_json::json!({
            "input_references": { "type": "range", "min": 0, "max": 16 },
            "size": { "type": "boolean" }
        }));

        // OpenRouter qwen/qwen-image-3 fallback is [1024, 2048].
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                None,
                600,
                4096,
            ),
            Some(1024)
        );
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                Some(&no_tiers),
                1200,
                4096,
            ),
            Some(2048)
        );
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::Custom("fal".into()),
                "alibaba/qwen-image-3.5/edit",
                None,
                1200,
                4096,
            ),
            Some(2048)
        );

        // OpenRouter and direct Google gemini-nano-banana-3 fallback is [1024, 2048, 4096].
        for (provider, model) in [
            (Provider::OpenRouter, "google/gemini-nano-banana-3"),
            (Provider::Custom("google".into()), "gemini-nano-banana-3"),
        ] {
            assert_eq!(
                ImageEditProfile::context_tile_side(&provider, model, None, 600, 5000),
                Some(1024)
            );
            assert_eq!(
                ImageEditProfile::context_tile_side(&provider, model, None, 2500, 5000),
                Some(4096)
            );
        }

        // OpenAI direct, Custom("openai"), and OpenRouter gpt-image fallback is [1024].
        for (provider, model) in [
            (Provider::OpenAi, "gpt-image-2.6-flare"),
            (Provider::Custom("openai".into()), "gpt-image-2.6-flare"),
            (Provider::OpenRouter, "openai/gpt-image-2.6-sunburst"),
        ] {
            assert_eq!(
                ImageEditProfile::context_tile_side(&provider, model, Some(&no_tiers), 700, 3000),
                Some(1024)
            );
            assert_eq!(
                ImageEditProfile::context_tile_side(&provider, model, None, 1400, 3000),
                Some(1400)
            );
        }

        // Direct Kling fallback is [2048, 4096, 8192].
        let kling = Provider::Custom("kling".into());
        assert_eq!(
            ImageEditProfile::context_tile_side(&kling, "kling-4.0", None, 900, 9000),
            Some(2048)
        );
        assert_eq!(
            ImageEditProfile::context_tile_side(&kling, "kling-4.0", None, 2500, 9000),
            Some(4096)
        );
        assert_eq!(
            ImageEditProfile::context_tile_side(&kling, "kling-4.0", None, 5000, 9000),
            Some(8192)
        );

        // Unknown models use generic [512, 1024, 2048, 4096].
        for (requested, expected) in [(300, 512), (700, 1024), (1500, 2048), (3000, 4096)] {
            assert_eq!(
                ImageEditProfile::context_tile_side(
                    &Provider::OpenRouter,
                    "unknown/editor-v1",
                    None,
                    requested,
                    5000,
                ),
                Some(expected)
            );
        }
    }

    #[test]
    fn context_tile_side_keeps_native_requested_side_on_small_photos_and_above_output_tiers() {
        // Tiny photo smaller than every tier keeps requested native side.
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                None,
                320,
                480,
            ),
            Some(320)
        );

        // Photo fits between tiers (requested 1200, available 1800, tiers [1024, 2048]):
        // never shrinks below requested_side, so keeps requested 1200.
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                None,
                1200,
                1800,
            ),
            Some(1200)
        );

        // Output resolution tiers are hints, not hard input caps.
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                None,
                2600,
                3600,
            ),
            Some(2600)
        );
    }

    #[test]
    fn context_tile_side_honors_available_bounds_min_edge_and_max_pixels() {
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                None,
                0,
                1024,
            ),
            None
        );
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "qwen/qwen-image-3",
                None,
                1025,
                1024,
            ),
            None
        );

        let limits = param_map(serde_json::json!({
            "resolution": { "type": "enum", "values": ["512", "1K", "2K", "4K"] },
            "input_references": {
                "type": "range",
                "min": 0,
                "max": 10,
                "min_edge": 600,
                "max_pixels": 4_194_304
            }
        }));

        // Skips 512 tier below min_edge=600 and picks 1024.
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "black-forest-labs/flux-3-1-image",
                Some(&limits),
                300,
                4096,
            ),
            Some(1024)
        );

        // Small photo with no fitting tier lifts requested 300 up to min_edge 600 when available.
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "black-forest-labs/flux-3-1-image",
                Some(&limits),
                300,
                800,
            ),
            Some(600)
        );

        // Fails when available_side cannot satisfy min_edge.
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "black-forest-labs/flux-3-1-image",
                Some(&limits),
                300,
                599,
            ),
            None
        );

        // max_pixels=4_194_304 caps square side at 2048; 4K tier is excluded.
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "black-forest-labs/flux-3-1-image",
                Some(&limits),
                1500,
                4096,
            ),
            Some(2048)
        );
        assert_eq!(
            ImageEditProfile::context_tile_side(
                &Provider::OpenRouter,
                "black-forest-labs/flux-3-1-image",
                Some(&limits),
                2049,
                4096,
            ),
            None
        );
    }
}
