//! Shared types for the Flashmind AI agent framework.
//!
//! This crate defines the traits, wire types, and event structures shared by all
//! Flashmind crates. It is the foundation that both library consumers and provider
//! implementations depend on.
//!
//! # Core traits
//!
//! | Trait | Purpose |
//! |-------|---------|
//! | [`LlmProvider`] | Streaming completions from any LLM backend |
//! | [`Tool`] | Function-calling tools the agent can invoke |
//!
//! # Modules
//!
//! | Module | Types |
//! |--------|-------|
//! | [`event`] | [`AgentEvent`], [`AgentInput`], [`TurnStatus`], [`TurnUsage`] — telemetry |
//! | [`llm`] | [`LlmProvider`], [`CompletionRequest`], [`StreamEvent`], [`FinishReason`] |
//! | [`message`] | [`Message`], [`Role`], [`ToolCall`], [`ContentPart`] — LLM wire format |
//! | [`model`] | [`Model`], [`Provider`], [`SamplingParams`], [`ReasoningLevel`] |
//! | [`tool`] | [`Tool`], [`ToolRegistry`], [`ToolContext`], [`ToolResult`](tool::ToolResult) |
//! | [`stream`] | [`AgentStream`], [`Outcome`] — stream-with-final-result pattern |
//! | [`utils`] | UTF-8-safe string truncation helpers |
//!
//! # Example: implementing a provider
//!
//! ```rust
//! use async_trait::async_trait;
//! use flashmind_types::{
//!     CompletionRequest, CompletionStream, LlmProvider, Provider, StreamEvent, FinishReason,
//! };
//!
//! struct MyProvider;
//!
//! #[async_trait]
//! impl LlmProvider for MyProvider {
//!     fn name(&self) -> &str { "my-provider" }
//!     fn provider(&self) -> Provider { Provider::OpenAi }
//!
//!     fn complete(&self, _request: CompletionRequest) -> CompletionStream {
//!         Box::pin(async_stream::stream! {
//!             yield Ok(StreamEvent::ContentDelta("Hello!".into()));
//!             yield Ok(StreamEvent::Finished(FinishReason::Stop));
//!         })
//!     }
//! }
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod credits;
pub mod error;
pub mod event;
pub mod humanize;
pub mod interaction_mode;
pub mod llm;
pub mod message;
pub mod model;
pub mod reasoning;
pub mod session;
mod session_id;
pub mod stream;
pub mod tool;
pub mod utils;
pub use credits::{CreditBalance, CreditScope, CreditUnit};
pub use error::{LlmError, LlmErrorKind, ParseError, ProviderUnreachable};
pub use event::{
    AgentEvent, AgentInput, CompactionReason, Source, TurnResult, TurnStatus, TurnUsage,
};
pub use interaction_mode::InteractionMode;
#[cfg(feature = "image-edit")]
#[cfg_attr(docsrs, doc(cfg(feature = "image-edit")))]
pub use llm::stitch_edit_boxes;
pub use llm::{
    AudioFormat, AudioInputFormat, AudioOutputConfig, CompletionRequest, CompletionResponse,
    CompletionStream, EDIT_BOX_SCALE, EditBox, FinishReason, FrameImage, ImageEditDetail,
    ImageEditOptions, ImageEditProfile, ImageEditReceiver, ImageEditRequest, ImageGenConfig,
    ImageGenRequest, ImageLocalEditMode, ImageOutputFormat, ImagePriceUnit, LlmProvider,
    LongPromptPricing, MAX_EDIT_BOXES, Modality, ModelCapabilities, ModelCategory, ModelInfo,
    ModelPricing, NativeCompaction, ProviderRegistry, StreamEvent, SttRequest, TokenUsage,
    ToolDefinition, ToolNamespace, TtsRequest, VideoGenRequest, VideoModelCapabilities, Voice,
    mime_from_extension, validate_edit_boxes,
};
pub use message::{ContentPart, Message, Role, ToolCall, ToolResult};
pub use model::{
    AgentLlmConfig, AliasedModel, ApiKey, Model, Provider, ProviderPreferences, ProviderSort,
    Quantization, ReasoningLevel, ReasoningSummary, SamplingParams,
};
pub use reasoning::{NativeReasoningFormat, ReasoningDetails};
pub use session::{RequestUsage, SessionId, SessionIdError, SessionUsage};
pub use stream::{AgentStream, Outcome};
pub use tool::{
    ForbiddenCmd, GateAnswer, GateAsk, GateDecision, Tool, ToolContext, ToolGate, ToolRegistry,
};

/// Minimum length for a secret value to be redacted from output.
///
/// Secrets shorter than this are left as-is to avoid false positives.
pub const MIN_SECRET_REDACT_LEN: usize = 8;
