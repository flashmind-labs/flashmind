//! Alibaba Cloud Model Studio (DashScope) chat, Qwen Image, Wan video, and Coding Plan support.

pub(crate) mod chat;
pub(crate) mod image;
pub(crate) mod models;
pub(crate) mod video;

/// Default international DashScope OpenAI-compatible base URL (Singapore).
pub const DEFAULT_DASHSCOPE_URL: &str = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1";

/// Default international Alibaba Coding Plan base URL (interactive coding only).
pub const DEFAULT_CODING_PLAN_URL: &str = "https://coding-intl.dashscope.aliyuncs.com/v1";

/// Error returned when an Alibaba Coding Plan endpoint is called for media or non-interactive tasks.
pub const CODING_PLAN_INTERACTIVE_ONLY: &str = "Alibaba Coding Plan (alibaba-coding) is restricted to interactive coding chat and tools; use the alibaba provider for media or non-interactive runs";

pub(crate) use chat::{dashscope_api_url, prepare_chat_body, profile_for_url};
pub(crate) use models::{media_catalog_models, model_defaults};
