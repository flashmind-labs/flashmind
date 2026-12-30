//! Provider-specific behavior on the shared chat completions transport.

use flashmind_types::{CompletionRequest, ReasoningLevel, Role};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strum::EnumString;
use url::Url;

pub(crate) mod boundless_credits;
pub(crate) mod cerebras;
pub use cerebras::cerebras_pricing;
pub(crate) mod fireworks_images;
pub(crate) mod minimax;
pub use minimax::is_us_payg_host as is_minimax_us_payg_host;
pub(crate) mod kimi_code;
pub(crate) mod models;
pub use models::subq_pricing;
pub mod nvidia;
pub(crate) mod openai_edit;
pub(crate) mod together_video;
pub(crate) mod venice_edit;
pub(crate) mod venice_images;
pub(crate) mod venice_video;
pub(crate) mod zai_images;

/// Selects documented request and response conventions for a compatible API.
/// Unknown endpoints use `Generic`; proxies can select a profile explicitly.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq, EnumString)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum OpenAiCompatProfile {
    #[default]
    Generic,
    #[serde(rename = "openai")]
    #[strum(serialize = "openai")]
    OpenAi,
    Venice,
    Groq,
    Together,
    Fireworks,
    #[serde(rename = "deepseek")]
    #[strum(serialize = "deepseek")]
    DeepSeek,
    Moonshot,
    #[serde(rename = "kimi_code", alias = "kimi-code")]
    #[strum(serialize = "kimi_code", serialize = "kimi-code")]
    KimiCode,
    Zai,
    #[serde(rename = "minimax")]
    #[strum(serialize = "minimax")]
    MiniMax,
    Boundless,
    Subq,
    Nvidia,
    Cerebras,
    Alibaba,
    #[serde(alias = "alibaba-coding")]
    #[strum(serialize = "alibaba_coding", serialize = "alibaba-coding")]
    AlibabaCoding,
    Vllm,
}

impl OpenAiCompatProfile {
    /// Public API base URL for a known provider.
    pub fn default_url(self) -> Option<&'static str> {
        match self {
            Self::OpenAi => Some("https://api.openai.com/v1"),
            Self::Venice => Some("https://api.venice.ai/api/v1"),
            Self::Groq => Some("https://api.groq.com/openai/v1"),
            Self::Together => Some("https://api.together.xyz/v1"),
            Self::Fireworks => Some("https://api.fireworks.ai/inference/v1"),
            Self::DeepSeek => Some("https://api.deepseek.com/v1"),
            Self::Moonshot => Some("https://api.moonshot.ai/v1"),
            Self::KimiCode => Some(kimi_code::DEFAULT_URL),
            Self::Zai => Some("https://api.z.ai/api/paas/v4"),
            Self::MiniMax => Some(minimax::DEFAULT_URL),
            Self::Boundless => Some("https://api.inference.boundless.network/v1"),
            Self::Subq => Some("https://api.subq.ai/v1"),
            Self::Nvidia => Some(nvidia::DEFAULT_BASE_URL),
            Self::Cerebras => Some(cerebras::DEFAULT_URL),
            Self::Alibaba => Some(crate::alibaba::DEFAULT_DASHSCOPE_URL),
            Self::AlibabaCoding => Some(crate::alibaba::DEFAULT_CODING_PLAN_URL),
            Self::Generic | Self::Vllm => None,
        }
    }

    /// Infer only from an exact public API hostname, never a user-chosen alias.
    pub fn for_url(url: &Url) -> Self {
        match url.host_str() {
            Some("api.openai.com") => Self::OpenAi,
            Some("api.venice.ai") => Self::Venice,
            Some("api.groq.com") => Self::Groq,
            Some("api.together.xyz" | "api.together.ai") => Self::Together,
            Some("api.fireworks.ai") => Self::Fireworks,
            Some("api.deepseek.com") => Self::DeepSeek,
            Some("api.moonshot.ai") => Self::Moonshot,
            _ if kimi_code::matches_url(url) => Self::KimiCode,
            Some("api.z.ai") => Self::Zai,
            host if minimax::is_minimax_host(host) => Self::MiniMax,
            Some("api.inference.boundless.network") => Self::Boundless,
            Some("api.subq.ai") => Self::Subq,
            Some(nvidia::HOST) => Self::Nvidia,
            Some(cerebras::HOST) => Self::Cerebras,
            _ => crate::alibaba::profile_for_url(url).unwrap_or(Self::Generic),
        }
    }

    pub(crate) fn cache_routing(self, configured: Option<bool>) -> bool {
        configured.unwrap_or(matches!(
            self,
            Self::OpenAi | Self::Venice | Self::Fireworks | Self::KimiCode
        ))
    }

    pub(crate) fn prepare_body(
        self,
        body: &mut Value,
        request: &CompletionRequest,
        cache_routing: Option<bool>,
        reasoning_efforts: &[String],
    ) {
        let Some(fields) = body.as_object_mut() else {
            return;
        };
        // These are inference-server extensions, not shared OpenAI fields.
        if self != Self::Vllm {
            fields.remove("chat_template_kwargs");
            fields.remove("skip_special_tokens");
        }
        if !matches!(self, Self::Vllm | Self::Together | Self::Fireworks) {
            for field in ["top_k", "min_p", "repetition_penalty"] {
                fields.remove(field);
            }
        }
        if matches!(self, Self::Alibaba | Self::AlibabaCoding) {
            crate::alibaba::prepare_chat_body(body, request);
            return;
        }
        if matches!(
            self,
            Self::Generic
                | Self::DeepSeek
                | Self::Moonshot
                | Self::KimiCode
                | Self::Zai
                | Self::MiniMax
                | Self::Boundless
                | Self::Subq
        ) {
            fields.remove("parallel_tool_calls");
        }
        if self == Self::Zai {
            fields.remove("stream_options");
        }
        if self.cache_routing(cache_routing)
            && self != Self::Fireworks
            && let Some(session) = &request.session_id
        {
            fields.insert("prompt_cache_key".into(), json!(session.as_str()));
        }
        if self == Self::MiniMax {
            minimax::prepare_body(fields, request);
            return;
        }
        let model = request.model.capability_name();
        let enabled = request.reasoning.is_on();
        let effort = request.reasoning.to_string();
        match self {
            Self::OpenAi if enabled => {
                fields.insert("reasoning_effort".into(), json!(effort));
            }
            Self::Venice => {
                fields.insert(
                    "venice_parameters".into(),
                    json!({
                        "disable_thinking": !enabled,
                        "strip_thinking_response": false,
                    }),
                );
                // Venice lists each model's efforts; send the closest one it accepts.
                let supported = reasoning_efforts
                    .iter()
                    .filter_map(|effort| effort.parse::<ReasoningLevel>().ok())
                    .filter(ReasoningLevel::is_on);
                if enabled && let Some(level) = request.reasoning.nearest(supported) {
                    fields.insert("reasoning_effort".into(), json!(level.to_string()));
                }
            }
            Self::Groq if model.starts_with("openai/gpt-oss-") => {
                // GPT-OSS always reasons and accepts only low, medium, high.
                let effort = match request.reasoning {
                    ReasoningLevel::Off | ReasoningLevel::Minimal | ReasoningLevel::Low => "low",
                    ReasoningLevel::Medium => "medium",
                    _ => "high",
                };
                fields.insert("reasoning_effort".into(), json!(effort));
                fields.insert("include_reasoning".into(), json!(enabled));
            }
            Self::DeepSeek => {
                fields.insert(
                    "thinking".into(),
                    json!({"type": if enabled { "enabled" } else { "disabled" }}),
                );
                if enabled {
                    let effort = match request.reasoning {
                        ReasoningLevel::Minimal | ReasoningLevel::Low => "low",
                        _ => "high",
                    };
                    fields.insert("reasoning_effort".into(), json!(effort));
                    fields.remove("temperature");
                    fields.remove("presence_penalty");
                }
            }
            Self::Zai
                if enabled
                    && (model.starts_with("glm-5")
                        || model.starts_with("glm-4.6")
                        || model.starts_with("glm-4.7")) =>
            {
                fields.insert("thinking".into(), json!({"type": "enabled"}));
                if model.starts_with("glm-5") || model.starts_with("glm-4.7") {
                    fields["thinking"]["clear_thinking"] = json!(false);
                }
            }
            Self::Moonshot
                if enabled
                    && (model.starts_with("kimi-k2.6") || model.starts_with("kimi-k2.7-code")) =>
            {
                fields.insert("thinking".into(), json!({"type":"enabled","keep":"all"}));
            }
            Self::Moonshot if enabled && model.starts_with("kimi-k3.1") => {
                let effort = match request.reasoning {
                    ReasoningLevel::Minimal | ReasoningLevel::Low => "low",
                    _ => "high",
                };
                fields.insert("reasoning_effort".into(), json!(effort));
            }
            Self::KimiCode => kimi_code::prepare_body(fields, request),
            // MiniMax M3.1 Flash cannot turn reasoning off, so it keeps its default.
            Self::Boundless if enabled || !model.starts_with("minimax/minimax-m3.1-flash") => {
                // Only low, medium and high are known to work on Boundless.
                let known = [
                    ReasoningLevel::Low,
                    ReasoningLevel::Medium,
                    ReasoningLevel::High,
                ];
                let effort = enabled
                    .then(|| request.reasoning.nearest(known))
                    .flatten()
                    .map_or_else(|| "none".to_owned(), |level| level.to_string());
                fields.insert("reasoning_effort".into(), json!(effort));
            }
            Self::Subq => {
                // Savant fixes temperature at 1 and rejects any other value, or
                // reasoning_effort = "none", with HTTP 400.
                fields.remove("temperature");
                if enabled {
                    let effort = match request.reasoning {
                        ReasoningLevel::Minimal | ReasoningLevel::Low => "low",
                        ReasoningLevel::Medium | ReasoningLevel::High => "high",
                        ReasoningLevel::XHigh | ReasoningLevel::Max => "max",
                        ReasoningLevel::Off => unreachable!(),
                    };
                    fields.insert("reasoning_effort".into(), json!(effort));
                }
            }
            Self::Nvidia => nvidia::prepare_body(fields, request),
            Self::Cerebras => cerebras::prepare_body(fields, request),
            _ => {}
        }
        if self == Self::Together && enabled && model.to_ascii_lowercase().contains("/glm-5.3") {
            fields.insert(
                "chat_template_kwargs".into(),
                json!({"clear_thinking":false}),
            );
        }
        if let Some(messages) = fields.get_mut("messages").and_then(Value::as_array_mut) {
            for (message, source) in messages.iter_mut().zip(&request.messages) {
                if source.role != Role::Assistant {
                    continue;
                }
                let field = match self {
                    Self::OpenAi | Self::Subq | Self::Nvidia => None,
                    Self::Groq | Self::Cerebras | Self::Vllm => Some("reasoning"),
                    Self::Venice
                    | Self::DeepSeek
                    | Self::Fireworks
                    | Self::Zai
                    | Self::MiniMax
                    | Self::Moonshot
                    | Self::KimiCode
                    | Self::Boundless
                    | Self::Alibaba
                    | Self::AlibabaCoding => Some("reasoning_content"),
                    Self::Together => source
                        .reasoning_details
                        .chat_fields()
                        .next()
                        .map(|(name, _)| name)
                        .or(Some("reasoning_content")),
                    Self::Generic => source
                        .reasoning_details
                        .chat_fields()
                        .next()
                        .map(|(name, _)| name),
                };
                if let (Some(field), Some(reasoning)) = (
                    field,
                    source.reasoning.as_ref().filter(|text| !text.is_empty()),
                ) {
                    message[field] = json!(reasoning);
                } else if (self == Self::KimiCode
                    || (enabled && matches!(self, Self::DeepSeek | Self::Moonshot)))
                    && source
                        .tool_calls
                        .as_ref()
                        .is_some_and(|calls| !calls.is_empty())
                {
                    message["reasoning_content"] = json!("");
                }
            }
        }
    }
}

/// Preserve gateway prefixes and accept both API roots and versioned base URLs.
pub(crate) fn endpoint_url(base: &Url, endpoint: &str) -> Url {
    let mut url = base.clone();
    let prefix = base.path().trim_end_matches('/');
    let endpoint = endpoint.trim_start_matches('/');
    let endpoint = if prefix.ends_with("/v1") || prefix.ends_with("/v4") {
        endpoint.strip_prefix("v1/").unwrap_or(endpoint)
    } else {
        endpoint
    };
    url.set_path(&format!("{prefix}/{endpoint}"));
    url
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_builder::{RequestConfig, build_openai_compat_request};
    use flashmind_types::{Message, SessionId};

    fn body(profile: OpenAiCompatProfile, model: &str, cache: Option<bool>) -> Value {
        let mut assistant = Message::assistant("answer");
        assistant.reasoning = Some("retained reasoning".into());
        let mut request = CompletionRequest::new(model.parse().unwrap(), vec![assistant])
            .with_session_id("example-session".parse::<SessionId>().unwrap());
        request.reasoning = ReasoningLevel::High;
        let (base, _) = build_openai_compat_request(&request, &RequestConfig::default());
        let mut body = serde_json::to_value(base).unwrap();
        profile.prepare_body(&mut body, &request, cache, &["low".into(), "high".into()]);
        body
    }

    #[test]
    fn each_profile_replays_streamed_reasoning_with_the_expected_field() {
        use crate::sse::{ToolCallTracker, process_chunk};
        use crate::wire_types::StreamChunk;
        use flashmind_types::{ReasoningDetails, StreamEvent, ToolCall};
        for profile in [
            OpenAiCompatProfile::Generic,
            OpenAiCompatProfile::OpenAi,
            OpenAiCompatProfile::Venice,
            OpenAiCompatProfile::Groq,
            OpenAiCompatProfile::Together,
            OpenAiCompatProfile::Fireworks,
            OpenAiCompatProfile::DeepSeek,
            OpenAiCompatProfile::Moonshot,
            OpenAiCompatProfile::KimiCode,
            OpenAiCompatProfile::Zai,
            OpenAiCompatProfile::MiniMax,
            OpenAiCompatProfile::Boundless,
            OpenAiCompatProfile::Subq,
            OpenAiCompatProfile::Cerebras,
            OpenAiCompatProfile::Alibaba,
            OpenAiCompatProfile::AlibabaCoding,
            OpenAiCompatProfile::Vllm,
        ] {
            for received_field in ["reasoning", "reasoning_content"] {
                let mut reasoning = String::new();
                let mut details = ReasoningDetails::default();
                for text in ["Plan ", "carefully"] {
                    let mut delta = json!({});
                    delta[received_field] = json!(text);
                    let chunk: StreamChunk =
                        serde_json::from_value(json!({"choices":[{"delta":delta}]})).unwrap();
                    for event in process_chunk(&chunk, &mut ToolCallTracker::default()).0 {
                        match event {
                            StreamEvent::ReasoningDelta(text) => reasoning.push_str(&text),
                            StreamEvent::ReasoningDetailsDelta(delta) => details.append(delta),
                            _ => {}
                        }
                    }
                }
                let mut assistant = Message::assistant_with_tool_calls(
                    "",
                    vec![ToolCall {
                        id: "call_example".into(),
                        name: "lookup".into(),
                        arguments: json!({}),
                    }],
                );
                assistant.reasoning = Some(reasoning);
                assistant.reasoning_details = details;
                let request = CompletionRequest::new(
                    "custom:example-model".parse().unwrap(),
                    vec![
                        Message::user("question"),
                        assistant,
                        Message::tool_result("call_example", "evidence"),
                    ],
                );
                let (base, _) = build_openai_compat_request(&request, &RequestConfig::default());
                let mut body = serde_json::to_value(base).unwrap();
                profile.prepare_body(&mut body, &request, None, &[]);
                let expected = match profile {
                    OpenAiCompatProfile::OpenAi | OpenAiCompatProfile::Subq => None,
                    OpenAiCompatProfile::Groq
                    | OpenAiCompatProfile::Cerebras
                    | OpenAiCompatProfile::Vllm => Some("reasoning"),
                    OpenAiCompatProfile::Generic | OpenAiCompatProfile::Together => {
                        Some(received_field)
                    }
                    _ => Some("reasoning_content"),
                };
                for name in ["reasoning", "reasoning_content"] {
                    if Some(name) == expected {
                        assert_eq!(body["messages"][1][name], "Plan carefully", "{profile:?}");
                    } else {
                        assert!(
                            body["messages"][1].get(name).is_none(),
                            "{profile:?}: {name}"
                        );
                    }
                    assert!(body["messages"][0].get(name).is_none());
                    assert!(body["messages"][2].get(name).is_none());
                }
                assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_example");
                assert_eq!(body["messages"][2]["tool_call_id"], "call_example");
            }
        }
    }

    #[test]
    fn preserved_thinking_is_enabled_only_on_documented_model_families() {
        assert_eq!(
            body(OpenAiCompatProfile::Zai, "zai:glm-5", None)["thinking"]["clear_thinking"],
            false
        );
        assert!(
            body(OpenAiCompatProfile::Zai, "zai:glm-4.6", None)["thinking"]
                .get("clear_thinking")
                .is_none()
        );
        assert_eq!(
            body(OpenAiCompatProfile::Moonshot, "moonshot:kimi-k2.6", None)["thinking"]["keep"],
            "all"
        );
        assert!(
            body(
                OpenAiCompatProfile::Moonshot,
                "moonshot:kimi-k3.1-pro",
                None
            )
            .get("thinking")
            .is_none()
        );
        assert_eq!(
            body(
                OpenAiCompatProfile::Together,
                "together:zai-org/GLM-5.3",
                None
            )["chat_template_kwargs"]["clear_thinking"],
            false
        );
    }

    #[test]
    fn endpoints_preserve_provider_prefixes_and_versions() {
        for (base, expected) in [
            ("https://api.venice.ai/api/v1", "/api/v1/chat/completions"),
            (
                "https://api.groq.com/openai/v1/",
                "/openai/v1/chat/completions",
            ),
            (
                "https://api.fireworks.ai/inference/v1",
                "/inference/v1/chat/completions",
            ),
            ("https://api.deepseek.com", "/v1/chat/completions"),
            ("https://api.together.xyz/v1", "/v1/chat/completions"),
            ("https://api.moonshot.ai/v1", "/v1/chat/completions"),
            (
                "https://api.kimi.ai/coding/v1",
                "/coding/v1/chat/completions",
            ),
            (
                "https://api.z.ai/api/paas/v4",
                "/api/paas/v4/chat/completions",
            ),
            (
                "https://api.inference.boundless.network/v1",
                "/v1/chat/completions",
            ),
            ("https://api.subq.ai/v1", "/v1/chat/completions"),
            ("https://api.cerebras.ai/v1", "/v1/chat/completions"),
            (
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                "/compatible-mode/v1/chat/completions",
            ),
            (
                "https://coding-intl.dashscope.aliyuncs.com/v1",
                "/v1/chat/completions",
            ),
            (
                "https://proxy.example/gateway/v1",
                "/gateway/v1/chat/completions",
            ),
        ] {
            let base = Url::parse(base).unwrap();
            assert_eq!(endpoint_url(&base, "v1/chat/completions").path(), expected);
        }
    }

    #[test]
    fn media_endpoints_preserve_versioned_provider_prefixes() {
        for base in [
            "https://api.venice.ai/api/v1",
            "https://api.groq.com/openai/v1",
            "https://api.openai.com/v1",
        ] {
            let base = Url::parse(base).unwrap();
            for path in [
                "images/generations",
                "audio/speech",
                "audio/transcriptions",
                "audio/voices",
            ] {
                let expected = format!("{}/{}", base.path(), path);
                assert_eq!(endpoint_url(&base, &format!("/v1/{path}")).path(), expected);
            }
        }
    }

    #[test]
    fn known_profiles_have_matching_defaults_and_unknown_hosts_are_conservative() {
        for profile in [
            OpenAiCompatProfile::OpenAi,
            OpenAiCompatProfile::Venice,
            OpenAiCompatProfile::Groq,
            OpenAiCompatProfile::Together,
            OpenAiCompatProfile::Fireworks,
            OpenAiCompatProfile::DeepSeek,
            OpenAiCompatProfile::Moonshot,
            OpenAiCompatProfile::KimiCode,
            OpenAiCompatProfile::Zai,
            OpenAiCompatProfile::MiniMax,
            OpenAiCompatProfile::Boundless,
            OpenAiCompatProfile::Subq,
            OpenAiCompatProfile::Cerebras,
            OpenAiCompatProfile::Alibaba,
            OpenAiCompatProfile::AlibabaCoding,
        ] {
            let url = Url::parse(profile.default_url().unwrap()).unwrap();
            assert_eq!(OpenAiCompatProfile::for_url(&url), profile);
        }
        for url in [
            "https://api.venice.ai.example/v1",
            "https://proxy.example/venice/v1",
        ] {
            assert_eq!(
                OpenAiCompatProfile::for_url(&Url::parse(url).unwrap()),
                OpenAiCompatProfile::Generic
            );
        }
        let generic = body(OpenAiCompatProfile::Generic, "custom:example", None);
        for field in [
            "prompt_cache_key",
            "reasoning_effort",
            "chat_template_kwargs",
            "parallel_tool_calls",
        ] {
            assert!(generic.get(field).is_none(), "unexpected {field}");
        }
        assert!(generic["messages"][0].get("reasoning_content").is_none());
    }

    #[test]
    fn moonshot_and_zai_keep_reasoning_for_tool_turns() {
        let zai = body(OpenAiCompatProfile::Zai, "zai:glm-5.3", None);
        assert_eq!(zai["thinking"]["type"], "enabled");
        assert_eq!(
            zai["messages"][0]["reasoning_content"],
            "retained reasoning"
        );
        let kimi = body(
            OpenAiCompatProfile::Moonshot,
            "moonshot:kimi-k3.1-pro",
            None,
        );
        assert_eq!(kimi["reasoning_effort"], "high");
        assert_eq!(
            kimi["messages"][0]["reasoning_content"],
            "retained reasoning"
        );
    }

    #[test]
    fn cache_hints_are_provider_specific_and_can_be_disabled() {
        for profile in [
            OpenAiCompatProfile::OpenAi,
            OpenAiCompatProfile::Venice,
            OpenAiCompatProfile::KimiCode,
        ] {
            assert_eq!(
                body(profile, "custom:example", None)["prompt_cache_key"],
                "example-session"
            );
            assert!(
                body(profile, "custom:example", Some(false))
                    .get("prompt_cache_key")
                    .is_none()
            );
        }
        for profile in [
            OpenAiCompatProfile::Groq,
            OpenAiCompatProfile::Together,
            OpenAiCompatProfile::DeepSeek,
            OpenAiCompatProfile::Fireworks,
            OpenAiCompatProfile::Boundless,
            OpenAiCompatProfile::Subq,
            OpenAiCompatProfile::Cerebras,
            OpenAiCompatProfile::Alibaba,
            OpenAiCompatProfile::AlibabaCoding,
        ] {
            assert!(
                body(profile, "custom:example", None)
                    .get("prompt_cache_key")
                    .is_none()
            );
        }
        assert_eq!(
            body(OpenAiCompatProfile::Generic, "custom:example", Some(true))["prompt_cache_key"],
            "example-session"
        );
    }

    #[test]
    fn reasoning_is_mapped_and_history_is_only_sent_to_supported_profiles() {
        let deepseek = body(OpenAiCompatProfile::DeepSeek, "deepseek:example", None);
        assert_eq!(deepseek["thinking"]["type"], "enabled");
        assert_eq!(deepseek["reasoning_effort"], "high");
        assert!(deepseek.get("temperature").is_none());
        for profile in [
            OpenAiCompatProfile::DeepSeek,
            OpenAiCompatProfile::Together,
            OpenAiCompatProfile::Fireworks,
        ] {
            assert_eq!(
                body(profile, "custom:example", None)["messages"][0]["reasoning_content"],
                "retained reasoning"
            );
        }
        let groq = body(OpenAiCompatProfile::Groq, "groq:openai/gpt-oss-20b", None);
        assert_eq!(groq["reasoning_effort"], "high");
        assert_eq!(groq["include_reasoning"], true);
        assert!(
            body(OpenAiCompatProfile::Groq, "groq:plain-model", None)
                .get("reasoning_effort")
                .is_none()
        );
        let venice = body(OpenAiCompatProfile::Venice, "venice:example", None);
        assert_eq!(venice["reasoning_effort"], "high");
        assert_eq!(venice["venice_parameters"]["disable_thinking"], false);
    }

    #[test]
    fn new_levels_map_to_each_profiles_supported_efforts() {
        let effort = |profile: OpenAiCompatProfile, model: &str, level: ReasoningLevel| {
            let mut request = CompletionRequest::new(model.parse().unwrap(), vec![]);
            request.reasoning = level;
            let (base, _) = build_openai_compat_request(&request, &RequestConfig::default());
            let mut body = serde_json::to_value(base).unwrap();
            profile.prepare_body(&mut body, &request, None, &["low".into(), "high".into()]);
            body["reasoning_effort"].clone()
        };
        use OpenAiCompatProfile::*;
        use ReasoningLevel::*;
        assert_eq!(effort(OpenAi, "openai:example", Minimal), "minimal");
        assert_eq!(effort(OpenAi, "openai:example", XHigh), "xhigh");
        assert_eq!(effort(OpenAi, "openai:example", Max), "max");
        assert_eq!(effort(Venice, "venice:example", Max), "high");
        assert_eq!(effort(Venice, "venice:example", Minimal), "low");
        assert_eq!(effort(Groq, "groq:openai/gpt-oss-20b", Minimal), "low");
        assert_eq!(effort(Groq, "groq:openai/gpt-oss-20b", Max), "high");
        assert_eq!(effort(DeepSeek, "deepseek:example", Minimal), "low");
        assert_eq!(effort(Moonshot, "moonshot:kimi-k3.1", Minimal), "low");
        assert_eq!(effort(Moonshot, "moonshot:kimi-k3.1", Max), "high");
        assert_eq!(effort(KimiCode, "kimi-code:k3.2-flash", Minimal), "low");
        assert_eq!(effort(KimiCode, "kimi-code:k3.2-flash", Medium), "high");
        assert_eq!(effort(KimiCode, "kimi-code:k3.2-flash", XHigh), "max");
        assert_eq!(effort(KimiCode, "kimi-code:k3.2-flash", Max), "max");
        assert_eq!(
            effort(KimiCode, "kimi-code:kimi-for-coding-highspeed", High),
            Value::Null
        );
        assert_eq!(effort(Boundless, "boundless:example", Minimal), "low");
        assert_eq!(effort(Boundless, "boundless:example", Max), "high");
        assert_eq!(effort(Subq, "subq:subq-savant-1.4", Minimal), "low");
        assert_eq!(effort(Subq, "subq:subq-savant-1.4", Medium), "high");
        assert_eq!(effort(Subq, "subq:subq-savant-1.4", XHigh), "max");
        assert_eq!(effort(Subq, "subq:subq-savant-1.4", Max), "max");
    }

    #[test]
    fn subq_omits_temperature_and_keeps_default_reasoning_when_off() {
        let mut request = CompletionRequest::new("subq:subq-savant-1.4".parse().unwrap(), vec![]);
        request.sampling.temperature = Some("0.2".parse().unwrap());
        let (base, _) = build_openai_compat_request(&request, &RequestConfig::default());
        let mut off = serde_json::to_value(base).unwrap();
        OpenAiCompatProfile::Subq.prepare_body(&mut off, &request, None, &[]);
        assert!(off.get("temperature").is_none());
        assert!(off.get("reasoning_effort").is_none());
        assert!(off.get("parallel_tool_calls").is_none());

        let on = body(OpenAiCompatProfile::Subq, "subq:subq-savant-1.4", None);
        assert_eq!(on["reasoning_effort"], "high");
        assert!(on["messages"][0].get("reasoning").is_none());
        assert!(on["messages"][0].get("reasoning_content").is_none());
    }

    #[test]
    fn boundless_sends_reasoning_effort_and_none_when_off() {
        let boundless = body(
            OpenAiCompatProfile::Boundless,
            "boundless:deepseek/deepseek-v4.1-flash",
            None,
        );
        assert_eq!(boundless["reasoning_effort"], "high");
        assert!(boundless.get("parallel_tool_calls").is_none());
        assert_eq!(
            boundless["messages"][0]["reasoning_content"],
            "retained reasoning"
        );
        let off = |model: &str| {
            let request = CompletionRequest::new(model.parse().unwrap(), vec![]);
            let (base, _) = build_openai_compat_request(&request, &RequestConfig::default());
            let mut body = serde_json::to_value(base).unwrap();
            OpenAiCompatProfile::Boundless.prepare_body(&mut body, &request, None, &[]);
            body
        };
        assert_eq!(
            off("boundless:deepseek/deepseek-v4.1-flash")["reasoning_effort"],
            "none"
        );
        assert!(
            off("boundless:minimax/minimax-m3.1-flash")
                .get("reasoning_effort")
                .is_none()
        );
    }
}
