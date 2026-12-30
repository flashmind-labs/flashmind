//! Kimi Code subscription (`coding/v1`) profile, request rules, and model metadata.

use flashmind_types::{CompletionRequest, ModelCapabilities, ReasoningLevel};
use serde_json::{Map, Value, json};
use url::Url;

pub(crate) const DEFAULT_URL: &str = "https://api.kimi.ai/coding/v1";

const CONTEXT_1M: u32 = 1_048_576;
const CONTEXT_256K: u32 = 262_144;

pub(crate) struct KimiCodeModelDefaults {
    pub context_length: u32,
    pub capabilities: ModelCapabilities,
}

/// Detect Kimi Code regional coding endpoints (`api.kimi.ai` and `api.kimi.com`).
pub(crate) fn matches_url(url: &Url) -> bool {
    matches!(url.host_str(), Some("api.kimi.ai" | "api.kimi.com"))
        && (url.path() == "/coding" || url.path().starts_with("/coding/"))
}

/// Models on Kimi Code whose thinking effort is fixed on the server.
fn has_fixed_effort(model: &str) -> bool {
    model == "kimi-for-coding-highspeed"
        || model.starts_with("kimi-k2.7-code")
        || model.starts_with("kimi-k2.6")
}

/// Map Flashmind reasoning levels onto the three levels Kimi Code accepts.
fn map_effort(level: ReasoningLevel) -> Option<&'static str> {
    match level {
        ReasoningLevel::Off => None,
        ReasoningLevel::Minimal | ReasoningLevel::Low => Some("low"),
        ReasoningLevel::Medium | ReasoningLevel::High => Some("high"),
        ReasoningLevel::XHigh | ReasoningLevel::Max => Some("max"),
    }
}

/// Apply Kimi Code request rules: omit fixed sampling hyperparameters and send
/// supported `reasoning_effort` values without disabling always-on thinking.
pub(crate) fn prepare_body(fields: &mut Map<String, Value>, request: &CompletionRequest) {
    for fixed in [
        "temperature",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
    ] {
        fields.remove(fixed);
    }
    let model = request.model.capability_name();
    if !has_fixed_effort(model)
        && let Some(effort) = map_effort(request.reasoning)
    {
        fields.insert("reasoning_effort".into(), json!(effort));
    }
}

/// Published metadata for Kimi Code models when `/coding/v1/models` omits limits
/// or capability flags, or when model discovery is unavailable.
pub(crate) fn model_defaults(id: &str) -> Option<KimiCodeModelDefaults> {
    let multimodal_capabilities = |video: bool| ModelCapabilities {
        tool_calling: true,
        images: true,
        video,
        reasoning: true,
        ..Default::default()
    };
    match id {
        "k3.2-flash" | "k3.1-pro" | "k3.1-pro-highspeed" | "k3" | "kimi-for-coding" => {
            Some(KimiCodeModelDefaults {
                context_length: CONTEXT_1M,
                capabilities: multimodal_capabilities(true),
            })
        }
        "k3-256k" => Some(KimiCodeModelDefaults {
            context_length: CONTEXT_256K,
            capabilities: multimodal_capabilities(false),
        }),
        "kimi-for-coding-highspeed" => Some(KimiCodeModelDefaults {
            context_length: CONTEXT_256K,
            capabilities: multimodal_capabilities(true),
        }),
        _ => None,
    }
}

/// Capabilities for an unlisted Kimi Code model ID. All Kimi Code models support
/// tool calling and server-side thinking.
pub(crate) fn fallback_capabilities(mut base: ModelCapabilities) -> ModelCapabilities {
    base.tool_calling = true;
    base.reasoning = true;
    base
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OpenAiProvider;
    use crate::openai_compat::OpenAiCompatProfile;
    use crate::test_server::{run, serve, serve_one};
    use flashmind_types::{
        FinishReason, LlmProvider, Message, Model, Provider, SessionId, StreamEvent, ToolCall,
        ToolDefinition,
    };

    #[test]
    fn url_detection_matches_regional_coding_endpoints_only() {
        for raw in [
            "https://api.kimi.ai/coding/v1",
            "https://api.kimi.ai/coding/",
            "https://api.kimi.com/coding/v1",
            "https://api.kimi.com/coding",
        ] {
            let url = Url::parse(raw).unwrap();
            assert_eq!(
                OpenAiCompatProfile::for_url(&url),
                OpenAiCompatProfile::KimiCode
            );
        }
        for raw in [
            "https://api.kimi.ai/v1",
            "https://api.kimi.com/v1",
            "https://api.kimi.ai.example/coding/v1",
        ] {
            let url = Url::parse(raw).unwrap();
            assert_eq!(
                OpenAiCompatProfile::for_url(&url),
                OpenAiCompatProfile::Generic
            );
        }
    }

    #[test]
    fn model_defaults_match_published_kimi_code_limits_and_modalities() {
        for id in [
            "k3.2-flash",
            "k3.1-pro",
            "k3.1-pro-highspeed",
            "k3",
            "kimi-for-coding",
        ] {
            let defaults = model_defaults(id).unwrap();
            assert_eq!(defaults.context_length, 1_048_576, "{id}");
            assert!(
                defaults.capabilities.tool_calling
                    && defaults.capabilities.reasoning
                    && defaults.capabilities.images
                    && defaults.capabilities.video,
                "{id}"
            );
        }
        let k3_256k = model_defaults("k3-256k").unwrap();
        assert_eq!(k3_256k.context_length, 262_144);
        assert!(k3_256k.capabilities.images && !k3_256k.capabilities.video);

        let k27_hs = model_defaults("kimi-for-coding-highspeed").unwrap();
        assert_eq!(k27_hs.context_length, 262_144);
        assert!(k27_hs.capabilities.images && k27_hs.capabilities.video);
    }

    #[tokio::test]
    async fn model_discovery_combines_catalog_flags_with_kimi_code_defaults() {
        let catalog = json!({
            "object": "list",
            "data": [
                {
                    "id": "k3.1-pro",
                    "display_name": "K3.1 Pro",
                    "created": 1_761_264_000,
                    "context_length": 262_144,
                    "supports_reasoning": true,
                    "supports_image_in": true,
                    "supports_video_in": true
                },
                {
                    "id": "k3-256k",
                    "display_name": "K3 256K"
                },
                {
                    "id": "k3-next",
                    "display_name": "K3 Next",
                    "context_length": 1_048_576,
                    "supports_reasoning": true,
                    "supports_image_in": true,
                    "supports_video_in": false
                }
            ]
        });
        let server = serve_one(200, "application/json", catalog.to_string()).await;
        let provider = OpenAiProvider::builder(format!("{}/coding/v1", server.url))
            .name("kimi-code")
            .provider(Provider::Custom("kimi-code".into()))
            .profile(OpenAiCompatProfile::KimiCode)
            .api_key("sk-kimi-test")
            .build()
            .unwrap();

        let models = provider.list_models().await.unwrap();
        let request = server.request().await;
        assert_eq!(request.line, "GET /coding/v1/models HTTP/1.1");
        assert!(
            request
                .headers
                .contains("authorization: bearer sk-kimi-test\r\n")
        );

        // Tier-reported 256K context overrides the 1M maximum for k3.1-pro.
        assert_eq!(models[0].id, "k3.1-pro");
        assert_eq!(models[0].context_length, Some(262_144));
        assert!(models[0].capabilities.reasoning && models[0].capabilities.video);

        // Omitted fields fall back to documented Kimi Code defaults.
        assert_eq!(models[1].id, "k3-256k");
        assert_eq!(models[1].context_length, Some(262_144));
        assert!(models[1].capabilities.images && !models[1].capabilities.video);

        // New model IDs pick up explicit Kimi capability booleans from /models.
        assert_eq!(models[2].id, "k3-next");
        assert_eq!(models[2].context_length, Some(1_048_576));
        assert!(
            models[2].capabilities.reasoning
                && models[2].capabilities.images
                && !models[2].capabilities.video
        );
    }

    #[tokio::test(start_paused = true)]
    async fn offline_capabilities_and_context_window_use_kimi_code_defaults() {
        let server = serve(vec![
            (
                404,
                "application/json",
                r#"{"error":"not found"}"#.to_owned(),
            ),
            (
                404,
                "application/json",
                r#"{"error":"not found"}"#.to_owned(),
            ),
            (
                404,
                "application/json",
                r#"{"error":"not found"}"#.to_owned(),
            ),
        ])
        .await;
        let provider = OpenAiProvider::builder(format!("{}/coding/v1", server.url))
            .name("kimi-code")
            .provider(Provider::Custom("kimi-code".into()))
            .profile(OpenAiCompatProfile::KimiCode)
            .api_key("sk-kimi-test")
            .build()
            .unwrap();

        let flash: Model = "kimi-code:k3.2-flash".parse().unwrap();
        let caps = provider.capabilities(&flash).await;
        assert!(caps.tool_calling && caps.reasoning && caps.images && caps.video);
        assert_eq!(provider.context_window(&flash).await, Some(1_048_576));

        let unknown: Model = "kimi-code:future-coding-model".parse().unwrap();
        let unknown_caps = provider.capabilities(&unknown).await;
        assert!(unknown_caps.tool_calling && unknown_caps.reasoning);
        let _ = server.requests().await;
    }

    #[tokio::test]
    async fn streaming_tool_loop_strips_fixed_sampling_and_preserves_reasoning_content() {
        let first_sse = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"Inspect Cargo.toml first.\"}}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_read_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}}]}}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":30,\"total_tokens\":150,\"cached_tokens\":80}}\n\n",
            "data: [DONE]\n\n",
        );
        let second_sse = concat!(
            "data: {\"id\":\"chatcmpl-2\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"Package name found.\",\"content\":\"Workspace root.\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );

        let tool = ToolDefinition {
            namespace: None,
            name: "read_file".into(),
            description: "Read a file".into(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
            deferred: false,
        };

        // Turn 1: default reasoning=Off and temperature=0.7 from AgentLlmConfig.
        let (turn1_events, turn1_requests) = run(
            |base| {
                let provider = OpenAiProvider::builder(format!("{base}coding/v1"))
                    .name("kimi-code")
                    .provider(Provider::Custom("kimi-code".into()))
                    .profile(OpenAiCompatProfile::KimiCode)
                    .api_key("sk-kimi-sub")
                    .build()
                    .unwrap();
                let mut req = CompletionRequest::new(
                    "kimi-code:k3.2-flash".parse().unwrap(),
                    vec![
                        Message::system("Be brief."),
                        Message::user("Check Cargo.toml"),
                    ],
                )
                .with_session_id("session-abc".parse::<SessionId>().unwrap());
                req.tools = vec![tool.clone()];
                req.sampling.temperature = Some("0.7".parse().unwrap());
                req.sampling.top_p = Some("0.9".parse().unwrap());
                req.sampling.presence_penalty = Some("0.2".parse().unwrap());
                provider.complete(req)
            },
            vec![(200, "text/event-stream", first_sse.to_owned())],
        )
        .await;

        let req1 = &turn1_requests[0];
        assert_eq!(req1.body["model"], "k3.2-flash");
        assert_eq!(req1.body["prompt_cache_key"], "session-abc");
        assert_eq!(req1.body["tool_choice"], "auto");
        assert_eq!(req1.body["tools"][0]["function"]["name"], "read_file");
        for forbidden in [
            "temperature",
            "top_p",
            "presence_penalty",
            "parallel_tool_calls",
            "reasoning_effort",
            "thinking",
        ] {
            assert!(
                req1.body.get(forbidden).is_none(),
                "unexpected field {forbidden}: {}",
                req1.body
            );
        }

        let mut streamed_reasoning = String::new();
        let mut call_id = String::new();
        let mut call_name = String::new();
        let mut call_args = String::new();
        let mut cached_prompt_tokens = 0;
        let mut finish = None;
        for event in turn1_events {
            match event.unwrap() {
                StreamEvent::ReasoningDelta(delta) => streamed_reasoning.push_str(&delta),
                StreamEvent::ToolCallStart { id, name, .. } => {
                    call_id = id;
                    call_name = name;
                }
                StreamEvent::ToolCallDelta { arguments, .. } => call_args.push_str(&arguments),
                StreamEvent::Usage(usage) => cached_prompt_tokens = usage.cache_read_tokens,
                StreamEvent::Finished(reason) => finish = Some(reason),
                _ => {}
            }
        }
        assert_eq!(streamed_reasoning, "Inspect Cargo.toml first.");
        assert_eq!(call_id, "call_read_1");
        assert_eq!(call_name, "read_file");
        assert_eq!(cached_prompt_tokens, 80);
        assert_eq!(finish, Some(FinishReason::ToolCalls));
        let streamed_calls = vec![ToolCall {
            id: call_id,
            name: call_name,
            arguments: serde_json::from_str(&call_args).unwrap(),
        }];

        // Turn 2: replay streamed tool call AND a second tool call with no reasoning
        // while request.reasoning is still Off; both must carry `reasoning_content`.
        let mut assistant_with_reasoning =
            Message::assistant_with_tool_calls("", streamed_calls.clone());
        assistant_with_reasoning.reasoning = Some(streamed_reasoning);

        let assistant_without_reasoning = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_read_2".into(),
                name: "read_file".into(),
                arguments: json!({"path": "README.md"}),
            }],
        );

        let (turn2_events, turn2_requests) = run(
            |base| {
                let provider = OpenAiProvider::builder(format!("{base}coding/v1"))
                    .name("kimi-code")
                    .provider(Provider::Custom("kimi-code".into()))
                    .profile(OpenAiCompatProfile::KimiCode)
                    .api_key("sk-kimi-sub")
                    .build()
                    .unwrap();
                let mut req = CompletionRequest::new(
                    "kimi-code:k3.2-flash".parse().unwrap(),
                    vec![
                        Message::user("Check Cargo.toml and README.md"),
                        assistant_with_reasoning,
                        Message::tool_result("call_read_1", "[workspace]"),
                        assistant_without_reasoning,
                        Message::tool_result("call_read_2", "# Flashmind"),
                    ],
                );
                req.reasoning = ReasoningLevel::XHigh;
                req.tools = vec![tool];
                provider.complete(req)
            },
            vec![(200, "text/event-stream", second_sse.to_owned())],
        )
        .await;

        let req2 = &turn2_requests[0];
        for request in [req1, req2] {
            assert_eq!(request.line, "POST /coding/v1/chat/completions HTTP/1.1");
            assert!(
                request
                    .headers
                    .contains("authorization: bearer sk-kimi-sub\r\n")
            );
            assert!(
                request
                    .headers
                    .contains("user-agent: flash/1.0 (flashmind labs)\r\n")
            );
        }
        assert_eq!(req2.body["reasoning_effort"], "max");
        assert_eq!(
            req2.body["messages"][1]["reasoning_content"],
            "Inspect Cargo.toml first."
        );
        assert_eq!(req2.body["messages"][2]["tool_call_id"], "call_read_1");
        assert_eq!(req2.body["messages"][3]["reasoning_content"], "");
        assert_eq!(req2.body["messages"][4]["tool_call_id"], "call_read_2");

        let mut answer = String::new();
        for event in turn2_events {
            if let StreamEvent::ContentDelta(delta) = event.unwrap() {
                answer.push_str(&delta);
            }
        }
        assert_eq!(answer, "Workspace root.");
    }
}
