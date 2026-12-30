//! NVIDIA NIM request and catalog conventions on the shared chat completions transport.
//!
//! Hosted NVIDIA NIM endpoints live at `https://integrate.api.nvidia.com/v1`;
//! self-hosted NIM containers expose the same `/v1/chat/completions` and
//! `/v1/models` paths.
//! See <https://docs.nvidia.com/nim/large-language-models/latest/reference/api-reference>.

use flashmind_types::{CompletionRequest, ModelCapabilities, ReasoningLevel, Role};
use serde_json::{Map, Value, json};

pub const DEFAULT_BASE_URL: &str = "https://integrate.api.nvidia.com/v1";
pub(crate) const HOST: &str = "integrate.api.nvidia.com";

pub(crate) fn prepare_body(fields: &mut Map<String, Value>, request: &CompletionRequest) {
    // Hosted NIM per-model schemas reject unrecognized top-level OpenAI extensions with HTTP 422.
    fields.remove("parallel_tool_calls");
    fields.remove("stream_options");

    let model = request.model.capability_name().to_ascii_lowercase();
    if request.reasoning.is_on() {
        apply_reasoning(fields, &model, request.reasoning);
    }

    // Only Kimi endpoints on NIM accept reasoning_content in input messages; other
    // NIM model schemas reject unknown Message fields with HTTP 422.
    if is_kimi(&model)
        && let Some(messages) = fields.get_mut("messages").and_then(Value::as_array_mut)
    {
        for (message, source) in messages.iter_mut().zip(&request.messages) {
            if source.role != Role::Assistant {
                continue;
            }
            if let Some(reasoning) = source.reasoning.as_ref().filter(|text| !text.is_empty()) {
                message["reasoning_content"] = json!(reasoning);
            } else if request.reasoning.is_on()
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

pub(crate) fn apply_model_capabilities(id: &str, capabilities: &mut ModelCapabilities) {
    let lower = id.to_ascii_lowercase();
    let slug = lower.rsplit('/').next().unwrap_or(&lower);

    if slug.starts_with("nemotron-3")
        || slug.starts_with("gpt-oss-")
        || slug.starts_with("qwq-")
        || slug.starts_with("deepseek-v4")
        || slug.starts_with("kimi-k3")
        || slug.contains("reasoning")
        || slug.contains("thinking")
    {
        capabilities.reasoning = true;
    }

    if slug.ends_with("-vl")
        || slug.contains("-vl-")
        || slug.contains("vision")
        || lower.starts_with("nvidia/neva-")
        || lower.starts_with("nvidia/vila")
    {
        capabilities.images = true;
    }
}

fn apply_reasoning(fields: &mut Map<String, Value>, model: &str, level: ReasoningLevel) {
    let slug = model.rsplit('/').next().unwrap_or(model);
    if slug.starts_with("qwen3") {
        fields.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": true}),
        );
        return;
    }
    let supported: &[ReasoningLevel] = if slug.starts_with("nemotron-3") {
        &[ReasoningLevel::Low, ReasoningLevel::High]
    } else if slug.starts_with("deepseek-v4") {
        &[ReasoningLevel::High, ReasoningLevel::Max]
    } else if slug.starts_with("kimi-k3") {
        &[
            ReasoningLevel::Low,
            ReasoningLevel::Medium,
            ReasoningLevel::High,
            ReasoningLevel::Max,
        ]
    } else if slug.starts_with("gpt-oss-") {
        &[
            ReasoningLevel::Low,
            ReasoningLevel::Medium,
            ReasoningLevel::High,
        ]
    } else {
        return;
    };
    if let Some(nearest) = level.nearest(supported.iter().copied()) {
        fields.insert("reasoning_effort".into(), json!(nearest.to_string()));
    }
}

fn is_kimi(model: &str) -> bool {
    let slug = model.rsplit('/').next().unwrap_or(model);
    slug.starts_with("kimi-")
}

#[cfg(test)]
mod tests {
    use futures_util::StreamExt;
    use serde_json::json;
    use url::Url;

    use super::*;
    use crate::openai::OpenAiProvider;
    use crate::openai_compat::{OpenAiCompatProfile, endpoint_url};
    use crate::test_server::{serve, serve_one};
    use flashmind_types::{
        CompletionRequest, FinishReason, LlmError, LlmErrorKind, LlmProvider, Message, Provider,
        ReasoningLevel, SessionId, StreamEvent, ToolCall, ToolDefinition,
    };

    fn test_provider(base_url: String) -> OpenAiProvider {
        OpenAiProvider::builder(base_url)
            .name("nvidia")
            .provider(Provider::Custom("nvidia".into()))
            .profile(OpenAiCompatProfile::Nvidia)
            .api_key("test-nvidia-key")
            .build()
            .unwrap()
    }

    #[test]
    fn profile_resolves_default_url_and_host() {
        let url = Url::parse(
            OpenAiCompatProfile::Nvidia
                .default_url()
                .expect("default URL"),
        )
        .unwrap();
        assert_eq!(url.as_str(), DEFAULT_BASE_URL);
        assert_eq!(
            OpenAiCompatProfile::for_url(&url),
            OpenAiCompatProfile::Nvidia
        );
        assert_eq!(
            endpoint_url(&url, "v1/chat/completions").as_str(),
            "https://integrate.api.nvidia.com/v1/chat/completions"
        );
        assert_eq!(
            endpoint_url(&url, "v1/models").as_str(),
            "https://integrate.api.nvidia.com/v1/models"
        );
    }

    #[tokio::test]
    async fn streams_text_and_strips_unsupported_openai_extensions() {
        let sse = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"meta/llama-3.3-70b-instruct\",",
            "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"GPU \"}}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"meta/llama-3.3-70b-instruct\",",
            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ready.\"},\"finish_reason\":\"stop\"}],",
            "\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":3,\"total_tokens\":17}}\n\n",
            "data: [DONE]\n\n",
        );
        let server = serve_one(200, "text/event-stream", sse.into()).await;
        let provider = test_provider(format!("{}/v1", server.url));

        let mut request = CompletionRequest::new(
            "nvidia:meta/llama-3.3-70b-instruct".parse().unwrap(),
            vec![Message::developer("Be brief."), Message::user("Status?")],
        )
        .with_session_id("session-1".parse::<SessionId>().unwrap());
        request.sampling.top_k = Some(40);
        request.sampling.min_p = Some("0.05".parse().unwrap());
        request.sampling.repetition_penalty = Some("1.1".parse().unwrap());

        let events: Vec<_> = provider
            .complete(request)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();

        let sent = server.request().await;
        assert_eq!(sent.line, "POST /v1/chat/completions HTTP/1.1");
        assert!(
            sent.headers
                .contains("authorization: bearer test-nvidia-key\r\n")
        );
        assert_eq!(sent.body["model"], "meta/llama-3.3-70b-instruct");
        assert_eq!(sent.body["stream"], true);
        assert_eq!(sent.body["messages"][0]["role"], "user");
        assert_eq!(
            sent.body["messages"][0]["content"],
            "<system>\nBe brief.\n</system>"
        );
        for stripped in [
            "parallel_tool_calls",
            "stream_options",
            "chat_template_kwargs",
            "skip_special_tokens",
            "top_k",
            "min_p",
            "repetition_penalty",
            "prompt_cache_key",
            "reasoning_effort",
        ] {
            assert!(
                sent.body.get(stripped).is_none(),
                "unexpected field: {stripped}"
            );
        }

        let mut text = String::new();
        let mut tokens = None;
        let mut finish = None;
        for event in events {
            match event {
                StreamEvent::ContentDelta(delta) => text.push_str(&delta),
                StreamEvent::Usage(usage) => {
                    tokens = Some((usage.prompt_tokens, usage.completion_tokens))
                }
                StreamEvent::Finished(reason) => finish = Some(reason),
                _ => {}
            }
        }
        assert_eq!(text, "GPU ready.");
        assert_eq!(tokens, Some((14, 3)));
        assert_eq!(finish, Some(FinishReason::Stop));
    }

    #[tokio::test]
    async fn streams_chunked_tool_calls_and_sends_multi_turn_tool_results() {
        let first_turn = concat!(
            "data: {\"id\":\"chatcmpl-tool\",\"model\":\"nvidia/nemotron-3-super-120b-a12b\",",
            "\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Need directory listing.\"}}]}\n\n",
            "data: {\"id\":\"chatcmpl-tool\",\"choices\":[{\"index\":0,\"delta\":{",
            "\"tool_calls\":[{\"index\":0,\"id\":\"call_nim_1\",\"type\":\"function\",",
            "\"function\":{\"name\":\"list_files\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
            "data: {\"id\":\"chatcmpl-tool\",\"choices\":[{\"index\":0,\"delta\":{",
            "\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\".\\\"}\"}}]},",
            "\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let second_turn = concat!(
            "data: {\"id\":\"chatcmpl-done\",\"choices\":[{\"index\":0,",
            "\"delta\":{\"content\":\"Found Cargo.toml.\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let server = serve(vec![
            (200, "text/event-stream", first_turn.into()),
            (200, "text/event-stream", second_turn.into()),
        ])
        .await;
        let provider = test_provider(format!("{}/v1", server.url));
        let tool = ToolDefinition {
            name: "list_files".into(),
            description: "List directory entries".into(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
            deferred: false,
        };

        let mut req1 = CompletionRequest::new(
            "nvidia:nvidia/nemotron-3-super-120b-a12b".parse().unwrap(),
            vec![Message::user("Check files")],
        );
        req1.tools = vec![tool.clone()];
        req1.reasoning = ReasoningLevel::Medium;

        let events1: Vec<_> = provider
            .complete(req1)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();

        assert!(events1.iter().any(|e| matches!(
            e,
            StreamEvent::ReasoningDelta(text) if text == "Need directory listing."
        )));
        assert!(events1.iter().any(|e| matches!(
            e,
            StreamEvent::ToolCallStart { index: 0, id, name }
                if id == "call_nim_1" && name == "list_files"
        )));
        let args: String = events1
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments,
                } => Some(arguments.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(args, r#"{"path":"."}"#);
        assert!(matches!(
            events1.last(),
            Some(StreamEvent::Finished(FinishReason::ToolCalls))
        ));

        let mut assistant = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_nim_1".into(),
                name: "list_files".into(),
                arguments: json!({"path": "."}),
            }],
        );
        assistant.reasoning = Some("Need directory listing.".into());

        let mut req2 = CompletionRequest::new(
            "nvidia:nvidia/nemotron-3-super-120b-a12b".parse().unwrap(),
            vec![
                Message::user("Check files"),
                assistant,
                Message::tool_result("call_nim_1", "Cargo.toml"),
            ],
        );
        req2.tools = vec![tool];
        req2.reasoning = ReasoningLevel::High;

        let events2: Vec<_> = provider
            .complete(req2)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(events2.iter().any(|e| matches!(
            e,
            StreamEvent::ContentDelta(text) if text == "Found Cargo.toml."
        )));

        let requests = server.requests().await;
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].body["tools"][0]["function"]["name"],
            "list_files"
        );
        assert_eq!(requests[0].body["tool_choice"], "auto");
        // Nemotron-3 accepts low or high; Medium rounds to low on a tie.
        assert_eq!(requests[0].body["reasoning_effort"], "low");
        assert_eq!(requests[1].body["reasoning_effort"], "high");
        assert_eq!(
            requests[1].body["messages"][1]["tool_calls"][0]["id"],
            "call_nim_1"
        );
        // Strict Nemotron Message schema rejects reasoning_content on input messages.
        assert!(
            requests[1].body["messages"][1]
                .get("reasoning_content")
                .is_none()
        );
        assert_eq!(requests[1].body["messages"][2]["role"], "tool");
        assert_eq!(
            requests[1].body["messages"][2]["tool_call_id"],
            "call_nim_1"
        );
    }

    #[test]
    fn maps_reasoning_controls_per_documented_nim_model_family() {
        let prepared = |model: &str, level: ReasoningLevel| {
            let mut assistant = Message::assistant_with_tool_calls(
                "",
                vec![ToolCall {
                    id: "call_1".into(),
                    name: "lookup".into(),
                    arguments: json!({}),
                }],
            );
            assistant.reasoning = Some("prior trace".into());
            let mut request = CompletionRequest::new(
                model.parse().unwrap(),
                vec![
                    Message::user("hi"),
                    assistant,
                    Message::tool_result("call_1", "ok"),
                ],
            );
            request.reasoning = level;
            let (base, _) = crate::request_builder::build_openai_compat_request(
                &request,
                &crate::request_builder::RequestConfig::default(),
            );
            let mut body = serde_json::to_value(base).unwrap();
            OpenAiCompatProfile::Nvidia.prepare_body(&mut body, &request, None, &[]);
            body
        };

        let qwen = prepared("nvidia:qwen/qwen3.5-122b-a10b", ReasoningLevel::High);
        assert_eq!(qwen["chat_template_kwargs"]["enable_thinking"], true);
        assert!(qwen.get("reasoning_effort").is_none());

        let deepseek = prepared("nvidia:deepseek-ai/deepseek-v4-flash", ReasoningLevel::Low);
        assert_eq!(deepseek["reasoning_effort"], "high");

        let deepseek_max = prepared("nvidia:deepseek-ai/deepseek-v4-flash", ReasoningLevel::Max);
        assert_eq!(deepseek_max["reasoning_effort"], "max");

        let gpt_oss = prepared("nvidia:openai/gpt-oss-120b", ReasoningLevel::Max);
        assert_eq!(gpt_oss["reasoning_effort"], "high");

        let kimi = prepared("nvidia:moonshotai/kimi-k3.1-pro", ReasoningLevel::Max);
        assert_eq!(kimi["reasoning_effort"], "max");
        assert_eq!(kimi["messages"][1]["reasoning_content"], "prior trace");

        let llama = prepared("nvidia:meta/llama-3.3-70b-instruct", ReasoningLevel::High);
        assert!(llama.get("reasoning_effort").is_none());
        assert!(llama.get("chat_template_kwargs").is_none());
        assert!(llama["messages"][1].get("reasoning_content").is_none());
    }

    #[tokio::test]
    async fn discovers_models_and_classifies_http_errors() {
        let catalog = json!({
            "object": "list",
            "data": [
                {
                    "id": "nvidia/nemotron-3-super-120b-a12b",
                    "object": "model",
                    "created": 1735689600,
                    "owned_by": "nvidia",
                    "context_length": 131072
                },
                {
                    "id": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                    "object": "model",
                    "created": 1735689600,
                    "owned_by": "nvidia"
                }
            ]
        });
        let server = serve(vec![
            (200, "application/json", catalog.to_string()),
            (
                401,
                "application/json",
                r#"{"detail":"Authentication failed"}"#.into(),
            ),
        ])
        .await;
        let provider = test_provider(format!("{}/v1", server.url));

        let models = provider.list_models().await.expect("catalog");
        assert_eq!(models.len(), 2);
        assert!(models[0].capabilities.tool_calling && models[0].capabilities.reasoning);
        assert!(!models[0].capabilities.images);
        assert!(models[1].capabilities.reasoning && models[1].capabilities.images);

        let model: flashmind_types::Model =
            "nvidia:nvidia/nemotron-3-super-120b-a12b".parse().unwrap();
        assert_eq!(provider.context_window(&model).await, Some(131072));

        let events: Vec<_> = provider
            .complete(CompletionRequest::new(model, vec![Message::user("hi")]))
            .collect()
            .await;
        let err = events[0].as_ref().unwrap_err();
        let classified = err.downcast_ref::<LlmError>().expect("classified LlmError");
        assert_eq!(classified.kind, LlmErrorKind::Configuration);

        let requests = server.requests().await;
        assert_eq!(requests[0].line, "GET /v1/models HTTP/1.1");
        assert_eq!(requests[1].line, "POST /v1/chat/completions HTTP/1.1");
    }
}
