//! Cerebras Inference request conventions, catalog metadata, and mock tests.

use flashmind_types::{
    CompletionRequest, ModelCapabilities, ModelInfo, ModelPricing, ReasoningLevel,
};
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};

pub(crate) const DEFAULT_URL: &str = "https://api.cerebras.ai/v1";
pub(crate) const HOST: &str = "api.cerebras.ai";

pub(crate) struct CerebrasModelDefaults {
    pub name: &'static str,
    pub context_length: u32,
    pub max_completion_tokens: Option<u32>,
    pub capabilities: ModelCapabilities,
    pub pricing: ModelPricing,
}

/// Published metadata for Cerebras Inference models, since `GET /v1/models`
/// returns only `id`, `object`, `created`, and `owned_by`.
pub fn cerebras_pricing(id: &str) -> Option<ModelPricing> {
    model_defaults(id).map(|defaults| defaults.pricing)
}

pub(crate) fn model_defaults(id: &str) -> Option<CerebrasModelDefaults> {
    let slug = normalized_slug(id);
    if slug == "gpt-oss-120b" {
        Some(CerebrasModelDefaults {
            name: "OpenAI GPT OSS 120B",
            context_length: 131_072,
            max_completion_tokens: Some(40_960),
            capabilities: ModelCapabilities {
                tool_calling: true,
                reasoning: true,
                ..Default::default()
            },
            pricing: ModelPricing {
                prompt: Some(Decimal::new(35, 8)),
                completion: Some(Decimal::new(75, 8)),
                ..Default::default()
            },
        })
    } else if slug == "qwen-3.8-27b" {
        Some(CerebrasModelDefaults {
            name: "Qwen 3.8 27B",
            context_length: 131_072,
            max_completion_tokens: None,
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: true,
                reasoning: true,
                ..Default::default()
            },
            pricing: ModelPricing {
                prompt: Some(Decimal::new(99, 8)),
                completion: Some(Decimal::new(149, 8)),
                ..Default::default()
            },
        })
    } else if slug == "inkling-2-small" {
        Some(CerebrasModelDefaults {
            name: "Inkling 2 Small",
            context_length: 262_144,
            max_completion_tokens: None,
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: true,
                reasoning: true,
                ..Default::default()
            },
            pricing: ModelPricing {
                prompt: Some(Decimal::new(19, 8)),
                completion: Some(Decimal::new(150, 8)),
                ..Default::default()
            },
        })
    } else if slug == "gemma-4-31b" {
        Some(CerebrasModelDefaults {
            name: "Gemma 4 31B",
            context_length: 131_072,
            max_completion_tokens: None,
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: true,
                reasoning: true,
                ..Default::default()
            },
            pricing: ModelPricing::default(),
        })
    } else if slug == "zai-glm-5.3-flash" {
        Some(CerebrasModelDefaults {
            name: "Z.AI GLM 5.3 Flash",
            context_length: 1_000_000,
            max_completion_tokens: None,
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: true,
                reasoning: true,
                ..Default::default()
            },
            pricing: ModelPricing::default(),
        })
    } else {
        None
    }
}

pub(crate) fn apply_catalog_defaults(info: &mut ModelInfo, has_explicit_caps: bool) {
    let Some(defaults) = model_defaults(&info.id) else {
        return;
    };
    if info.name.is_none() {
        info.name = Some(defaults.name.to_owned());
    }
    if info.context_length.is_none() {
        info.context_length = Some(defaults.context_length);
    }
    if info.max_completion_tokens.is_none() {
        info.max_completion_tokens = defaults.max_completion_tokens;
    }
    if !has_explicit_caps {
        info.capabilities = defaults.capabilities;
        info.categories = info.capabilities.categories();
    }
    if info.pricing.prompt.is_none() && info.pricing.completion.is_none() {
        info.pricing = defaults.pricing;
    }
}

/// Apply Cerebras `/v1/chat/completions` schema rules and per-model reasoning controls.
pub(crate) fn prepare_body(fields: &mut Map<String, Value>, request: &CompletionRequest) {
    // Cerebras validates request fields strictly and rejects `stream_options`;
    // streaming responses already include token usage in the final SSE chunk.
    for unsupported in ["stream_options", "modalities", "audio", "image_config"] {
        fields.remove(unsupported);
    }
    // Omit `parallel_tool_calls` when no tools are attached or when disabled,
    // because Cerebras models reject `parallel_tool_calls = false`.
    if !fields.contains_key("tools")
        || fields.get("parallel_tool_calls") == Some(&Value::Bool(false))
    {
        fields.remove("parallel_tool_calls");
    }

    let slug = normalized_slug(request.model.capability_name());
    let enabled = request.reasoning.is_on();
    let standard_efforts = [
        ReasoningLevel::Low,
        ReasoningLevel::Medium,
        ReasoningLevel::High,
    ];

    if slug.starts_with("gpt-oss-") {
        // GPT-OSS always reasons and accepts only low, medium, high.
        let effort = if enabled {
            request
                .reasoning
                .nearest(standard_efforts)
                .unwrap_or(ReasoningLevel::Medium)
        } else {
            ReasoningLevel::Low
        };
        fields.insert("reasoning_effort".into(), json!(effort.to_string()));
        if !enabled {
            fields.insert("reasoning_format".into(), json!("hidden"));
        }
    } else if slug.starts_with("zai-glm-") {
        // Z.AI GLM on Cerebras always reasons and accepts low, high, max.
        let effort = match request.reasoning {
            ReasoningLevel::Off | ReasoningLevel::Minimal | ReasoningLevel::Low => "low",
            ReasoningLevel::Medium | ReasoningLevel::High => "high",
            ReasoningLevel::XHigh | ReasoningLevel::Max => "max",
        };
        fields.insert("reasoning_effort".into(), json!(effort));
        if !enabled {
            fields.insert("reasoning_format".into(), json!("hidden"));
        }
    } else if slug.starts_with("inkling-") {
        // Inkling defaults to high effort unless explicitly set to "none".
        let effort = if enabled {
            request.reasoning.to_string()
        } else {
            "none".to_owned()
        };
        fields.insert("reasoning_effort".into(), json!(effort));
    } else if slug.starts_with("qwen-3") || slug.starts_with("qwen3") {
        // Qwen 3/3.8 defaults to high effort unless explicitly set to "none".
        let effort = if enabled {
            request
                .reasoning
                .nearest(standard_efforts)
                .unwrap_or(ReasoningLevel::High)
                .to_string()
        } else {
            "none".to_owned()
        };
        fields.insert("reasoning_effort".into(), json!(effort));
    } else if slug.starts_with("gemma-4-") || slug.starts_with("gemma4-") {
        // Gemma 4 defaults to "none" and accepts none, low, medium, high.
        let effort = if enabled {
            request
                .reasoning
                .nearest(standard_efforts)
                .unwrap_or(ReasoningLevel::Medium)
                .to_string()
        } else {
            "none".to_owned()
        };
        fields.insert("reasoning_effort".into(), json!(effort));
    } else if enabled && let Some(level) = request.reasoning.nearest(standard_efforts) {
        fields.insert("reasoning_effort".into(), json!(level.to_string()));
    }
}

fn normalized_slug(id: &str) -> String {
    let lower = id.trim().to_ascii_lowercase();
    lower
        .rsplit_once('/')
        .map_or(lower.as_str(), |(_, bare)| bare)
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::OpenAiProvider;
    use crate::openai_compat::OpenAiCompatProfile;
    use crate::request_builder::{RequestConfig, build_openai_compat_request};
    use crate::test_server::{serve, serve_one};
    use flashmind_types::{
        FinishReason, LlmProvider, Message, Model, Provider, StreamEvent, ToolCall, ToolDefinition,
    };
    use futures_util::StreamExt;

    fn build_body(model: &str, level: ReasoningLevel, tools: Vec<ToolDefinition>) -> Value {
        let mut request = CompletionRequest::new(model.parse().unwrap(), vec![Message::user("hi")]);
        request.reasoning = level;
        request.tools = tools;
        let (base, _) = build_openai_compat_request(&request, &RequestConfig::default());
        let mut body = serde_json::to_value(base).unwrap();
        OpenAiCompatProfile::Cerebras.prepare_body(&mut body, &request, None, &[]);
        body
    }

    #[test]
    fn cerebras_strips_unsupported_fields_and_keeps_parallel_tools_only_with_tools() {
        let plain = build_body("cerebras:gpt-oss-120b", ReasoningLevel::Off, vec![]);
        assert!(plain.get("stream_options").is_none());
        assert!(plain.get("chat_template_kwargs").is_none());
        assert!(plain.get("skip_special_tokens").is_none());
        assert!(plain.get("parallel_tool_calls").is_none());
        assert!(plain.get("prompt_cache_key").is_none());

        let tool = ToolDefinition {
            name: "read_file".into(),
            description: "Read a file".into(),
            parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            deferred: false,
        };
        let with_tools = build_body("cerebras:gpt-oss-120b", ReasoningLevel::Medium, vec![tool]);
        assert!(with_tools.get("stream_options").is_none());
        assert_eq!(with_tools["parallel_tool_calls"], true);
        assert_eq!(with_tools["tool_choice"], "auto");
        assert_eq!(with_tools["tools"][0]["function"]["name"], "read_file");
    }

    #[test]
    fn cerebras_maps_reasoning_efforts_per_documented_model_family() {
        use ReasoningLevel::*;

        let gpt_off = build_body("cerebras:gpt-oss-120b", Off, vec![]);
        assert_eq!(gpt_off["reasoning_effort"], "low");
        assert_eq!(gpt_off["reasoning_format"], "hidden");
        let gpt_max = build_body("cerebras:gpt-oss-120b", Max, vec![]);
        assert_eq!(gpt_max["reasoning_effort"], "high");
        assert!(gpt_max.get("reasoning_format").is_none());

        let glm_off = build_body("cerebras:zai-glm-5.3-flash", Off, vec![]);
        assert_eq!(glm_off["reasoning_effort"], "low");
        assert_eq!(glm_off["reasoning_format"], "hidden");
        let glm_med = build_body("cerebras:zai-glm-5.3-flash", Medium, vec![]);
        assert_eq!(glm_med["reasoning_effort"], "high");
        let glm_max = build_body("cerebras:zai-glm-5.3-flash", Max, vec![]);
        assert_eq!(glm_max["reasoning_effort"], "max");

        let inkling_off = build_body("cerebras:inkling-2-small", Off, vec![]);
        assert_eq!(inkling_off["reasoning_effort"], "none");
        let inkling_xhigh = build_body("cerebras:inkling-2-small", XHigh, vec![]);
        assert_eq!(inkling_xhigh["reasoning_effort"], "xhigh");
        let inkling_min = build_body("cerebras:inkling-2-small", Minimal, vec![]);
        assert_eq!(inkling_min["reasoning_effort"], "minimal");

        let qwen_off = build_body("cerebras:qwen-3.8-27b", Off, vec![]);
        assert_eq!(qwen_off["reasoning_effort"], "none");
        let qwen_xhigh = build_body("cerebras:qwen-3.8-27b", XHigh, vec![]);
        assert_eq!(qwen_xhigh["reasoning_effort"], "high");

        let gemma_off = build_body("cerebras:gemma-4-31b", Off, vec![]);
        assert_eq!(gemma_off["reasoning_effort"], "none");
        assert!(gemma_off.get("reasoning_format").is_none());
        let gemma_high = build_body("cerebras:gemma-4-31b", High, vec![]);
        assert_eq!(gemma_high["reasoning_effort"], "high");

        let plain_off = build_body("cerebras:llama3.1-8b", Off, vec![]);
        assert!(plain_off.get("reasoning_effort").is_none());
        let plain_on = build_body("cerebras:llama3.1-8b", XHigh, vec![]);
        assert_eq!(plain_on["reasoning_effort"], "high");
    }

    #[tokio::test]
    async fn cerebras_streams_text_reasoning_and_usage_without_stream_options() {
        let sse = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"qwen-3.8-27b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning\":\"Check facts. \"}}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"qwen-3.8-27b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Fast \"}}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"qwen-3.8-27b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"wafer.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":18,\"completion_tokens\":9,\"total_tokens\":27}}\n\n",
            "data: [DONE]\n\n",
        );
        let server = serve_one(200, "text/event-stream", sse.into()).await;
        let provider = OpenAiProvider::builder(format!("{}/v1", server.url))
            .name("cerebras")
            .provider(Provider::Custom("cerebras".into()))
            .profile(OpenAiCompatProfile::Cerebras)
            .api_key("test-cerebras-key")
            .build()
            .unwrap();

        let mut request = CompletionRequest::new(
            "cerebras:qwen-3.8-27b".parse().unwrap(),
            vec![Message::user("Describe Cerebras.")],
        );
        request.reasoning = ReasoningLevel::Medium;

        let events: Vec<StreamEvent> = provider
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
                .contains("authorization: bearer test-cerebras-key\r\n")
        );
        assert_eq!(sent.body["model"], "qwen-3.8-27b");
        assert_eq!(sent.body["stream"], true);
        assert!(sent.body.get("stream_options").is_none());
        assert_eq!(sent.body["reasoning_effort"], "medium");

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tokens = None;
        let mut finish = None;
        for event in events {
            match event {
                StreamEvent::ReasoningDelta(delta) => reasoning.push_str(&delta),
                StreamEvent::ContentDelta(delta) => content.push_str(&delta),
                StreamEvent::Usage(usage) => {
                    tokens = Some((usage.prompt_tokens, usage.completion_tokens))
                }
                StreamEvent::Finished(reason) => finish = Some(reason),
                _ => {}
            }
        }
        assert_eq!(reasoning, "Check facts. ");
        assert_eq!(content, "Fast wafer.");
        assert_eq!(tokens, Some((18, 9)));
        assert_eq!(finish, Some(FinishReason::Stop));
    }

    #[tokio::test]
    async fn cerebras_streams_parallel_tool_calls_and_replays_assistant_reasoning() {
        let sse = concat!(
            "data: {\"id\":\"chatcmpl-2\",\"model\":\"inkling-2-small\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"Need two files.\"}}]}\n\n",
            "data: {\"id\":\"chatcmpl-2\",\"model\":\"inkling-2-small\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"\"}}]}}]}\n\n",
            "data: {\"id\":\"chatcmpl-2\",\"model\":\"inkling-2-small\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"a.rs\\\"}\"}},{\"index\":1,\"id\":\"call_b\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\"}\"}}]}}]}\n\n",
            "data: {\"id\":\"chatcmpl-2\",\"model\":\"inkling-2-small\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":14,\"total_tokens\":44}}\n\n",
            "data: [DONE]\n\n",
        );
        let followup_sse = concat!(
            "data: {\"id\":\"chatcmpl-3\",\"model\":\"inkling-2-small\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Both read.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":4,\"total_tokens\":54}}\n\n",
            "data: [DONE]\n\n",
        );
        let server = serve(vec![
            (200, "text/event-stream", sse.into()),
            (200, "text/event-stream", followup_sse.into()),
        ])
        .await;
        let provider = OpenAiProvider::builder(format!("{}/v1", server.url))
            .name("cerebras")
            .provider(Provider::Custom("cerebras".into()))
            .profile(OpenAiCompatProfile::Cerebras)
            .api_key("test-cerebras-key")
            .build()
            .unwrap();

        let tool = ToolDefinition {
            name: "read_file".into(),
            description: "Read file contents".into(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }),
            deferred: false,
        };

        let mut turn1 = CompletionRequest::new(
            "cerebras:inkling-2-small".parse().unwrap(),
            vec![Message::user("Read a.rs and b.rs")],
        );
        turn1.reasoning = ReasoningLevel::High;
        turn1.tools = vec![tool.clone()];

        let events1: Vec<StreamEvent> = provider
            .complete(turn1)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();

        let mut starts = Vec::new();
        let mut args = [String::new(), String::new()];
        let mut finish1 = None;
        for event in events1 {
            match event {
                StreamEvent::ToolCallStart { index, id, name } => starts.push((index, id, name)),
                StreamEvent::ToolCallDelta { index, arguments } => args[index].push_str(&arguments),
                StreamEvent::Finished(reason) => finish1 = Some(reason),
                _ => {}
            }
        }
        assert_eq!(
            starts,
            vec![
                (0, "call_a".to_owned(), "read_file".to_owned()),
                (1, "call_b".to_owned(), "read_file".to_owned()),
            ]
        );
        assert_eq!(args[0], "{\"path\":\"a.rs\"}");
        assert_eq!(args[1], "{\"path\":\"b.rs\"}");
        assert_eq!(finish1, Some(FinishReason::ToolCalls));

        let mut assistant = Message::assistant_with_tool_calls(
            "",
            vec![
                ToolCall {
                    id: "call_a".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "a.rs"}),
                },
                ToolCall {
                    id: "call_b".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "b.rs"}),
                },
            ],
        );
        assistant.reasoning = Some("Need two files.".into());

        let mut turn2 = CompletionRequest::new(
            "cerebras:inkling-2-small".parse().unwrap(),
            vec![
                Message::user("Read a.rs and b.rs"),
                assistant,
                Message::tool_result("call_a", "fn a() {}"),
                Message::tool_result("call_b", "fn b() {}"),
            ],
        );
        turn2.reasoning = ReasoningLevel::High;
        turn2.tools = vec![tool];

        let events2: Vec<StreamEvent> = provider
            .complete(turn2)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(
            events2
                .iter()
                .any(|e| matches!(e, StreamEvent::ContentDelta(t) if t == "Both read."))
        );

        let sent = server.requests().await;
        assert_eq!(sent.len(), 2);
        let (sent1, sent2) = (&sent[0], &sent[1]);
        assert_eq!(sent1.body["parallel_tool_calls"], true);
        assert_eq!(sent1.body["tool_choice"], "auto");
        assert!(sent1.body.get("stream_options").is_none());

        assert_eq!(sent2.body["messages"][1]["reasoning"], "Need two files.");
        assert_eq!(sent2.body["messages"][1]["tool_calls"][0]["id"], "call_a");
        assert_eq!(sent2.body["messages"][1]["tool_calls"][1]["id"], "call_b");
        assert_eq!(sent2.body["messages"][2]["tool_call_id"], "call_a");
        assert_eq!(sent2.body["messages"][3]["tool_call_id"], "call_b");
    }

    #[tokio::test]
    async fn cerebras_catalog_populates_limits_capabilities_and_pricing() {
        let catalog = json!({
            "object": "list",
            "data": [
                {"id": "gpt-oss-120b", "object": "model", "created": 1_754_438_400, "owned_by": "OpenAI"},
                {"id": "qwen-3.8-27b", "object": "model", "created": 1_754_438_400, "owned_by": "Alibaba"},
                {"id": "inkling-2-small", "object": "model", "created": 1_754_438_400, "owned_by": "Thinking Machines"}
            ]
        });
        let server = serve_one(200, "application/json", catalog.to_string()).await;
        let provider = OpenAiProvider::builder(format!("{}/v1", server.url))
            .name("cerebras")
            .provider(Provider::Custom("cerebras".into()))
            .profile(OpenAiCompatProfile::Cerebras)
            .api_key("test-cerebras-key")
            .build()
            .unwrap();

        let models = provider.list_models().await.unwrap();
        assert_eq!(models.len(), 3);
        let sent = server.request().await;
        assert_eq!(sent.line, "GET /v1/models HTTP/1.1");

        let gpt: Model = "cerebras:gpt-oss-120b".parse().unwrap();
        assert_eq!(provider.context_window(&gpt).await, Some(131_072));
        let gpt_caps = provider.capabilities(&gpt).await;
        assert!(gpt_caps.tool_calling && gpt_caps.reasoning && !gpt_caps.images);

        let qwen: Model = "cerebras:qwen-3.8-27b".parse().unwrap();
        assert_eq!(provider.context_window(&qwen).await, Some(131_072));
        let qwen_caps = provider.capabilities(&qwen).await;
        assert!(qwen_caps.tool_calling && qwen_caps.reasoning && qwen_caps.images);

        let inkling_info = models.iter().find(|m| m.id == "inkling-2-small").unwrap();
        assert_eq!(inkling_info.context_length, Some(262_144));
        assert_eq!(inkling_info.pricing.prompt, Some(Decimal::new(19, 8)));
        assert_eq!(inkling_info.pricing.completion, Some(Decimal::new(150, 8)));
    }
}
