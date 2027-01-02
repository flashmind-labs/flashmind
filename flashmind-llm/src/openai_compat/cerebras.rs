//! Cerebras Inference request conventions, catalog metadata, and mock tests.

use std::time::Duration;

use chrono::DateTime;
use flashmind_types::{
    CompletionRequest, ModelCapabilities, ModelInfo, ModelPricing, ReasoningLevel,
};
use reqwest::Client;
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::models::CatalogModel;

pub(crate) const DEFAULT_URL: &str = "https://api.cerebras.ai/v1";
pub(crate) const HOST: &str = "api.cerebras.ai";

pub(crate) fn public_catalog_url(models_url: &Url) -> Option<Url> {
    // Shared model metadata only describes the official Shared Inference endpoint.
    if models_url.as_str() != "https://api.cerebras.ai/v1/models" {
        return None;
    }
    models_url.join("/public/v1/models").ok()
}

pub(crate) async fn fetch_public_catalog(
    client: &Client,
    url: Url,
) -> Result<Vec<CatalogModel>, reqwest::Error> {
    let catalog: PublicCatalog = client
        .get(url)
        .timeout(Duration::from_secs(5))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(catalog
        .data
        .into_iter()
        .map(PublicModel::into_catalog)
        .collect())
}

#[derive(Deserialize)]
struct PublicCatalog {
    data: Vec<PublicModel>,
}

#[derive(Deserialize)]
struct PublicModel {
    id: String,
    name: Option<String>,
    created: Option<i64>,
    capabilities: Option<PublicCapabilities>,
    limits: Option<PublicLimits>,
    pricing: Option<PublicPricing>,
}

#[derive(Default, Deserialize)]
struct PublicCapabilities {
    function_calling: Option<bool>,
    tools: Option<bool>,
    vision: Option<bool>,
    reasoning: Option<bool>,
}

#[derive(Default, Deserialize)]
struct PublicLimits {
    max_context_length: Option<u32>,
    max_completion_tokens: Option<u32>,
}

#[derive(Default, Deserialize)]
struct PublicPricing {
    prompt: Option<Decimal>,
    completion: Option<Decimal>,
}

impl PublicModel {
    fn into_catalog(self) -> CatalogModel {
        let flags = self.capabilities.unwrap_or_default();
        let capabilities = ModelCapabilities {
            tool_calling: flags.function_calling.or(flags.tools).unwrap_or_default(),
            images: flags.vision.unwrap_or_default(),
            reasoning: flags.reasoning.unwrap_or_default(),
            ..Default::default()
        };
        let limits = self.limits.unwrap_or_default();
        let prices = self.pricing.unwrap_or_default();
        CatalogModel {
            reasoning_efforts: Vec::new(),
            info: ModelInfo {
                video: Default::default(),
                id: self.id,
                name: self.name,
                created_at: self
                    .created
                    .filter(|&created| created > 0)
                    .and_then(|created| DateTime::from_timestamp(created, 0)),
                context_length: limits.max_context_length,
                max_completion_tokens: limits.max_completion_tokens,
                categories: capabilities.categories(),
                capabilities,
                pricing: ModelPricing {
                    prompt: prices.prompt,
                    completion: prices.completion,
                    ..Default::default()
                },
                image: Default::default(),
            },
        }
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
            namespace: None,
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
        assert!(plain_on.get("reasoning_effort").is_none());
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
            namespace: None,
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
    async fn cerebras_public_catalog_loads_metadata_for_new_models_without_auth() {
        let catalog = json!({
            "object": "list",
            "data": [
                {
                    "id": "new-vision-model",
                    "name": "New Vision Model",
                    "created": 1_754_438_400,
                    "capabilities": {"tools": true, "vision": true, "reasoning": false},
                    "limits": {"max_context_length": 70_000, "max_completion_tokens": 9_000},
                    "pricing": {"prompt": "0.00000042", "completion": "0.00000123"}
                },
                {
                    "id": "new-text-model",
                    "created": 0,
                    "capabilities": {"function_calling": false, "vision": false, "reasoning": true}
                }
            ]
        });
        let server = serve_one(200, "application/json", catalog.to_string()).await;
        let url = Url::parse(&format!("{}/public/v1/models", server.url)).unwrap();
        let models = fetch_public_catalog(&crate::http::http_client(), url)
            .await
            .unwrap();
        let sent = server.request().await;
        assert_eq!(sent.line, "GET /public/v1/models HTTP/1.1");
        assert!(!sent.headers.contains("authorization:"));

        let vision = &models[0].info;
        assert_eq!(vision.id, "new-vision-model");
        assert_eq!(vision.name.as_deref(), Some("New Vision Model"));
        assert_eq!(vision.created_at.unwrap().timestamp(), 1_754_438_400);
        assert!(vision.capabilities.images && vision.capabilities.tool_calling);
        assert!(!vision.capabilities.reasoning);
        assert!(flashmind_types::ModelCategory::Vision.matches(vision));
        assert_eq!(vision.context_length, Some(70_000));
        assert_eq!(vision.max_completion_tokens, Some(9_000));
        assert_eq!(vision.pricing.prompt, Some(Decimal::new(42, 8)));
        assert_eq!(vision.pricing.completion, Some(Decimal::new(123, 8)));

        let text = &models[1].info;
        assert!(!text.capabilities.images && !text.capabilities.tool_calling);
        assert!(text.capabilities.reasoning);
        assert_eq!(text.created_at, None);
        assert_eq!(text.context_length, None);
        assert_eq!(text.pricing.prompt, None);
    }

    #[tokio::test]
    async fn cerebras_custom_endpoint_uses_its_own_catalog() {
        let catalog = json!({"data": [{"id": "qwen-3.8-27b", "context_length": 4096}]});
        let server = serve_one(200, "application/json", catalog.to_string()).await;
        let provider = OpenAiProvider::builder(format!("{}/v1", server.url))
            .profile(OpenAiCompatProfile::Cerebras)
            .api_key("example-key")
            .build()
            .unwrap();

        let models = provider.list_models().await.unwrap();
        let sent = server.request().await;
        assert_eq!(sent.line, "GET /v1/models HTTP/1.1");
        assert!(sent.headers.contains("authorization: bearer example-key"));

        let qwen: Model = "cerebras:qwen-3.8-27b".parse().unwrap();
        assert_eq!(provider.context_window(&qwen).await, Some(4096));
        let caps = provider.capabilities(&qwen).await;
        assert!(!caps.tool_calling && !caps.reasoning && !caps.images);
        assert_eq!(models[0].pricing.prompt, None);
    }

    #[test]
    fn cerebras_public_catalog_only_matches_the_official_models_endpoint() {
        let official = Url::parse("https://api.cerebras.ai/v1/models").unwrap();
        assert_eq!(
            public_catalog_url(&official).unwrap().as_str(),
            "https://api.cerebras.ai/public/v1/models"
        );
        for custom in [
            "https://proxy.example/v1/models",
            "https://api.cerebras.ai/gateway/v1/models",
            "http://api.cerebras.ai/v1/models",
        ] {
            assert!(public_catalog_url(&Url::parse(custom).unwrap()).is_none());
        }
    }
}
