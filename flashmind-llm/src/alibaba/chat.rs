//! URL routing and OpenAI-compatible chat request rules for Alibaba DashScope and Coding Plan.

use flashmind_types::{CompletionRequest, ReasoningLevel, Role};
use serde_json::{Value, json};
use url::Url;

use crate::openai_compat::OpenAiCompatProfile;

/// Infer an Alibaba profile from an exact DashScope or Model Studio MaaS hostname.
pub(crate) fn profile_for_url(url: &Url) -> Option<OpenAiCompatProfile> {
    let host = url.host_str()?;
    match host {
        "coding-intl.dashscope.aliyuncs.com" | "coding.dashscope.aliyuncs.com" => {
            Some(OpenAiCompatProfile::AlibabaCoding)
        }
        "dashscope-intl.aliyuncs.com" | "dashscope.aliyuncs.com" | "dashscope-us.aliyuncs.com" => {
            Some(OpenAiCompatProfile::Alibaba)
        }
        _ if host.ends_with(".maas.aliyuncs.com") && !host.starts_with("coding") => {
            Some(OpenAiCompatProfile::Alibaba)
        }
        _ => None,
    }
}

/// Resolve a native DashScope `/api/v1/...` endpoint from a configured compatible or API base URL.
pub(crate) fn dashscope_api_url(base: &Url, endpoint: &str) -> Url {
    let mut url = base.clone();
    let prefix = base.path().trim_end_matches('/');
    let root = prefix
        .strip_suffix("/compatible-mode/v1")
        .or_else(|| prefix.strip_suffix("/api/v1"))
        .or_else(|| prefix.strip_suffix("/v1"))
        .unwrap_or(prefix);
    let endpoint = endpoint.trim_start_matches('/');
    url.set_path(&format!("{root}/api/v1/{endpoint}"));
    url
}

/// Apply DashScope and Coding Plan chat completion parameters and assistant reasoning replay.
pub(crate) fn prepare_chat_body(body: &mut Value, request: &CompletionRequest) {
    let Some(fields) = body.as_object_mut() else {
        return;
    };
    if fields.get("tools").is_none() {
        fields.remove("parallel_tool_calls");
    }

    let model = request.model.capability_name();
    let known = super::model_defaults(model);
    let enabled = request.reasoning.is_on()
        && known
            .as_ref()
            .is_none_or(|model| model.capabilities.reasoning);
    if enabled {
        fields.insert("enable_thinking".into(), json!(true));
        fields.insert(
            "thinking_budget".into(),
            json!(thinking_budget(request.reasoning)),
        );
    } else if known.is_some_and(|model| model.capabilities.reasoning) {
        fields.insert("enable_thinking".into(), json!(false));
    }

    if let Some(messages) = fields.get_mut("messages").and_then(Value::as_array_mut) {
        for (message, source) in messages.iter_mut().zip(&request.messages) {
            if source.role != Role::Assistant {
                continue;
            }
            if let Some(reasoning) = source.reasoning.as_ref().filter(|text| !text.is_empty()) {
                message["reasoning_content"] = json!(reasoning);
            } else if enabled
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

fn thinking_budget(level: ReasoningLevel) -> u32 {
    match level {
        ReasoningLevel::Off | ReasoningLevel::Minimal => 1_024,
        ReasoningLevel::Low => 2_048,
        ReasoningLevel::Medium => 8_192,
        ReasoningLevel::High => 16_384,
        ReasoningLevel::XHigh => 32_768,
        ReasoningLevel::Max => 65_536,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_builder::{RequestConfig, build_openai_compat_request};
    use flashmind_types::{Message, ToolCall, ToolDefinition};

    #[test]
    fn maps_compatible_and_workspace_urls_to_native_dashscope_api_paths() {
        for (base, expected) in [
            (
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                "/api/v1/services/aigc/multimodal-generation/generation",
            ),
            (
                "https://dashscope.aliyuncs.com/compatible-mode/v1/",
                "/api/v1/services/aigc/multimodal-generation/generation",
            ),
            (
                "https://ws-example.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
                "/api/v1/services/aigc/multimodal-generation/generation",
            ),
            (
                "https://dashscope-intl.aliyuncs.com/api/v1",
                "/api/v1/services/aigc/multimodal-generation/generation",
            ),
            (
                "http://127.0.0.1:9000/gateway/compatible-mode/v1",
                "/gateway/api/v1/services/aigc/multimodal-generation/generation",
            ),
        ] {
            let base = Url::parse(base).unwrap();
            let resolved =
                dashscope_api_url(&base, "services/aigc/multimodal-generation/generation");
            assert_eq!(resolved.path(), expected);
        }
    }

    #[test]
    fn classifies_dashscope_maas_and_coding_plan_hosts() {
        for (raw, expected) in [
            (
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                Some(OpenAiCompatProfile::Alibaba),
            ),
            (
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                Some(OpenAiCompatProfile::Alibaba),
            ),
            (
                "https://dashscope-us.aliyuncs.com/compatible-mode/v1",
                Some(OpenAiCompatProfile::Alibaba),
            ),
            (
                "https://ws-example.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
                Some(OpenAiCompatProfile::Alibaba),
            ),
            (
                "https://coding-intl.dashscope.aliyuncs.com/v1",
                Some(OpenAiCompatProfile::AlibabaCoding),
            ),
            (
                "https://coding.dashscope.aliyuncs.com/v1",
                Some(OpenAiCompatProfile::AlibabaCoding),
            ),
            ("https://proxy.example/v1", None),
        ] {
            let url = Url::parse(raw).unwrap();
            assert_eq!(profile_for_url(&url), expected, "{raw}");
        }
    }

    #[test]
    fn prepares_thinking_tools_and_reasoning_replay() {
        let mut assistant = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_1".into(),
                name: "lookup".into(),
                arguments: json!({"q": "test"}),
            }],
        );
        assistant.reasoning = Some("step one".into());
        let mut request = CompletionRequest::new(
            "alibaba:qwen3.5-plus".parse().unwrap(),
            vec![
                Message::user("hi"),
                assistant,
                Message::tool_result("call_1", "ok"),
            ],
        );
        request.reasoning = ReasoningLevel::High;
        request.tools = vec![ToolDefinition {
            namespace: None,
            name: "lookup".into(),
            description: "Search".into(),
            parameters: json!({"type": "object"}),
            deferred: false,
        }];
        let (base, _) = build_openai_compat_request(&request, &RequestConfig::default());
        let mut body = serde_json::to_value(base).unwrap();
        OpenAiCompatProfile::Alibaba.prepare_body(&mut body, &request, None, &[]);

        assert_eq!(body["enable_thinking"], true);
        assert_eq!(body["thinking_budget"], 16_384);
        assert!(body.get("reasoning_effort").is_none());
        assert_eq!(body["parallel_tool_calls"], true);
        assert_eq!(body["messages"][1]["reasoning_content"], "step one");

        // Hybrid thinking models explicitly disable thinking when Off, while pure thinking models omit it.
        let off = CompletionRequest::new("alibaba:qwen3.5-plus".parse().unwrap(), vec![]);
        let (base, _) = build_openai_compat_request(&off, &RequestConfig::default());
        let mut off_body = serde_json::to_value(base).unwrap();
        OpenAiCompatProfile::Alibaba.prepare_body(&mut off_body, &off, None, &[]);
        assert_eq!(off_body["enable_thinking"], false);
        assert!(off_body.get("parallel_tool_calls").is_none());

        let pure = CompletionRequest::new("alibaba:qwq-plus".parse().unwrap(), vec![]);
        let (base, _) = build_openai_compat_request(&pure, &RequestConfig::default());
        let mut pure_body = serde_json::to_value(base).unwrap();
        OpenAiCompatProfile::Alibaba.prepare_body(&mut pure_body, &pure, None, &[]);
        assert!(pure_body.get("enable_thinking").is_none());

        let mut coder = CompletionRequest::new("alibaba:qwen3-coder-plus".parse().unwrap(), vec![]);
        coder.reasoning = ReasoningLevel::High;
        let (base, _) = build_openai_compat_request(&coder, &RequestConfig::default());
        let mut coder_body = serde_json::to_value(base).unwrap();
        OpenAiCompatProfile::Alibaba.prepare_body(&mut coder_body, &coder, None, &[]);
        assert!(coder_body.get("enable_thinking").is_none());
        assert!(coder_body.get("thinking_budget").is_none());
    }

    #[tokio::test]
    async fn openai_provider_streams_alibaba_chat_reasoning_and_tool_calls() {
        use crate::OpenAiProvider;
        use crate::test_server::serve_one;
        use flashmind_types::{FinishReason, LlmProvider, StreamEvent};
        use futures_util::StreamExt;

        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Checking files...\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_qwen\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"src/lib.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":42,\"completion_tokens\":12,\"total_tokens\":54}}\n\n",
            "data: [DONE]\n\n"
        );
        let server = serve_one(200, "text/event-stream", sse.into()).await;
        let provider = OpenAiProvider::builder(format!("{}/compatible-mode/v1", server.url))
            .name("alibaba")
            .provider("alibaba".parse().unwrap())
            .profile(OpenAiCompatProfile::Alibaba)
            .api_key("example-dashscope-key")
            .build()
            .unwrap();

        let mut req = CompletionRequest::new(
            "alibaba:qwen3.5-plus".parse().unwrap(),
            vec![Message::user("Read src/lib.rs")],
        );
        req.reasoning = ReasoningLevel::Medium;
        req.tools = vec![ToolDefinition {
            namespace: None,
            name: "read_file".into(),
            description: "Read file".into(),
            parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            deferred: false,
        }];

        let events: Vec<_> = provider
            .complete(req)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<anyhow::Result<Vec<_>>>()
            .unwrap();
        let sent = server.request().await;
        assert!(
            sent.headers
                .starts_with("post /compatible-mode/v1/chat/completions ")
        );
        assert!(
            sent.headers
                .contains("authorization: bearer example-dashscope-key")
        );
        assert_eq!(sent.body["model"], "qwen3.5-plus");
        assert_eq!(sent.body["enable_thinking"], true);
        assert_eq!(sent.body["thinking_budget"], 8_192);
        assert_eq!(sent.body["stream_options"]["include_usage"], true);

        assert!(matches!(
            &events[0],
            StreamEvent::ReasoningDelta(text) if text == "Checking files..."
        ));
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::ToolCallStart { id, name, .. } if id == "call_qwen" && name == "read_file"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::Usage(u) if u.prompt_tokens == 42 && u.completion_tokens == 12
        )));
        assert!(matches!(
            events.last(),
            Some(StreamEvent::Finished(FinishReason::ToolCalls))
        ));
    }

    #[tokio::test]
    async fn openai_provider_enriches_alibaba_catalog_and_blocks_coding_plan_media() {
        use crate::OpenAiProvider;
        use crate::test_server::{last_error, serve_one};
        use flashmind_types::{
            AudioFormat, ImageEditRequest, ImageGenRequest, LlmProvider, ModelCategory, SttRequest,
            TtsRequest, VideoGenRequest,
        };
        use futures_util::StreamExt;

        let models_json = json!({
            "object": "list",
            "data": [
                {"id": "qwen3.5-plus", "object": "model"},
                {"id": "qwen3-coder-plus", "context_length": 32_000},
                {"id": "qwen-image-2.0-pro", "name": "Catalog image name"}
            ]
        });
        let server = serve_one(200, "application/json", models_json.to_string()).await;
        let alibaba = OpenAiProvider::builder(format!("{}/compatible-mode/v1", server.url))
            .name("alibaba")
            .provider("alibaba".parse().unwrap())
            .profile(OpenAiCompatProfile::Alibaba)
            .api_key("example-key")
            .build()
            .unwrap();
        let catalog = alibaba.list_models().await.unwrap();
        let sent = server.request().await;
        assert!(sent.headers.starts_with("get /compatible-mode/v1/models "));
        let qwen = catalog.iter().find(|m| m.id == "qwen3.5-plus").unwrap();
        assert_eq!(qwen.context_length, Some(1_000_000));
        assert!(
            qwen.capabilities.tool_calling
                && qwen.capabilities.images
                && qwen.capabilities.reasoning
        );
        let coder = catalog.iter().find(|m| m.id == "qwen3-coder-plus").unwrap();
        assert_eq!(coder.context_length, Some(32_000));
        assert!(!coder.capabilities.reasoning);
        let image = catalog
            .iter()
            .find(|m| m.id == "qwen-image-2.0-pro")
            .unwrap();
        assert_eq!(image.name.as_deref(), Some("Catalog image name"));
        assert!(ModelCategory::ImageEditing.matches(image));
        assert!(
            catalog
                .iter()
                .any(|m| m.id == "wan2.7-t2v" && ModelCategory::VideoGeneration.matches(m))
        );

        assert!(
            catalog.iter().any(|m| {
                m.id == crate::alibaba::speech::MODEL && ModelCategory::Tts.matches(m)
            })
        );

        let coding = OpenAiProvider::builder("http://127.0.0.1:1/v1")
            .name("alibaba-coding")
            .provider("alibaba-coding".parse().unwrap())
            .profile(OpenAiCompatProfile::AlibabaCoding)
            .api_key("example-coding-key")
            .build()
            .unwrap();
        assert!(coding.list_voices("").await.is_none());
        for stream in [
            coding.generate_image(ImageGenRequest {
                model: "qwen-image-2.0".into(),
                prompt: "x".into(),
                size: None,
                aspect_ratio: None,
                quality: None,
                style: None,
                n: None,
                input_references: vec![],
                output_format: None,
            }),
            coding.edit_image(ImageEditRequest {
                edit_boxes: Vec::new(),
                model: "qwen-image-2.0".into(),
                prompt: "x".into(),
                images: vec!["https://example.com/a.png".into()],
                resolution: None,
                aspect_ratio: None,
                quality: None,
                mask: None,
                output_format: None,
            }),
            coding.generate_video(VideoGenRequest {
                audio_references: Vec::new(),
                model: "wan2.7-t2v".into(),
                description: "x".into(),
                resolution: None,
                aspect_ratio: None,
                duration: None,
                generate_audio: None,
                frame_images: vec![],
                input_references: vec![],
                video_references: vec![],
            }),
            coding.text_to_speech(TtsRequest {
                model: "x".into(),
                input: "x".into(),
                voice: "alloy".into(),
                response_format: AudioFormat::Mp3,
            }),
            coding.transcribe(SttRequest {
                model: "x".into(),
                audio: vec![1],
                media_type: "audio/mp3".into(),
                language: None,
            }),
        ] {
            let events: Vec<_> = stream.collect().await;
            assert!(last_error(&events).contains("interactive coding"));
        }
    }
}
