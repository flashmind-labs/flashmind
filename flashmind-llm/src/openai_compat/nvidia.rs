//! NVIDIA NIM chat, image generation and model catalog conventions.
//!
//! Hosted NVIDIA NIM endpoints live at `https://integrate.api.nvidia.com/v1`;
//! self-hosted NIM containers expose the same `/v1/chat/completions` and
//! `/v1/models` paths.
//! Chat API: <https://docs.nvidia.com/nim/large-language-models/reference/api-reference>.
//! Image API: <https://build.nvidia.com/nvidia/cosmos3-nano/modelcard>.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use flashmind_types::{
    CompletionRequest, CompletionStream, FinishReason, ImageGenRequest, ImageOutputFormat,
    LlmError, ModelCapabilities, ModelCategory, ModelInfo, ReasoningLevel, Role, StreamEvent,
};
use ratelimit::Ratelimiter;
use reqwest::{RequestBuilder, Response, StatusCode, header::ACCEPT};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

pub(crate) mod speech;

use super::endpoint_url;
use crate::http::{add_extra_args, error_body, wait_for_rate_limit};

pub const DEFAULT_BASE_URL: &str = "https://integrate.api.nvidia.com/v1";
pub(crate) const HOST: &str = "integrate.api.nvidia.com";
const IMAGE_HOST: &str = "ai.api.nvidia.com";
pub(crate) const IMAGE_MODEL: &str = "nvidia/cosmos3-nano";

pub(crate) fn is_hosted(base: &Url) -> bool {
    matches!(base.host_str(), Some(HOST | IMAGE_HOST))
}

pub(crate) fn image_url(base: &Url, model: &str) -> anyhow::Result<Url> {
    ensure!(
        model == IMAGE_MODEL,
        "NVIDIA image generation supports {IMAGE_MODEL}"
    );
    if is_hosted(base) {
        Ok(Url::parse(
            "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano",
        )?)
    } else {
        Ok(endpoint_url(base, "v1/infer"))
    }
}

pub(crate) fn add_image_model(models: &mut Vec<ModelInfo>) {
    if !models.iter().any(|model| model.id == IMAGE_MODEL) {
        models.push(crate::fal_media::media_model(
            IMAGE_MODEL.into(),
            Some("Cosmos3 Nano".into()),
            vec![ModelCategory::ImageGeneration],
        ));
    }
}

pub(crate) fn add_speech_model(models: &mut Vec<ModelInfo>) {
    if !models.iter().any(|model| model.id == speech::MODEL) {
        let mut model = crate::fal_media::media_model(
            speech::MODEL.into(),
            Some("Magpie TTS Multilingual".into()),
            vec![ModelCategory::Tts],
        );
        model.capabilities.audio_output = true;
        models.push(model);
    }
}

#[derive(Deserialize)]
struct ImageResponse {
    b64_image: Option<String>,
}

pub(crate) fn generate_image(
    builder: RequestBuilder,
    request: ImageGenRequest,
    rate_limiter: Option<Arc<Ratelimiter>>,
    extra: Map<String, Value>,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let body = image_body(request, &extra)?;
        if let Some(limiter) = rate_limiter {
            wait_for_rate_limit(&limiter).await;
        }
        let response = builder.header(ACCEPT, "application/json").json(&body).send().await
            .context("NVIDIA image request failed")?;
        let response = read_image_response(response).await?;
        let encoded = response.b64_image.filter(|image| !image.is_empty())
            .context("NVIDIA image response did not contain an image")?;
        let data = STANDARD.decode(encoded).context("invalid base64 in NVIDIA image response")?;
        yield StreamEvent::FileAttachment {
            filename: String::new(),
            media_type: ImageOutputFormat::Jpeg.media_type().into(),
            data,
        };
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

async fn read_image_response(mut response: Response) -> anyhow::Result<ImageResponse> {
    let status = response.status();
    if status != StatusCode::OK {
        let error = error_body(response, Duration::from_secs(5)).await?;
        return Err(LlmError::classify(format!("NVIDIA image API error {status}: {error}")).into());
    }
    const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .context("cannot read NVIDIA image response")?
    {
        ensure!(
            chunk.len() <= MAX_RESPONSE_BYTES.saturating_sub(body.len()),
            "NVIDIA image response exceeds 32 MiB"
        );
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).context("invalid NVIDIA image response")
}

fn image_body(request: ImageGenRequest, extra: &Map<String, Value>) -> anyhow::Result<Value> {
    ensure!(
        request.size.is_none()
            && request.quality.is_none()
            && request.style.is_none()
            && request.input_references.is_empty()
            && request.n.is_none_or(|n| n == 1)
            && request
                .output_format
                .is_none_or(|format| format == ImageOutputFormat::Jpeg),
        "NVIDIA Cosmos3 Nano produces one JPEG and supports --aspect-ratio"
    );
    ensure!(
        !request.prompt.trim().is_empty() && request.prompt.chars().count() <= 20_000,
        "NVIDIA Cosmos3 Nano requires a prompt of 1 to 20000 characters"
    );
    let mut body = json!({"model_mode": "text2image", "prompt": request.prompt});
    if let Some(ratio) = request.aspect_ratio.as_deref() {
        ensure!(
            matches!(ratio, "16:9" | "1:1" | "9:16" | "4:3" | "3:4"),
            "NVIDIA Cosmos3 Nano aspect ratios are 16:9, 1:1, 9:16, 4:3 and 3:4"
        );
        body["resolution"] = json!(format!("720_{}", ratio.replace(':', "_")));
    }
    add_extra_args(body, extra)
}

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

pub(crate) fn model_capabilities(id: &str) -> Option<ModelCapabilities> {
    match id {
        speech::MODEL => Some(ModelCapabilities {
            audio_output: true,
            ..Default::default()
        }),
        IMAGE_MODEL => Some(ModelCapabilities {
            image_generation: true,
            ..Default::default()
        }),
        "nvidia/nemotron-3.5-super-vl-120b-a12b"
        | "moonshotai/kimi-k3.1-pro"
        | "qwen/qwen3.5-122b-a10b" => Some(ModelCapabilities {
            reasoning: true,
            tool_calling: true,
            images: true,
            video: true,
            ..Default::default()
        }),
        _ => None,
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
    use crate::test_server::{files, serve, serve_one};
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
        assert_eq!(
            speech::url(&url, "v1/audio/synthesize").as_str(),
            "https://877104f7-e885-42b9-8de8-f6e4c6303969.invocation.api.nvcf.nvidia.com/v1/audio/synthesize"
        );
    }

    #[test]
    fn advertises_hosted_magpie_as_a_speech_model() {
        let mut models = Vec::new();
        add_speech_model(&mut models);
        add_speech_model(&mut models);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, speech::MODEL);
        assert_eq!(models[0].categories, [ModelCategory::Tts]);
        assert!(models[0].capabilities.audio_output);
    }

    #[tokio::test]
    async fn synthesizes_wav_and_lists_nvidia_voices() {
        let wav = b"RIFF&\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x11\x2b\0\0\x22\x56\0\0\x02\0\x10\0data\x02\0\0\0\0\0";
        let server = serve(vec![
            (200, "audio/wav", String::from_utf8(wav.to_vec()).unwrap()),
            (200, "application/json", json!({
                "en-US,fr-FR": {"voices": ["Magpie-Multilingual.FR-FR.Leo", "Magpie-Multilingual.EN-US.Aria"]}
            }).to_string()),
        ]).await;
        let provider = test_provider(format!("{}/v1", server.url));
        let events: Vec<_> = provider
            .text_to_speech(flashmind_types::TtsRequest {
                model: speech::MODEL.into(),
                input: "Bonjour".into(),
                voice: "Magpie-Multilingual.FR-FR.Leo".into(),
                response_format: flashmind_types::AudioFormat::Wav,
            })
            .collect()
            .await;
        assert!(matches!(events.as_slice(), [
            Ok(StreamEvent::AudioDelta { data, format }),
            Ok(StreamEvent::Finished(FinishReason::Stop)),
        ] if data == wav && format == "wav"));

        let voices = provider.list_voices("").await.unwrap();
        assert_eq!(
            voices
                .iter()
                .map(|voice| voice.id.as_str())
                .collect::<Vec<_>>(),
            [
                "Magpie-Multilingual.EN-US.Aria",
                "Magpie-Multilingual.FR-FR.Leo",
            ]
        );
        assert!(voices.iter().all(|voice| voice.name == voice.id));

        let requests = server.requests().await;
        assert_eq!(requests[0].line, "POST /v1/audio/synthesize HTTP/1.1");
        assert_eq!(requests[1].line, "GET /v1/audio/list_voices HTTP/1.1");
        for request in &requests {
            assert!(
                request
                    .headers
                    .contains("authorization: bearer test-nvidia-key\r\n")
            );
        }
        assert!(
            requests[0]
                .headers
                .contains("content-type: multipart/form-data; boundary=")
        );
        let body = std::str::from_utf8(&requests[0].raw_body).unwrap();
        for (field, value) in [
            ("text", "Bonjour"),
            ("language", "fr-FR"),
            ("voice", "Magpie-Multilingual.FR-FR.Leo"),
            ("encoding", "LINEAR_PCM"),
        ] {
            assert!(body.contains(&format!("name=\"{field}\"\r\n\r\n{value}\r\n")));
        }
    }

    #[tokio::test]
    async fn rejects_unsupported_speech_requests_and_hides_api_error_body() {
        let server = serve(vec![
            (
                401,
                "application/json",
                r#"{"detail":"test-nvidia-key"}"#.into(),
            ),
            (
                401,
                "application/json",
                r#"{"detail":"test-nvidia-key"}"#.into(),
            ),
        ])
        .await;
        let provider = test_provider(server.url.clone());
        let request = |model: &str, response_format| flashmind_types::TtsRequest {
            model: model.into(),
            input: "Hello".into(),
            voice: "Magpie-Multilingual.EN-US.Aria".into(),
            response_format,
        };
        use flashmind_types::AudioFormat::{Mp3, Wav};
        for (request, expected) in [
            (request(speech::MODEL, Mp3), "requires WAV"),
            (request("other-model", Wav), "supports nvidia/"),
            (request(speech::MODEL, Wav), "401"),
        ] {
            let events = provider.text_to_speech(request).collect::<Vec<_>>().await;
            let error = crate::test_server::last_error(&events);
            assert!(error.contains(expected), "{error}");
            assert!(!error.contains("test-nvidia-key"));
        }
        assert!(provider.list_voices("other-model").await.is_none());
        assert!(provider.list_voices(speech::MODEL).await.is_none());
        assert_eq!(server.requests().await.len(), 2);
    }

    fn image_request() -> ImageGenRequest {
        ImageGenRequest {
            model: IMAGE_MODEL.into(),
            prompt: "A yellow chair".into(),
            size: None,
            aspect_ratio: Some("4:3".into()),
            quality: None,
            style: None,
            n: Some(1),
            input_references: Vec::new(),
            output_format: Some(ImageOutputFormat::Jpeg),
        }
    }

    #[tokio::test]
    async fn generates_a_jpeg_through_the_native_endpoint() {
        let server = serve_one(
            200,
            "application/json",
            r#"{"b64_image":"/9j/2Q=="}"#.into(),
        )
        .await;
        let provider = test_provider(format!("{}/gateway/v1", server.url));
        let events: Vec<_> = provider.generate_image(image_request()).collect().await;

        let sent = server.request().await;
        assert_eq!(sent.line, "POST /gateway/v1/infer HTTP/1.1");
        assert!(
            sent.headers
                .contains("authorization: bearer test-nvidia-key\r\n")
        );
        assert_eq!(
            sent.body,
            json!({
                "model_mode": "text2image",
                "prompt": "A yellow chair",
                "resolution": "720_4_3"
            })
        );
        assert_eq!(
            files(&events),
            [("image/jpeg", &[0xff, 0xd8, 0xff, 0xd9][..])]
        );
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));
    }

    #[tokio::test]
    async fn reports_image_refusal_and_rejects_missing_image() {
        let server = serve(vec![
            (
                422,
                "application/json",
                r#"{"error":{"message":"Request refused"}}"#.into(),
            ),
            (200, "application/json", r#"{"b64_image":null}"#.into()),
        ])
        .await;
        let provider = test_provider(format!("{}/v1", server.url));
        for expected in ["Request refused", "did not contain an image"] {
            let events: Vec<_> = provider.generate_image(image_request()).collect().await;
            assert_eq!(events.len(), 1);
            let error = events[0].as_ref().unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
        assert_eq!(server.requests().await.len(), 2);
    }

    #[test]
    fn hosted_image_route_and_catalog_agree() {
        let base = Url::parse(DEFAULT_BASE_URL).unwrap();
        let mut models = Vec::new();
        add_image_model(&mut models);
        add_image_model(&mut models);
        assert_eq!(models.len(), 1);
        let model = &models[0];
        let url = image_url(&base, &model.id).unwrap();
        assert_eq!(
            url.as_str(),
            "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano"
        );
        assert!(image_url(&base, "qwen/qwen-image").is_err());
        assert!(model_capabilities("example/unknown-vision").is_none());
        assert!(model_capabilities(IMAGE_MODEL).unwrap().image_generation);
        assert_eq!(model.categories, [ModelCategory::ImageGeneration]);
        assert!(model.capabilities.image_generation);
        assert!(!model.capabilities.images);
        assert!(!model.image.editing);
    }

    #[test]
    fn rejects_options_outside_the_text_to_image_contract() {
        let mut request = image_request();
        request.output_format = Some(ImageOutputFormat::Png);
        assert!(image_body(request, &Map::new()).is_err());
        let mut request = image_request();
        request.aspect_ratio = Some("21:9".into());
        assert!(image_body(request, &Map::new()).is_err());
        let extra = Map::from_iter([("model_mode".into(), json!("text2video"))]);
        assert!(image_body(image_request(), &extra).is_err());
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
            namespace: None,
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
                    "max_model_len": 131072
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
        assert!(models[1].capabilities.reasoning);
        assert!(models[1].capabilities.tool_calling);
        assert!(models[1].capabilities.images && models[1].capabilities.video);
        assert!(!models[1].capabilities.image_generation);
        assert!(models[1].context_length.is_none());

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
