//! `XaiProvider` implementation and mock HTTP test suite.

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use anyhow::{Result, ensure};
use async_trait::async_trait;
use flashmind_types::{
    CompletionRequest, CompletionStream, ImageEditRequest, ImageGenRequest, LlmProvider, Model,
    ModelCapabilities, ModelCategory, ModelInfo, NativeCompaction, Provider, TtsRequest,
    VideoGenRequest, Voice,
};
use secrecy::SecretString;
use serde_json::{Map, Value};
use url::Url;

use crate::ContextWindowCache;
use crate::responses::AccessTokenSource;

use super::media::{self, DEFAULT_VIDEO_POLL_INTERVAL};
use super::models::{self, ModelEffortCache};
use super::responses;
use super::search::{
    SearchCall, XaiSearchConfig, XaiSearchOutput, XaiWebSearchOptions, XaiXSearchOptions,
    execute_search,
};
use super::speech;

/// Default base URL for direct xAI API-key requests.
pub const XAI_API_BASE_URL: &str = "https://api.x.ai/v1";

/// Base URL for eligible Grok subscription tokens.
pub const XAI_SUBSCRIPTION_PROXY_URL: &str = "https://cli-chat-proxy.grok.com/v1";

static SUBSCRIPTION_CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    crate::http::http_client_builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("the Grok subscription HTTP client must initialize")
});

static SUBSCRIPTION_STREAMING_CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    crate::http::streaming_client_builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("the Grok subscription HTTP client must initialize")
});

fn subscription_media_error() -> CompletionStream {
    Box::pin(futures_util::stream::once(async {
        Err(anyhow::anyhow!(
            "Grok Imagine requires direct xAI API-key mode. Disable xAI subscription auth and select an API key to use it."
        ))
    }))
}

struct StaticApiKey(SecretString);

#[async_trait]
impl AccessTokenSource for StaticApiKey {
    async fn access_token(&self) -> Result<SecretString> {
        Ok(self.0.clone())
    }
}

/// xAI Grok provider for direct API keys and eligible subscription tokens.
pub struct XaiProvider {
    client: reqwest::Client,
    tokens: Arc<dyn AccessTokenSource>,
    base_url: Url,
    subscription_mode: bool,
    extra_args: Map<String, Value>,
    search: XaiSearchConfig,
    windows: ContextWindowCache,
    efforts: Arc<ModelEffortCache>,
    video_poll_interval: Duration,
}

impl XaiProvider {
    /// Create a provider authenticated with an xAI API key against `https://api.x.ai/v1`.
    pub fn new(api_key: impl Into<SecretString>) -> Self {
        Self {
            client: crate::http::http_client().clone(),
            tokens: Arc::new(StaticApiKey(api_key.into())),
            base_url: Url::parse(XAI_API_BASE_URL).expect("static xAI base URL is valid"),
            subscription_mode: false,
            extra_args: Map::new(),
            search: XaiSearchConfig::default(),
            windows: ContextWindowCache::new(),
            efforts: Arc::new(ModelEffortCache::default()),
            video_poll_interval: DEFAULT_VIDEO_POLL_INTERVAL,
        }
    }

    /// Create a provider authenticated with an eligible subscription token routed to
    /// `https://cli-chat-proxy.grok.com/v1`. Never falls back to an API key.
    pub fn with_subscription(tokens: Arc<dyn AccessTokenSource>) -> Self {
        Self {
            client: SUBSCRIPTION_CLIENT.clone(),
            tokens,
            base_url: Url::parse(XAI_SUBSCRIPTION_PROXY_URL)
                .expect("static Grok subscription proxy URL is valid"),
            subscription_mode: true,
            extra_args: Map::new(),
            search: XaiSearchConfig::default(),
            windows: ContextWindowCache::new(),
            efforts: Arc::new(ModelEffortCache::default()),
            video_poll_interval: DEFAULT_VIDEO_POLL_INTERVAL,
        }
    }

    /// Override the endpoint base URL (for example `https://api.grok.com/v1` or a mock server).
    pub fn with_base_url(mut self, base_url: Url) -> Result<Self> {
        ensure!(
            !self.subscription_mode || base_url == self.base_url,
            "Grok subscription auth requires {XAI_SUBSCRIPTION_PROXY_URL}"
        );
        self.base_url = base_url;
        Ok(self)
    }

    /// Merge extra top-level JSON fields into outgoing request bodies.
    pub fn with_extra_args(mut self, extra_args: Map<String, Value>) -> Self {
        self.extra_args = extra_args;
        self
    }

    /// Enable built-in server-side `web_search` and/or `x_search` on completion turns.
    pub fn with_search(mut self, search: XaiSearchConfig) -> Self {
        self.search = search;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_video_poll_interval(mut self, interval: Duration) -> Self {
        self.video_poll_interval = interval;
        self
    }

    /// Whether this instance authenticates via a Grok subscription token rather than an API key.
    pub fn is_subscription(&self) -> bool {
        self.subscription_mode
    }

    /// Configured endpoint base URL.
    pub fn base_url(&self) -> &Url {
        &self.base_url
    }

    /// Run a grounded web search query through Grok's server-side `web_search` tool.
    pub async fn web_search(
        &self,
        model: &str,
        query: &str,
        options: &XaiWebSearchOptions,
        max_turns: Option<u32>,
    ) -> Result<XaiSearchOutput> {
        let tool = options.to_tool_value()?;
        execute_search(SearchCall {
            client: &self.client,
            base_url: &self.base_url,
            tokens: self.tokens.as_ref(),
            model,
            query,
            tool,
            max_turns,
            extra: &self.extra_args,
        })
        .await
    }

    /// Run a grounded X (Twitter) search query through Grok's server-side `x_search` tool.
    pub async fn x_search(
        &self,
        model: &str,
        query: &str,
        options: &XaiXSearchOptions,
        max_turns: Option<u32>,
    ) -> Result<XaiSearchOutput> {
        let tool = options.to_tool_value()?;
        execute_search(SearchCall {
            client: &self.client,
            base_url: &self.base_url,
            tokens: self.tokens.as_ref(),
            model,
            query,
            tool,
            max_turns,
            extra: &self.extra_args,
        })
        .await
    }
}

#[async_trait]
impl LlmProvider for XaiProvider {
    fn name(&self) -> &str {
        "xai"
    }

    fn provider(&self) -> Provider {
        Provider::Custom("xai".into())
    }

    async fn context_window(&self, model: &Model) -> Option<u32> {
        let id = model.capability_name();
        if let Some(window) = self.windows.get(id) {
            return Some(window);
        }
        let _ = self.list_models().await;
        self.windows
            .get(id)
            .or_else(|| models::known_context_window(id))
    }

    async fn capabilities(&self, model: &Model) -> ModelCapabilities {
        let id = model.capability_name();
        if id == speech::MODEL_ID {
            return ModelCapabilities {
                audio_output: !self.subscription_mode,
                ..Default::default()
            };
        }
        if self.subscription_mode && (models::is_image_model(id) || models::is_video_model(id)) {
            return ModelCapabilities::default();
        }
        models::capabilities_for_id(id)
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        let mut catalog = models::list_models(
            &self.client,
            &self.base_url,
            self.tokens.as_ref(),
            &self.windows,
            &self.efforts,
            self.subscription_mode,
        )
        .await?;
        if !self.subscription_mode {
            catalog.push(ModelInfo {
                video: Default::default(),
                id: speech::MODEL_ID.into(),
                name: Some("Grok Text to Speech".into()),
                created_at: None,
                context_length: None,
                max_completion_tokens: None,
                capabilities: ModelCapabilities {
                    audio_output: true,
                    ..Default::default()
                },
                categories: vec![ModelCategory::Tts],
                pricing: Default::default(),
                image: Default::default(),
            });
        }
        Some(catalog)
    }

    async fn list_voices(&self, model: &str) -> Option<Vec<Voice>> {
        if self.subscription_mode || !matches!(model, "" | speech::MODEL_ID) {
            return None;
        }
        speech::list_voices(&self.client, &self.base_url, self.tokens.as_ref()).await
    }

    fn text_to_speech(&self, request: TtsRequest) -> CompletionStream {
        if self.subscription_mode {
            return crate::http::error_stream(anyhow::anyhow!(
                "xAI text-to-speech requires a direct xAI API key"
            ));
        }
        if request.model != speech::MODEL_ID {
            return crate::http::error_stream(anyhow::anyhow!("xAI speech requires grok-tts"));
        }
        speech::generate(self.base_url.clone(), self.tokens.clone(), request)
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        let client = if self.subscription_mode {
            SUBSCRIPTION_STREAMING_CLIENT.clone()
        } else {
            crate::http::streaming_http_client()
        };
        responses::complete(
            client,
            self.base_url.clone(),
            self.tokens.clone(),
            request,
            self.search.clone(),
            self.efforts.clone(),
            self.extra_args.clone(),
        )
    }

    async fn compact(
        &self,
        request: CompletionRequest,
        instructions: &str,
    ) -> Result<Option<NativeCompaction>> {
        responses::compact(
            &self.client,
            &self.base_url,
            self.tokens.as_ref(),
            request,
            instructions,
            &self.efforts,
        )
        .await
    }

    fn generate_image(&self, request: ImageGenRequest) -> CompletionStream {
        if self.subscription_mode {
            return subscription_media_error();
        }
        media::generate_image(
            self.base_url.clone(),
            self.tokens.clone(),
            request,
            self.extra_args.clone(),
        )
    }

    fn edit_image(&self, mut request: ImageEditRequest) -> CompletionStream {
        let edit_boxes = std::mem::take(&mut request.edit_boxes);
        let base_image = request.images.first().cloned();
        let output_format = request.output_format;
        let inner = {
            if self.subscription_mode {
                return subscription_media_error();
            }
            media::edit_image(
                self.base_url.clone(),
                self.tokens.clone(),
                request,
                self.extra_args.clone(),
            )
        };
        crate::image_edit::with_edit_boxes(
            self.client.clone(),
            base_image,
            edit_boxes,
            output_format,
            inner,
        )
    }

    fn generate_video(&self, request: VideoGenRequest) -> CompletionStream {
        if self.subscription_mode {
            return subscription_media_error();
        }
        media::generate_video(
            self.base_url.clone(),
            self.tokens.clone(),
            request,
            self.extra_args.clone(),
            self.video_poll_interval,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use base64::Engine;
    use flashmind_types::{
        AudioFormat, FinishReason, FrameImage, ImageOutputFormat, LlmError, LlmErrorKind, Message,
        ReasoningDetails, ReasoningLevel, StreamEvent, ToolCall, ToolDefinition,
    };
    use futures_util::StreamExt;
    use rust_decimal::Decimal;
    use serde_json::json;

    use super::*;
    use crate::test_server::{files, last_error, serve, serve_one};
    use crate::xai::XaiUserLocation;

    struct RotatingSubToken {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl AccessTokenSource for RotatingSubToken {
        async fn access_token(&self) -> Result<SecretString> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(format!("sub-token-{n}").into())
        }
    }

    struct FailingSubToken;

    #[async_trait]
    impl AccessTokenSource for FailingSubToken {
        async fn access_token(&self) -> Result<SecretString> {
            anyhow::bail!("subscription token expired; run flsh login xai")
        }
    }

    #[test]
    fn default_endpoints_separate_api_key_and_subscription_proxy() {
        let api = XaiProvider::new("example-api-key");
        assert!(!api.is_subscription());
        assert_eq!(api.base_url().as_str(), "https://api.x.ai/v1");

        let sub = XaiProvider::with_subscription(Arc::new(RotatingSubToken {
            calls: AtomicUsize::new(0),
        }));
        assert!(sub.is_subscription());
        assert_eq!(
            sub.base_url().as_str(),
            "https://cli-chat-proxy.grok.com/v1"
        );
    }

    #[test]
    fn reasoning_effort_respects_model_constraints() {
        let cache = ModelEffortCache::default();
        // grok-4.7 rejects "none": Off omits reasoning, Minimal clamps to "low", Max clamps to "xhigh".
        assert_eq!(
            models::reasoning_effort_for_model("grok-4.7", ReasoningLevel::Off, &cache),
            None
        );
        assert_eq!(
            models::reasoning_effort_for_model("grok-4.7", ReasoningLevel::Minimal, &cache),
            Some("low")
        );
        assert_eq!(
            models::reasoning_effort_for_model("grok-4.7", ReasoningLevel::XHigh, &cache),
            Some("xhigh")
        );
        assert_eq!(
            models::reasoning_effort_for_model("grok-4.7", ReasoningLevel::Max, &cache),
            Some("xhigh")
        );
        // grok-4.5 caps at "high".
        assert_eq!(
            models::reasoning_effort_for_model("grok-4.5", ReasoningLevel::XHigh, &cache),
            Some("high")
        );
        // grok-4.3 supports "none", "low", "medium".
        assert_eq!(
            models::reasoning_effort_for_model("grok-4.3", ReasoningLevel::Off, &cache),
            Some("none")
        );
        assert_eq!(
            models::reasoning_effort_for_model("grok-4.3", ReasoningLevel::High, &cache),
            Some("medium")
        );
        // Models without effort control omit `reasoning` completely.
        for fixed in [
            "grok-build-0.1",
            "grok-4.20-0309-reasoning",
            "grok-4-1-fast-reasoning",
            "grok-code-fast-1",
        ] {
            assert_eq!(
                models::reasoning_effort_for_model(fixed, ReasoningLevel::High, &cache),
                None,
                "{fixed}"
            );
        }
    }

    #[tokio::test]
    async fn streams_text_reasoning_single_chunk_tools_and_usd_tick_billing() {
        let output = json!([
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Checking weather tool."}],
                "encrypted_content": "enc_state_1"
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_weather_1",
                "name": "get_weather",
                "arguments": "{\"city\":\"Austin\"}"
            }
        ]);
        let mut sse = String::new();
        for event in [
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs_1"}}),
            json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "Checking weather tool."}),
            json!({"type": "response.output_item.done", "output_index": 0, "item": output[0]}),
            // Single-chunk function call without separate function_call_arguments.delta events.
            json!({"type": "response.output_item.added", "output_index": 1, "item": output[1]}),
            json!({"type": "response.output_item.done", "output_index": 1, "item": output[1]}),
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "model": "grok-4.7",
                    "output": output,
                    "usage": {
                        "input_tokens": 120,
                        "output_tokens": 45,
                        "total_tokens": 165,
                        "input_tokens_details": {"cached_tokens": 40},
                        "output_tokens_details": {"reasoning_tokens": 30},
                        "cost_in_usd_ticks": 5_025_000
                    }
                }
            }),
        ] {
            sse.push_str(&format!("data: {event}\n\n"));
        }

        let server = serve_one(200, "text/event-stream", sse).await;
        let provider = XaiProvider::new("example-xai-key")
            .with_base_url(Url::parse(&format!("{}/v1", server.url)).unwrap())
            .unwrap();

        let mut request = CompletionRequest::new(
            "xai:grok-4.7".parse().unwrap(),
            vec![
                Message::system("Be concise."),
                Message::user("Weather in Austin?"),
            ],
        );
        request.reasoning = ReasoningLevel::High;
        request.tools = vec![ToolDefinition {
            namespace: None,
            name: "get_weather".into(),
            description: "Lookup weather".into(),
            parameters: json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }),
            deferred: false,
        }];

        let events: Vec<_> = provider.complete(request).collect().await;
        let sent = server.request().await;
        assert!(sent.line.starts_with("POST /v1/responses "));
        assert!(
            sent.headers
                .contains("authorization: bearer example-xai-key")
        );
        // Flat function tool without OpenAI's custom namespace wrapper.
        assert_eq!(sent.body["tools"][0]["type"], "function");
        assert_eq!(sent.body["tools"][0]["name"], "get_weather");
        assert!(sent.body["tools"][0].get("namespace").is_none());
        assert_eq!(sent.body["reasoning"]["effort"], "high");
        assert_eq!(sent.body["include"], json!(["reasoning.encrypted_content"]));

        let mut reasoning = String::new();
        let mut tool_starts = Vec::new();
        let mut tool_args = Vec::new();
        let mut details = ReasoningDetails::default();
        let mut usage = None;
        let mut finish = None;
        for event in events {
            match event.unwrap() {
                StreamEvent::ReasoningDelta(delta) => reasoning.push_str(&delta),
                StreamEvent::ToolCallStart { index, id, name } => {
                    tool_starts.push((index, id, name));
                }
                StreamEvent::ToolCallDelta { index, arguments } => {
                    tool_args.push((index, arguments));
                }
                StreamEvent::ReasoningDetailsDelta(d) => details.append(d),
                StreamEvent::Usage(u) => usage = Some(u),
                StreamEvent::Finished(reason) => finish = Some(reason),
                _ => {}
            }
        }
        assert_eq!(reasoning, "Checking weather tool.");
        assert_eq!(
            tool_starts,
            vec![(0, "call_weather_1".to_owned(), "get_weather".to_owned())]
        );
        // Arguments emitted once, not duplicated on output_item.done.
        assert_eq!(tool_args, vec![(0, "{\"city\":\"Austin\"}".to_owned())]);
        assert_eq!(finish, Some(FinishReason::ToolCalls));
        let usage = usage.unwrap();
        assert_eq!(usage.prompt_tokens, 120);
        assert_eq!(usage.cache_read_tokens, 40);
        assert_eq!(usage.reasoning_tokens, 30);
        assert_eq!(usage.billed_usd, Some(Decimal::new(5025, 7)));

        // Verify encrypted reasoning replays verbatim on the next turn without namespace tags.
        let mut assistant = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_weather_1".into(),
                name: "get_weather".into(),
                arguments: json!({"city": "Austin"}),
            }],
        );
        assistant.reasoning_details = details;
        let followup = CompletionRequest::new(
            "xai:grok-4.7".parse().unwrap(),
            vec![
                Message::user("Weather in Austin?"),
                assistant,
                Message::tool_result("call_weather_1", "72F"),
            ],
        );
        let followup_body = responses::build_request_body(
            &followup,
            &XaiSearchConfig::default(),
            &ModelEffortCache::default(),
            &Map::new(),
        )
        .unwrap();
        assert_eq!(
            followup_body["input"][1]["encrypted_content"],
            "enc_state_1"
        );
        assert_eq!(followup_body["input"][2]["type"], "function_call");
        assert_eq!(followup_body["input"][3]["type"], "function_call_output");
        assert!(followup_body.get("reasoning").is_none());
    }

    #[tokio::test]
    async fn subscription_proxy_rotates_tokens_and_never_falls_back_on_auth_failure() {
        let mut sse = String::new();
        sse.push_str(&format!(
            "data: {}\n\n",
            json!({"type": "response.output_text.delta", "delta": "Hello from subscription"})
        ));
        sse.push_str(&format!(
            "data: {}\n\n",
            json!({"type": "response.completed", "response": {"id": "r1", "output": []}})
        ));
        let server = serve_one(200, "text/event-stream", sse).await;
        let mut provider = XaiProvider::with_subscription(Arc::new(RotatingSubToken {
            calls: AtomicUsize::new(0),
        }));
        provider.base_url = Url::parse(&format!("{}/v1", server.url)).unwrap();

        let request =
            CompletionRequest::new("xai:grok-4.7".parse().unwrap(), vec![Message::user("Hi")]);
        let events: Vec<_> = provider.complete(request).collect().await;
        let sent = server.request().await;
        assert!(sent.headers.contains("authorization: bearer sub-token-1"));
        assert!(events.iter().any(|e| matches!(
            e,
            Ok(StreamEvent::ContentDelta(text)) if text == "Hello from subscription"
        )));

        // When subscription token retrieval fails, provider fails directly without contacting api.x.ai.
        let failing = XaiProvider::with_subscription(Arc::new(FailingSubToken));
        let fail_events: Vec<_> = failing
            .complete(CompletionRequest::new(
                "xai:grok-4.7".parse().unwrap(),
                vec![Message::user("Hi")],
            ))
            .collect()
            .await;
        assert!(
            last_error(&fail_events).contains("subscription token expired"),
            "{fail_events:?}"
        );
    }

    #[tokio::test]
    async fn subscription_rejects_endpoint_override_and_media_before_reading_token() {
        let tokens = Arc::new(RotatingSubToken {
            calls: AtomicUsize::new(0),
        });
        let result = XaiProvider::with_subscription(tokens.clone())
            .with_base_url(Url::parse("https://example.test/v1").unwrap());
        assert!(result.is_err());

        let provider = XaiProvider::with_subscription(tokens.clone());
        let image_model = "grok-imagine-image-2.0";
        let video_model = "grok-imagine-video-1.5";
        let streams = [
            provider.generate_image(ImageGenRequest {
                model: image_model.into(),
                prompt: "Chair".into(),
                size: None,
                aspect_ratio: None,
                quality: None,
                style: None,
                n: None,
                input_references: vec![],
                output_format: None,
            }),
            provider.edit_image(ImageEditRequest {
                edit_boxes: Vec::new(),
                model: image_model.into(),
                prompt: "Add a cushion".into(),
                images: vec!["https://example.test/chair.png".into()],
                resolution: None,
                aspect_ratio: None,
                quality: None,
                mask: None,
                output_format: None,
            }),
            provider.generate_video(VideoGenRequest {
                audio_references: Vec::new(),
                model: video_model.into(),
                description: "A moving chair".into(),
                resolution: None,
                aspect_ratio: None,
                duration: None,
                generate_audio: None,
                frame_images: vec![],
                input_references: vec![],
                video_references: vec![],
            }),
        ];
        for stream in streams {
            let events: Vec<_> = stream.collect().await;
            assert!(last_error(&events).contains("requires direct xAI API-key mode"));
        }
        let events: Vec<_> = provider
            .text_to_speech(speech_request("eve", AudioFormat::Mp3))
            .collect()
            .await;
        assert!(last_error(&events).contains("requires a direct xAI API key"));
        assert!(provider.list_voices(speech::MODEL_ID).await.is_none());
        assert_eq!(tokens.calls.load(Ordering::SeqCst), 0);
    }

    fn speech_request(voice: &str, response_format: AudioFormat) -> TtsRequest {
        TtsRequest {
            model: speech::MODEL_ID.into(),
            input: "Hello".into(),
            voice: voice.into(),
            response_format,
        }
    }

    #[tokio::test]
    async fn speech_posts_a_direct_request_and_emits_audio_then_stop() {
        for (format, codec, mime, voice, voice_id) in [
            (AudioFormat::Mp3, "mp3", "audio/mpeg", "", "eve"),
            (AudioFormat::Wav, "wav", "audio/wav", "ara", "ara"),
        ] {
            let server = serve_one(200, mime, "test audio".into()).await;
            let provider = XaiProvider::new("example-key")
                .with_base_url(Url::parse(&format!("{}/v1/", server.url)).unwrap())
                .unwrap();
            let mut events: Vec<_> = provider
                .text_to_speech(speech_request(voice, format))
                .collect()
                .await;
            assert!(matches!(
                events.pop(),
                Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
            ));
            let mut audio = Vec::new();
            for event in events {
                let StreamEvent::AudioDelta { data, format } = event.unwrap() else {
                    panic!("expected audio delta");
                };
                assert_eq!(format, codec);
                audio.extend(data);
            }
            assert_eq!(audio, b"test audio");

            let sent = server.request().await;
            assert!(sent.line.starts_with("POST /v1/tts "));
            assert!(sent.headers.contains("authorization: bearer example-key"));
            assert_eq!(
                sent.body,
                json!({
                    "text": "Hello",
                    "voice_id": voice_id,
                    "language": "auto",
                    "output_format": { "codec": codec },
                })
            );
        }
    }

    #[tokio::test]
    async fn speech_rejects_unsupported_formats_and_omits_error_bodies() {
        let server = serve_one(401, "application/json", "example-key".into()).await;
        let provider = XaiProvider::new("example-key")
            .with_base_url(Url::parse(&format!("{}/v1", server.url)).unwrap())
            .unwrap();
        let unsupported: Vec<_> = provider
            .text_to_speech(speech_request("eve", AudioFormat::Flac))
            .collect()
            .await;
        assert!(last_error(&unsupported).contains("MP3 and WAV"));
        let mut wrong_model = speech_request("eve", AudioFormat::Mp3);
        wrong_model.model = "chat-model".into();
        let rejected: Vec<_> = provider.text_to_speech(wrong_model).collect().await;
        assert!(last_error(&rejected).contains("grok-tts"));
        let unauthorized: Vec<_> = provider
            .text_to_speech(speech_request("eve", AudioFormat::Mp3))
            .collect()
            .await;
        assert_eq!(unauthorized.len(), 1);
        let error = last_error(&unauthorized);
        assert!(error.contains("401"));
        assert!(!error.contains("example-key"));
        assert_eq!(server.request().await.body["output_format"]["codec"], "mp3");
    }

    #[tokio::test]
    async fn speech_lists_voice_ids_and_names() {
        let body =
            json!({"voices": [{"voice_id": "eve", "name": "Eve", "language": "multilingual"}]});
        let server = serve_one(200, "application/json", body.to_string()).await;
        let provider = XaiProvider::new("example-key")
            .with_base_url(Url::parse(&format!("{}/v1", server.url)).unwrap())
            .unwrap();
        let voices = provider.list_voices(speech::MODEL_ID).await.unwrap();
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].id, "eve");
        assert_eq!(voices[0].name, "Eve");
        let sent = server.request().await;
        assert!(sent.line.starts_with("GET /v1/tts/voices "));
        assert!(sent.headers.contains("authorization: bearer example-key"));
    }

    #[tokio::test]
    async fn subscription_stream_does_not_follow_redirects() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let base = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut length = 0;
            loop {
                let mut line = String::new();
                assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
            }
            socket.read_exact(&mut vec![0; length]).await.unwrap();
            socket
                .get_mut()
                .write_all(
                    b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /other\r\nContent-Length: 0\r\n\r\n",
                )
                .await
                .unwrap();
        });
        let mut provider = XaiProvider::with_subscription(Arc::new(RotatingSubToken {
            calls: AtomicUsize::new(0),
        }));
        provider.base_url = Url::parse(&format!("http://{base}/v1")).unwrap();

        let request =
            CompletionRequest::new("xai:grok-4.7".parse().unwrap(), vec![Message::user("Hi")]);
        let events: Vec<_> = provider.complete(request).collect().await;
        let error = last_error(&events);
        assert!(error.contains("307"), "{error}");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn web_search_and_x_search_serialize_filters_and_collect_citations() {
        let web_reply = json!({
            "id": "resp_web",
            "model": "grok-4.7",
            "citations": ["https://docs.grok.com/models", "https://x.ai/news"],
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "Grok 4.7 has a 500k context window.[[1]](https://docs.grok.com/models)",
                    "annotations": [{
                        "type": "url_citation",
                        "url": "https://docs.grok.com/models",
                        "title": "1"
                    }]
                }]
            }],
            "usage": {"input_tokens": 20, "output_tokens": 15, "total_tokens": 35, "cost_in_usd_ticks": 50_000_000}
        });
        let x_reply = json!({
            "id": "resp_x",
            "model": "grok-4.7",
            "citations": ["https://x.com/xai/status/100"],
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "Latest update from @xai.[[1]](https://x.com/xai/status/100)"
                }]
            }]
        });
        let server = serve(vec![
            (200, "application/json", web_reply.to_string()),
            (200, "application/json", x_reply.to_string()),
        ])
        .await;
        let provider = XaiProvider::new("example-key")
            .with_base_url(Url::parse(&format!("{}/v1", server.url)).unwrap())
            .unwrap();

        let web = provider
            .web_search(
                "grok-4.7",
                "Grok 4.7 context window",
                &XaiWebSearchOptions {
                    allowed_domains: vec!["docs.grok.com".into()],
                    excluded_domains: vec![],
                    enable_image_understanding: Some(true),
                    enable_image_search: Some(false),
                    user_location: Some(XaiUserLocation {
                        country: Some("US".into()),
                        city: Some("Austin".into()),
                        ..Default::default()
                    }),
                },
                Some(2),
            )
            .await
            .unwrap();
        assert!(web.text.contains("500k context window"));
        assert_eq!(
            web.citations,
            vec!["https://docs.grok.com/models", "https://x.ai/news"]
        );
        assert_eq!(web.usage.unwrap().billed_usd, Some(Decimal::new(5, 3)));

        let x = provider
            .x_search(
                "grok-4.7",
                "xAI announcements",
                &XaiXSearchOptions {
                    allowed_x_handles: vec!["@xai".into()],
                    excluded_x_handles: vec![],
                    from_date: Some("2026-09-01".into()),
                    to_date: Some("2026-10-01".into()),
                    enable_image_understanding: Some(true),
                    enable_video_understanding: Some(false),
                },
                Some(2),
            )
            .await
            .unwrap();
        assert_eq!(x.citations, vec!["https://x.com/xai/status/100"]);

        let requests = server.requests().await;
        assert_eq!(requests[0].body["max_turns"], 2);
        assert_eq!(
            requests[0].body["tools"][0],
            json!({
                "type": "web_search",
                "allowed_domains": ["docs.grok.com"],
                "enable_image_understanding": true,
                "enable_image_search": false,
                "user_location": {"type": "approximate", "country": "US", "city": "Austin"}
            })
        );
        assert_eq!(
            requests[1].body["tools"][0],
            json!({
                "type": "x_search",
                "allowed_x_handles": ["xai"],
                "from_date": "2026-09-01",
                "to_date": "2026-10-01",
                "enable_image_understanding": true,
                "enable_video_understanding": false
            })
        );

        // Mutually exclusive filters and bad dates are rejected before sending requests.
        assert!(
            XaiWebSearchOptions {
                allowed_domains: vec!["a.example".into()],
                excluded_domains: vec!["b.example".into()],
                ..Default::default()
            }
            .to_tool_value()
            .is_err()
        );
        assert!(
            XaiXSearchOptions {
                from_date: Some("2026/09/01".into()),
                ..Default::default()
            }
            .to_tool_value()
            .is_err()
        );
    }

    #[tokio::test]
    async fn imagine_generates_and_edits_images_with_normalized_resolution() {
        let png_b64 = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG\r\n\x1a\npixel");
        let gen_reply = json!({
            "data": [{"b64_json": png_b64, "mime_type": "image/png"}],
            "usage": {"cost_in_usd_ticks": 200_000_000}
        });
        let single_edit_reply = json!({
            "data": [{"b64_json": png_b64, "mime_type": "image/png"}],
            "usage": {"cost_in_usd_ticks": 220_000_000}
        });
        let multi_edit_reply = json!({
            "data": [{"url": "{base}/edited.webp", "mime_type": "image/webp"}]
        });
        let server = serve(vec![
            (200, "application/json", gen_reply.to_string()),
            (200, "application/json", single_edit_reply.to_string()),
            (200, "application/json", multi_edit_reply.to_string()),
            (200, "image/webp", "webp-bytes".into()),
        ])
        .await;
        let provider = XaiProvider::new("example-key")
            .with_base_url(Url::parse(&format!("{}/v1", server.url)).unwrap())
            .unwrap();

        let gen_events: Vec<_> = provider
            .generate_image(ImageGenRequest {
                model: "grok-imagine-image-2.0".into(),
                prompt: "A red chair".into(),
                size: Some("2K".into()),
                aspect_ratio: Some("16:9".into()),
                quality: Some("High".into()),
                style: None,
                n: Some(1),
                input_references: vec![],
                output_format: None,
            })
            .collect()
            .await;
        assert_eq!(
            files(&gen_events),
            vec![("image/png", b"\x89PNG\r\n\x1a\npixel".as_slice())]
        );
        assert!(gen_events.iter().any(|e| matches!(
            e,
            Ok(StreamEvent::Usage(u)) if u.billed_usd == Some(Decimal::new(2, 2))
        )));

        let single_edit: Vec<_> = provider
            .edit_image(ImageEditRequest {
                edit_boxes: Vec::new(),
                model: "grok-imagine-image-2.0".into(),
                prompt: "Make it blue".into(),
                images: vec!["https://example.com/a.png".into()],
                resolution: Some("1K".into()),
                aspect_ratio: Some("1:1".into()),
                quality: None,
                mask: None,
                output_format: None,
            })
            .collect()
            .await;
        assert_eq!(files(&single_edit).len(), 1);

        let multi_edit: Vec<_> = provider
            .edit_image(ImageEditRequest {
                edit_boxes: Vec::new(),
                model: "grok-imagine-image-2.0".into(),
                prompt: "Combine <IMAGE_0> and <IMAGE_1>".into(),
                images: vec![
                    "https://example.com/a.png".into(),
                    "https://example.com/b.png".into(),
                ],
                resolution: Some("1.5K".into()),
                aspect_ratio: None,
                quality: None,
                mask: None,
                output_format: None,
            })
            .collect()
            .await;
        assert_eq!(
            files(&multi_edit),
            vec![("image/webp", b"webp-bytes".as_slice())]
        );

        let sent = server.requests().await;
        assert!(sent[0].line.starts_with("POST /v1/images/generations "));
        assert_eq!(sent[0].body["resolution"], "2k");
        assert_eq!(sent[0].body["aspect_ratio"], "16:9");
        assert_eq!(sent[0].body["quality"], "high");

        assert!(sent[1].line.starts_with("POST /v1/images/edits "));
        assert_eq!(sent[1].body["resolution"], "1k");
        assert_eq!(
            sent[1].body["image"],
            json!({"url": "https://example.com/a.png", "type": "image_url"})
        );
        assert!(sent[1].body.get("images").is_none());

        assert!(sent[2].line.starts_with("POST /v1/images/edits "));
        assert_eq!(sent[2].body["resolution"], "1.5k");
        assert!(sent[2].body.get("image").is_none());
        assert_eq!(sent[2].body["images"].as_array().unwrap().len(), 2);

        // Unsupported mask and output_format fail cleanly before making network calls.
        let mask_err: Vec<_> = provider
            .edit_image(ImageEditRequest {
                edit_boxes: Vec::new(),
                model: "grok-imagine-image-2.0".into(),
                prompt: "Edit".into(),
                images: vec!["https://example.com/a.png".into()],
                resolution: None,
                aspect_ratio: None,
                quality: None,
                mask: Some("https://example.com/mask.png".into()),
                output_format: None,
            })
            .collect()
            .await;
        assert!(last_error(&mask_err).contains("mask"));

        let fmt_err: Vec<_> = provider
            .generate_image(ImageGenRequest {
                model: "grok-imagine-image-2.0".into(),
                prompt: "Chair".into(),
                size: None,
                aspect_ratio: None,
                quality: None,
                style: None,
                n: None,
                input_references: vec![],
                output_format: Some(ImageOutputFormat::Png),
            })
            .collect()
            .await;
        assert!(last_error(&fmt_err).contains("output file format"));
    }

    #[tokio::test]
    async fn imagine_video_generates_edits_polls_and_enforces_moderation() {
        let server = serve(vec![
            (
                200,
                "application/json",
                r#"{"request_id":"vid_req_1"}"#.into(),
            ),
            (
                200,
                "application/json",
                r#"{"status":"pending","progress":45}"#.into(),
            ),
            (
                200,
                "application/json",
                r#"{"status":"done","model":"grok-imagine-video-1.5","usage":{"cost_in_usd_ticks":3000000000},"video":{"url":"{base}/clip.mp4","duration":6,"respect_moderation":true}}"#.into(),
            ),
            (200, "video/mp4", "mp4-payload".into()),
            // Video edit job followed by moderation filter rejection.
            (
                200,
                "application/json",
                r#"{"request_id":"vid_edit_2"}"#.into(),
            ),
            (
                200,
                "application/json",
                r#"{"status":"done","video":{"url":"","duration":6,"respect_moderation":false}}"#
                    .into(),
            ),
        ])
        .await;
        let provider = XaiProvider::new("example-key")
            .with_base_url(Url::parse(&format!("{}/v1", server.url)).unwrap())
            .unwrap()
            .with_video_poll_interval(Duration::from_millis(1));

        let events: Vec<_> = provider
            .generate_video(VideoGenRequest {
                audio_references: Vec::new(),
                model: "grok-imagine-video-1.5".into(),
                description: "A rover crossing red dunes".into(),
                resolution: Some("720P".into()),
                aspect_ratio: Some("16:9".into()),
                duration: Some(6),
                generate_audio: Some(false),
                frame_images: vec![
                    FrameImage {
                        url: "https://example.com/start.png".into(),
                        frame_type: "first_frame".into(),
                    },
                    FrameImage {
                        url: "https://example.com/end.png".into(),
                        frame_type: "last_frame".into(),
                    },
                ],
                input_references: vec!["https://example.com/style.png".into()],
                video_references: vec![],
            })
            .collect()
            .await;

        assert_eq!(
            files(&events),
            vec![("video/mp4", b"mp4-payload".as_slice())]
        );
        assert!(events.iter().any(|e| matches!(
            e,
            Ok(StreamEvent::Usage(u)) if u.billed_usd == Some(Decimal::new(3, 1))
        )));

        let moderated: Vec<_> = provider
            .generate_video(VideoGenRequest {
                audio_references: Vec::new(),
                model: "grok-imagine-video".into(),
                description: "Add sunglasses".into(),
                resolution: None,
                aspect_ratio: None,
                duration: None,
                generate_audio: None,
                frame_images: vec![],
                input_references: vec![],
                video_references: vec!["https://example.com/source.mp4".into()],
            })
            .collect()
            .await;
        let err = moderated.last().unwrap().as_ref().unwrap_err();
        assert_eq!(
            err.downcast_ref::<LlmError>().map(|e| e.kind),
            Some(LlmErrorKind::ContentFiltered)
        );

        let sent = server.requests().await;
        assert!(sent[0].line.starts_with("POST /v1/videos/generations "));
        assert_eq!(sent[0].body["duration"], 6);
        assert_eq!(sent[0].body["generate_audio"], false);
        assert_eq!(
            sent[0].body["last_frame"],
            json!({"url": "https://example.com/end.png"})
        );
        assert_eq!(sent[0].body["resolution"], "720p");
        assert_eq!(sent[0].body["aspect_ratio"], "16:9");
        assert_eq!(
            sent[0].body["image"],
            json!({"url": "https://example.com/start.png"})
        );
        assert_eq!(
            sent[0].body["reference_images"],
            json!([{"url": "https://example.com/style.png"}])
        );
        assert!(sent[1].line.starts_with("GET /v1/videos/vid_req_1 "));
        assert!(sent[4].line.starts_with("POST /v1/videos/edits "));
        assert_eq!(
            sent[4].body["video"],
            json!({"url": "https://example.com/source.mp4"})
        );
    }

    #[tokio::test]
    async fn model_catalog_parses_pricing_long_context_and_video_models() {
        let models_json = json!({
            "object": "list",
            "data": [
                {
                    "id": "grok-4.7",
                    "created": 1776556800,
                    "context_length": 500000,
                    "prompt_text_token_price": 20000,
                    "cached_prompt_text_token_price": 2000,
                    "prompt_image_token_price": 20000,
                    "completion_text_token_price": 60000,
                    "prompt_text_token_price_long_context": 40000,
                    "long_context_threshold": 200000,
                    "capabilities": {"reasoning_effort": ["low", "medium", "high", "xhigh"]}
                },
                {
                    "id": "grok-imagine-image-2.0",
                    "created": 1769472000,
                    "image_price": 200000000
                }
            ]
        });
        let videos_json = json!({
            "models": [
                {
                    "id": "grok-imagine-video-1.5",
                    "created": 1769472000,
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["video"]
                }
            ]
        });
        let server = serve(vec![
            (200, "application/json", models_json.to_string()),
            (200, "application/json", videos_json.to_string()),
        ])
        .await;
        let provider = XaiProvider::new("example-key")
            .with_base_url(Url::parse(&format!("{}/v1", server.url)).unwrap())
            .unwrap();

        let catalog = provider.list_models().await.unwrap();
        assert_eq!(catalog.len(), 4);
        let speech = catalog.iter().find(|m| m.id == speech::MODEL_ID).unwrap();
        assert_eq!(speech.categories, [ModelCategory::Tts]);
        assert!(speech.capabilities.audio_output);

        let grok = catalog.iter().find(|m| m.id == "grok-4.7").unwrap();
        assert_eq!(grok.context_length, Some(500_000));
        assert!(grok.capabilities.reasoning);
        assert!(grok.capabilities.images);
        assert_eq!(grok.pricing.prompt, Some(Decimal::new(2, 6)));
        assert_eq!(grok.pricing.completion, Some(Decimal::new(6, 6)));
        assert_eq!(grok.pricing.cache_read, Some(Decimal::new(2, 7)));
        let long = grok.pricing.long_prompt.unwrap();
        assert_eq!(long.max_normal_tokens, 199_999);
        assert_eq!(long.multiplier, Decimal::TWO);

        let image = catalog
            .iter()
            .find(|m| m.id == "grok-imagine-image-2.0")
            .unwrap();
        assert!(image.capabilities.image_generation);
        assert!(image.image.editing);
        assert_eq!(image.pricing.image, Some(Decimal::new(2, 2)));

        let video = catalog
            .iter()
            .find(|m| m.id == "grok-imagine-video-1.5")
            .unwrap();
        assert!(video.capabilities.video_generation);
        assert!(video.categories.contains(&ModelCategory::ImageToVideo));
    }

    #[tokio::test]
    async fn native_compaction_calls_responses_compact_endpoint() {
        let reply = json!({
            "model": "grok-4.7",
            "output": [
                {"type": "compaction", "id": "cmp_1", "encrypted_content": "opaque_xai_state"}
            ],
            "usage": {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}
        });
        let server = serve_one(200, "application/json", reply.to_string()).await;
        let provider = XaiProvider::new("example-key")
            .with_base_url(Url::parse(&format!("{}/v1", server.url)).unwrap())
            .unwrap();
        let compacted = provider
            .compact(
                CompletionRequest::new(
                    "xai:grok-4.7".parse().unwrap(),
                    vec![Message::system("System rule"), Message::user("Long task")],
                ),
                "Keep active work",
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(compacted.usage.total_tokens, 60);
        let sent = server.request().await;
        assert!(sent.line.starts_with("POST /v1/responses/compact "));
        assert_eq!(sent.body["instructions"], "System rule\n\nKeep active work");
    }
}
