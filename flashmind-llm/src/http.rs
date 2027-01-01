//! HTTP utilities including shared client, TLS config, retry logic, and rate limiting.
//!
//! Provides [`send_with_retry`] for automatic retry on 429/5xx responses with fixed-interval
//! backoff (2s between retries, 120s total budget). All provider modules use this instead of
//! raw `reqwest` calls to ensure consistent error handling and metrics.

use std::sync::{Arc, LazyLock, PoisonError, RwLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use flashmind_types::{
    CompletionStream, FinishReason, ImageEditDetail, ImageOutputFormat, LlmError, LlmErrorKind,
    StreamEvent, SttRequest, TokenUsage, TtsRequest, Voice,
};
use futures_util::{Stream, StreamExt};
use metrics;
use ratelimit::Ratelimiter;
use reqwest::{Client, ClientBuilder, Error, RequestBuilder, Response};
use rust_decimal::Decimal;
use serde::Deserialize;
use tokio::time::Instant;

/// Maximum number of retries after the initial request with [`send_with_retry`].
pub const MAX_RETRIES: u32 = 30;
const RETRY_INTERVAL_MS: u64 = 2000;
const RETRY_BUDGET_SECS: u64 = 120;

/// TLS settings with the bundled root certificates and an explicit provider.
pub fn tls_config() -> rustls::ClientConfig {
    let root_store =
        rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    // The aws-lc-rs default provider has cipher suites and key exchange
    // groups for both default protocol versions, so this cannot fail.
    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .expect("the aws-lc-rs provider supports the default TLS versions")
    .with_root_certificates(root_store)
    .with_no_client_auth();
    config.enable_early_data = true;
    config.alpn_protocols = vec![
        #[cfg(feature = "http2")]
        b"h2".to_vec(),
        b"http/1.1".to_vec(),
    ];
    config
}

/// TLS settings for WebSocket connections. The upgrade needs HTTP/1.1, so
/// this offers no other ALPN protocol.
#[cfg(any(
    feature = "mistral-realtime",
    feature = "elevenlabs-realtime",
    feature = "openai-realtime",
    feature = "gemini-live",
    feature = "elevenlabs-agents"
))]
pub(crate) fn websocket_tls_config() -> Arc<rustls::ClientConfig> {
    install_crypto_provider();
    let mut config = tls_config();
    config.enable_early_data = false;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Arc::new(config)
}

#[cfg(any(
    feature = "mistral-realtime",
    feature = "elevenlabs-realtime",
    feature = "openai-realtime",
    feature = "gemini-live",
    feature = "elevenlabs-agents"
))]
pub(crate) async fn send_websocket_messages(
    socket: &mut yawc::TcpWebSocket,
    messages: impl IntoIterator<Item = String>,
    error_context: &'static str,
) -> anyhow::Result<()> {
    use anyhow::Context;
    use futures_util::SinkExt;

    for message in messages {
        socket
            .send(yawc::Frame::text(message))
            .await
            .context(error_context)?;
    }
    Ok(())
}

fn install_crypto_provider() {
    // Fails only when a provider is already installed, which is the goal.
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
}

static HTTP_CLIENT: LazyLock<Client> = LazyLock::new(|| {
    http_client_builder()
        .build()
        .expect("failed to build HTTP client")
});

static STREAMING_HTTP_CLIENT: LazyLock<RwLock<Client>> = LazyLock::new(|| {
    RwLock::new(
        streaming_client_builder()
            .build()
            .expect("the streaming HTTP client must initialize before requests can run"),
    )
});

/// Client without a total or read timeout. The stream reader owns its idle deadline.
pub(crate) fn streaming_http_client() -> Client {
    STREAMING_HTTP_CLIENT
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// Replaces the streaming client after a stream broke, so the retry opens a
/// new connection instead of reusing one from the pool. Streams still
/// running keep the old client until they end.
pub(crate) fn renew_streaming_connections() {
    match streaming_client_builder().build() {
        Ok(client) => {
            *STREAMING_HTTP_CLIENT
                .write()
                .unwrap_or_else(PoisonError::into_inner) = client;
        }
        Err(error) => tracing::warn!(%error, "Could not renew the streaming HTTP client"),
    }
}

/// Renews the streaming connections when a stream yields an error, for
/// parsers that fail through `?` rather than at one place.
pub(crate) fn renew_on_error<T>(item: &anyhow::Result<T>) {
    if item.is_err() {
        renew_streaming_connections();
    }
}

/// Builder for a streaming HTTP client without a total or read timeout.
pub(crate) fn streaming_client_builder() -> ClientBuilder {
    client_builder()
        .pool_idle_timeout(Duration::from_secs(90))
        .tcp_keepalive(Duration::from_secs(60))
}

/// Returns a clone of the shared HTTP client (cheap — just an Arc bump).
pub fn http_client() -> Client {
    HTTP_CLIENT.clone()
}

/// Create a pre-configured reqwest client builder with rustls TLS and compression enabled.
///
/// Use this when you need to customize the client beyond what [`http_client`] provides.
pub fn http_client_builder() -> ClientBuilder {
    client_builder().read_timeout(Duration::from_secs(RETRY_BUDGET_SECS))
}

fn client_builder() -> ClientBuilder {
    install_crypto_provider();
    Client::builder()
        .use_preconfigured_tls(tls_config())
        .user_agent("Flash/1.0 (Flashmind Labs)")
        .connect_timeout(Duration::from_secs(30))
}

/// Send an HTTP request with automatic retry on transient failures.
///
/// Retries on:
/// - **Connection errors** (DNS failures, refused connections, etc.)
/// - **Timeouts** (connection timeout, request timeout)
/// - **429 Rate Limit** responses
/// - **5xx Server Errors**
///
/// Uses a fixed 2s retry interval or respects the `Retry-After` header if provided.
/// The 120s deadline covers attempts, waits, and the returned response body.
/// Gives up after MAX_RETRIES retries, or when the next wait would reach the deadline.
/// Set shorter total timeouts on the request builder: the deadline sets a
/// request timeout, which overrides the client's total timeout.
pub async fn send_with_retry(
    build_request: impl Fn() -> RequestBuilder,
) -> Result<Response, Error> {
    send_with_retry_budget(
        build_request,
        Duration::from_secs(RETRY_BUDGET_SECS),
        Duration::from_millis(RETRY_INTERVAL_MS),
    )
    .await
}

async fn send_with_retry_budget(
    build_request: impl Fn() -> RequestBuilder,
    budget: Duration,
    retry_interval: Duration,
) -> Result<Response, Error> {
    send_with_retry_mode(
        build_request,
        budget,
        retry_interval,
        ResponseBody::Buffered,
        &mut None,
    )
    .await
}

enum ResponseBody {
    Buffered,
    Streaming,
}

/// Bound retries and response headers while leaving the stream's body deadline to its reader.
pub(crate) async fn send_stream_with_retry(
    build_request: impl Fn() -> RequestBuilder,
) -> anyhow::Result<Response> {
    send_stream_with_retry_budget(
        build_request,
        Duration::from_secs(RETRY_BUDGET_SECS),
        Duration::from_millis(RETRY_INTERVAL_MS),
    )
    .await
}

async fn send_stream_with_retry_budget(
    build_request: impl Fn() -> RequestBuilder,
    budget: Duration,
    retry_interval: Duration,
) -> anyhow::Result<Response> {
    let mut unconnected = None;
    let response = tokio::time::timeout(
        budget,
        send_with_retry_mode(
            build_request,
            budget,
            retry_interval,
            ResponseBody::Streaming,
            &mut unconnected,
        ),
    )
    .await;
    match (response, unconnected) {
        (Ok(response), _) => Ok(response?),
        (Err(_), Some(error)) => Err(error.into()),
        (Err(elapsed), None) => {
            Err(anyhow::Error::new(elapsed).context("LLM stream connection deadline exceeded"))
        }
    }
}

/// `unconnected` holds the error of the attempt before the current one, if it
/// got no connection. It says what went wrong when a deadline cuts this short.
async fn send_with_retry_mode(
    build_request: impl Fn() -> RequestBuilder,
    budget: Duration,
    retry_interval: Duration,
    body: ResponseBody,
    unconnected: &mut Option<Error>,
) -> Result<Response, Error> {
    let deadline = Instant::now() + budget;
    let mut attempt = 0;

    loop {
        attempt += 1;
        let (client, request) = build_request().build_split();
        let mut request = request?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if matches!(body, ResponseBody::Buffered) {
            let timeout = request
                .timeout()
                .copied()
                .unwrap_or(remaining)
                .min(remaining);
            *request.timeout_mut() = Some(timeout);
        }
        let result = client.execute(request).await;

        let wait = match &result {
            Err(error) if error.is_connect() || error.is_timeout() => retry_interval,
            Ok(response)
                if response.status().as_u16() == 429 || response.status().is_server_error() =>
            {
                response
                    .headers()
                    .get("retry-after")
                    .and_then(|value| value.to_str().ok())
                    .and_then(|value| retry_after_delay(value, Utc::now()))
                    .unwrap_or(retry_interval)
            }
            _ => return result,
        };

        if attempt > MAX_RETRIES || wait >= deadline.saturating_duration_since(Instant::now()) {
            return result;
        }

        metrics::counter!("llm.http.retries").increment(1);
        if let Err(error) = &result {
            metrics::counter!("llm.http.retry_reason.connection").increment(1);
            tracing::warn!(
                attempt,
                wait_ms = wait.as_millis(),
                error = ?error,
                "Connection failed, retrying"
            );
        } else if let Ok(response) = &result {
            let status = response.status();
            if status.as_u16() == 429 {
                metrics::counter!("llm.http.retry_reason.rate_limit").increment(1);
            } else {
                metrics::counter!("llm.http.retry_reason.server_error").increment(1);
            }
            tracing::warn!(
                attempt,
                wait_ms = wait.as_millis(),
                status = status.as_u16(),
                "Retryable response, retrying"
            );
        }

        tokio::time::sleep(wait).await;
        if Instant::now() >= deadline {
            return result;
        }
        *unconnected = result.err().filter(Error::is_connect);
    }
}

pub(crate) fn retry_after_delay(value: &str, now: DateTime<Utc>) -> Option<Duration> {
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    DateTime::parse_from_rfc2822(value)
        .ok()
        .map(|date| date.signed_duration_since(now).to_std().unwrap_or_default())
}

/// Create a token-bucket rate limiter for the given requests-per-minute.
pub fn create_rate_limiter(rpm: u32) -> Arc<Ratelimiter> {
    let rpm = rpm.max(1);
    tracing::debug!(rpm, "creating LLM rate limiter");

    Arc::new(
        Ratelimiter::builder(rpm as u64)
            .max_tokens(rpm as u64)
            .initial_available(rpm as u64)
            .build()
            .expect("LLM rate limiter"),
    )
}

/// Wait until the rate limiter allows a request.
pub async fn wait_for_rate_limit(limiter: &Ratelimiter) {
    use ratelimit::TryWaitError;
    loop {
        match limiter.try_wait() {
            Ok(()) => return,
            Err(TryWaitError::Insufficient(wait)) => tokio::time::sleep(wait).await,
            Err(_) => {
                tracing::warn!("unexpected ratelimit error, backing off");
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
        }
    }
}

/// Times one completion request and counts how it ended.
#[derive(Clone, Copy)]
pub(crate) struct RequestTimer(std::time::Instant);

impl RequestTimer {
    pub(crate) fn start() -> Self {
        Self(std::time::Instant::now())
    }

    pub(crate) fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }

    pub(crate) fn failed(&self) {
        metrics::counter!("llm.requests.errors").increment(1);
        self.record_duration();
    }

    pub(crate) fn completed(&self) {
        metrics::counter!("llm.requests.completed").increment(1);
        self.record_duration();
    }

    fn record_duration(&self) {
        metrics::histogram!("llm.request.duration_seconds").record(self.elapsed().as_secs_f64());
    }
}

/// Reads the body of a refused completion, waiting no longer than `timeout`.
pub(crate) async fn error_body(response: Response, timeout: Duration) -> Result<String, LlmError> {
    match tokio::time::timeout(timeout, response.text()).await {
        Ok(text) => Ok(text.unwrap_or_default()),
        Err(_) => Err(LlmError::new(
            LlmErrorKind::StreamError,
            "LLM error response body timed out",
        )),
    }
}

/// A stream that only yields `error`.
pub(crate) fn error_stream(error: anyhow::Error) -> CompletionStream {
    Box::pin(futures_util::stream::once(async { Err(error) }))
}

pub(crate) fn add_extra_args(
    mut body: serde_json::Value,
    extra: &serde_json::Map<String, serde_json::Value>,
) -> anyhow::Result<serde_json::Value> {
    let fields = body
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("request body must be a JSON object"))?;
    for (key, value) in extra {
        if fields.contains_key(key) {
            anyhow::bail!("extra argument '{key}' conflicts with a request field");
        }
        fields.insert(key.clone(), value.clone());
    }
    Ok(body)
}

/// Send a text-to-speech request and stream the audio body as [`StreamEvent::AudioDelta`]s.
///
/// `req` carries the URL and auth; the JSON body is added here.
pub(crate) fn tts_stream(
    req: RequestBuilder,
    request: TtsRequest,
    extra: serde_json::Map<String, serde_json::Value>,
) -> CompletionStream {
    let format = request.response_format.to_string();

    Box::pin(async_stream::stream! {
        let body = serde_json::json!({
            "model": request.model,
            "input": request.input,
            "voice": request.voice,
            "response_format": &format,
        });

        let body = match add_extra_args(body, &extra) {
            Ok(body) => body,
            Err(error) => { yield Err(error); return; }
        };
        let response = match req.json(&body).send().await {
            Ok(r) => r,
            Err(e) => {
                yield Err(anyhow::anyhow!("TTS request failed: {e}"));
                return;
            }
        };

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            yield Err(anyhow::anyhow!("TTS API error ({status}): {text}"));
            return;
        }

        let mut byte_stream = response.bytes_stream();
        while let Some(chunk) = byte_stream.next().await {
            match chunk {
                Ok(bytes) => {
                    yield Ok(StreamEvent::AudioDelta { data: bytes.to_vec(), format: format.clone() });
                }
                Err(e) => {
                    yield Err(anyhow::anyhow!("TTS stream error: {e}"));
                    return;
                }
            }
        }
        yield Ok(StreamEvent::Finished(FinishReason::Stop));
    })
}

/// Send an image generation request and yield the images of an OpenAI-style
/// response.
///
/// `req` is complete. Images get the media type of `format`, PNG by default.
/// With `reported_type`, the type the response names comes first.
pub(crate) fn image_stream(
    req: RequestBuilder,
    limiter: Option<Arc<Ratelimiter>>,
    format: Option<ImageOutputFormat>,
    reported_type: bool,
    on_details: Option<flashmind_types::ImageEditReceiver>,
) -> impl Stream<Item = anyhow::Result<StreamEvent>> {
    #[derive(Deserialize)]
    struct ImageResponse {
        data: Vec<ImageData>,
        #[serde(default)]
        usage: Option<ImageUsage>,
    }
    #[derive(Deserialize)]
    struct ImageUsage {
        #[serde(default)]
        prompt_tokens: u32,
        #[serde(default)]
        completion_tokens: u32,
        #[serde(default)]
        total_tokens: u32,
        #[serde(default)]
        cost: Option<Decimal>,
    }
    #[derive(Deserialize)]
    struct ImageData {
        b64_json: String,
        #[serde(default)]
        media_type: Option<String>,
        #[serde(default)]
        revised_prompt: Option<String>,
        #[serde(default)]
        image_edit_details: Vec<ImageEditDetail>,
    }

    async_stream::try_stream! {
        use base64::Engine;

        if let Some(limiter) = &limiter {
            wait_for_rate_limit(limiter).await;
        }
        let response = send_with_retry(|| req.try_clone().expect("cloneable request"))
            .await
            .map_err(|e| anyhow::anyhow!("Image generation request failed: {e}"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            Err(anyhow::anyhow!("Image generation failed ({status}): {body}"))?;
            return;
        }
        let parsed: ImageResponse = response
            .json()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to parse image response: {e}"))?;

        if let Some(usage) = parsed.usage
            && (usage.prompt_tokens > 0
                || usage.completion_tokens > 0
                || usage.total_tokens > 0
                || usage.cost.is_some())
        {
            yield StreamEvent::Usage(TokenUsage {
                prompt_tokens: usage.prompt_tokens,
                completion_tokens: usage.completion_tokens,
                total_tokens: usage.total_tokens,
                billed_usd: usage.cost,
                ..Default::default()
            });
        }

        for img in parsed.data {
            if let Some(prompt) = &img.revised_prompt {
                yield StreamEvent::ContentDelta(format!("Revised prompt: {prompt}\n"));
            }
            if let Some(receive) = &on_details && !img.image_edit_details.is_empty() {
                receive(img.image_edit_details);
            }
            let data = base64::engine::general_purpose::STANDARD
                .decode(&img.b64_json)
                .map_err(|e| anyhow::anyhow!("Failed to decode image data: {e}"))?;
            yield StreamEvent::FileAttachment {
                filename: String::new(),
                media_type: img.media_type.filter(|_| reported_type).unwrap_or_else(|| {
                    format.unwrap_or(ImageOutputFormat::Png).media_type().into()
                }),
                data,
            };
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    }
}

/// The voices an OpenAI-style endpoint lists, or `None` when it does not.
pub(crate) async fn fetch_voices(req: RequestBuilder) -> Option<Vec<Voice>> {
    #[derive(Deserialize)]
    struct VoicesResponse {
        voices: Vec<VoiceEntry>,
    }
    #[derive(Deserialize)]
    struct VoiceEntry {
        #[serde(alias = "voice_id")]
        id: String,
        name: Option<String>,
    }

    let response = req.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let parsed: VoicesResponse = response.json().await.ok()?;
    let voices = parsed.voices.into_iter().map(|voice| Voice {
        name: voice.name.unwrap_or_else(|| voice.id.clone()),
        id: voice.id,
    });
    Some(voices.collect())
}

/// Send a speech-to-text request as a multipart upload and yield the transcript.
///
/// `req` carries the URL and auth; the multipart form is added here.
pub(crate) fn stt_stream(req: RequestBuilder, request: SttRequest) -> CompletionStream {
    Box::pin(async_stream::stream! {
        let ext = request.media_type.split('/').next_back().unwrap_or("mp3");
        let filename = format!("audio.{ext}");

        let part = reqwest::multipart::Part::bytes(request.audio)
            .file_name(filename)
            .mime_str(&request.media_type)
            .unwrap();

        let mut form = reqwest::multipart::Form::new()
            .text("model", request.model)
            .part("file", part);

        if let Some(lang) = request.language {
            form = form.text("language", lang);
        }

        let response = match req.multipart(form).send().await {
            Ok(r) => r,
            Err(e) => {
                yield Err(anyhow::anyhow!("STT request failed: {e}"));
                return;
            }
        };

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            yield Err(anyhow::anyhow!("STT API error ({status}): {text}"));
            return;
        }

        #[derive(Deserialize)]
        struct TranscriptionResponse {
            text: String,
        }

        match response.json::<TranscriptionResponse>().await {
            Ok(resp) => {
                yield Ok(StreamEvent::ContentDelta(resp.text));
            }
            Err(e) => {
                yield Err(anyhow::anyhow!("Failed to parse transcription response: {e}"));
                return;
            }
        }
        yield Ok(StreamEvent::Finished(FinishReason::Stop));
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::net::Ipv4Addr;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::task::JoinHandle;
    use url::Url;

    use super::*;

    #[test]
    fn tls_only_offers_protocols_the_client_can_use() {
        let protocols = tls_config().alpn_protocols;
        assert!(protocols.iter().any(|p| p == b"http/1.1"));
        assert_eq!(
            protocols.iter().any(|p| p == b"h2"),
            cfg!(feature = "http2")
        );
    }

    #[test]
    fn extra_arguments_preserve_types_and_reject_conflicts() {
        let body = serde_json::json!({"model": "example"});
        let extra = serde_json::from_value(
            serde_json::json!({"lora_strength": 50, "negative_prompt": "clouds,rain"}),
        )
        .unwrap();
        let body = add_extra_args(body, &extra).unwrap();
        assert_eq!(body["lora_strength"], 50);
        assert_eq!(body["negative_prompt"], "clouds,rain");
        let conflicting = serde_json::from_value(serde_json::json!({"model": "other"})).unwrap();
        assert!(add_extra_args(body, &conflicting).is_err());
    }

    #[tokio::test]
    async fn socks5_proxy_urls_are_supported() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let proxy = format!("socks5h://{}", listener.local_addr().unwrap());
        let client = http_client_builder()
            .proxy(reqwest::Proxy::all(proxy).unwrap())
            .build()
            .unwrap();
        // The request must stay alive and keep being polled until the greeting
        // arrives: dropping it after `accept` closes the socket before the
        // client has written anything.
        let request = client.get("http://example.invalid/").send();
        tokio::pin!(request);

        let mut socket = tokio::select! {
            accepted = listener.accept() => accepted.unwrap().0,
            result = &mut request => panic!("the request skipped the SOCKS5 proxy: {result:?}"),
        };
        let version = tokio::select! {
            version = socket.read_u8() => version.unwrap(),
            result = &mut request => panic!("the request ended before the SOCKS5 greeting: {result:?}"),
        };
        assert_eq!(version, 5, "expected a SOCKS5 greeting");
    }

    #[tokio::test]
    async fn audio_requests_preserve_declared_parameters() {
        use futures_util::StreamExt;
        use serde_json::{Value, json};

        for tts in [true, false] {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
            let url = format!("http://{}/", listener.local_addr().unwrap());
            let client = http_client_builder().no_proxy().build().unwrap();
            let stream = if tts {
                tts_stream(
                    client.post(url),
                    TtsRequest {
                        model: "example-tts".into(),
                        input: "example text".into(),
                        voice: "example-voice".into(),
                        response_format: flashmind_types::AudioFormat::Wav,
                    },
                    serde_json::from_value(json!({"speed": 1.25})).unwrap(),
                )
            } else {
                stt_stream(
                    client.post(url),
                    SttRequest {
                        model: "example-stt".into(),
                        audio: b"example audio".to_vec(),
                        media_type: "audio/wav".into(),
                        language: Some("fr".into()),
                    },
                )
            };
            let server = async {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut headers = Vec::new();
                while !headers.ends_with(b"\r\n\r\n") {
                    headers.push(socket.read_u8().await.unwrap());
                }
                let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
                let length: usize = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .unwrap()
                    .parse()
                    .unwrap();
                let mut body = vec![0; length];
                socket.read_exact(&mut body).await.unwrap();
                if tts {
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(
                        body,
                        json!({"model": "example-tts", "input": "example text", "voice": "example-voice", "response_format": "wav", "speed": 1.25})
                    );
                } else {
                    let body = String::from_utf8(body).unwrap();
                    for value in [
                        "name=\"model\"\r\n\r\nexample-stt",
                        "name=\"language\"\r\n\r\nfr",
                        "filename=\"audio.wav\"",
                        "Content-Type: audio/wav",
                        "example audio",
                    ] {
                        assert!(body.contains(value), "missing {value}");
                    }
                }
                let body = if tts {
                    "example audio"
                } else {
                    "{\"text\":\"example transcript\"}"
                };
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
            };
            let (events, ()) = tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(stream.collect::<Vec<_>>(), server)
            })
            .await
            .unwrap();
            assert!(events.into_iter().all(|event| event.is_ok()));
        }
    }

    const OK_RESPONSE: &str = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
    const RETRY_RESPONSE: &str =
        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

    struct TestResponse {
        delay: Duration,
        response: &'static str,
    }

    struct TestServer {
        url: Url,
        task: JoinHandle<()>,
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn read_request(stream: &mut TcpStream) {
        let mut request = Vec::new();
        let mut bytes = [0; 1024];
        while !request.windows(4).any(|window| window == b"\r\n\r\n") {
            let count = stream.read(&mut bytes).await.unwrap();
            assert_ne!(count, 0, "request ended before its headers");
            request.extend_from_slice(&bytes[..count]);
        }
    }

    async fn server(responses: Vec<TestResponse>) -> TestServer {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let task = tokio::spawn(async move {
            for response in responses {
                let (mut stream, _) = listener.accept().await.unwrap();
                read_request(&mut stream).await;
                tokio::time::sleep(response.delay).await;
                let _ = stream.write_all(response.response.as_bytes()).await;
            }
        });
        TestServer { url, task }
    }

    #[tokio::test]
    async fn retry_budget_bounds_all_attempts() {
        let server = server(vec![
            TestResponse {
                delay: Duration::from_millis(70),
                response: RETRY_RESPONSE,
            },
            TestResponse {
                delay: Duration::from_millis(150),
                response: OK_RESPONSE,
            },
        ])
        .await;
        let client = http_client_builder().no_proxy().build().unwrap();
        let attempts = Cell::new(0);
        let start = Instant::now();
        let error = send_with_retry_budget(
            || {
                attempts.set(attempts.get() + 1);
                client.get(server.url.clone())
            },
            Duration::from_millis(200),
            Duration::from_millis(20),
        )
        .await
        .unwrap_err();
        assert!(error.is_timeout());
        assert_eq!(attempts.get(), 2);
        assert!(start.elapsed() < Duration::from_millis(500));
    }

    #[tokio::test]
    async fn request_headers_are_bounded_by_budget() {
        let server = server(vec![TestResponse {
            delay: Duration::from_secs(1),
            response: OK_RESPONSE,
        }])
        .await;
        let client = http_client_builder().no_proxy().build().unwrap();
        let start = Instant::now();
        let error = send_with_retry_budget(
            || client.get(server.url.clone()),
            Duration::from_millis(100),
            Duration::from_millis(20),
        )
        .await
        .unwrap_err();
        assert!(error.is_timeout());
        assert!(start.elapsed() < Duration::from_millis(500));
    }

    #[tokio::test]
    async fn shorter_request_timeout_is_preserved() {
        let server = server(vec![TestResponse {
            delay: Duration::from_secs(1),
            response: OK_RESPONSE,
        }])
        .await;
        let client = http_client_builder().no_proxy().build().unwrap();
        let start = Instant::now();
        let error = send_with_retry_budget(
            || {
                client
                    .get(server.url.clone())
                    .timeout(Duration::from_millis(50))
            },
            Duration::from_secs(1),
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
        assert!(error.is_timeout());
        assert!(start.elapsed() < Duration::from_millis(500));
    }

    #[tokio::test]
    async fn excessive_retry_after_returns_last_response_without_waiting() {
        let server = server(vec![TestResponse {
            delay: Duration::ZERO,
            response: "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 18446744073709551615\r\nContent-Length: 4\r\nConnection: close\r\n\r\nslow",
        }])
        .await;
        let client = http_client_builder().no_proxy().build().unwrap();
        let start = Instant::now();
        let response = send_with_retry_budget(
            || client.get(server.url.clone()),
            Duration::from_secs(1),
            Duration::from_millis(20),
        )
        .await
        .unwrap();
        assert_eq!(response.status().as_u16(), 429);
        assert_eq!(response.text().await.unwrap(), "slow");
        assert!(start.elapsed() < Duration::from_millis(500));
    }

    #[tokio::test]
    async fn active_stream_can_outlive_the_connection_budget() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let server = TestServer {
            url,
            task: tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                read_request(&mut stream).await;
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
                for byte in *b"abc" {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let _ = stream.write_all(&[byte]).await;
                }
            }),
        };
        let client = http_client_builder()
            .no_proxy()
            .read_timeout(Duration::from_millis(200))
            .build()
            .unwrap();
        let response = send_stream_with_retry_budget(
            || client.get(server.url.clone()),
            Duration::from_millis(100),
            Duration::from_millis(20),
        )
        .await
        .unwrap();
        assert_eq!(response.text().await.unwrap(), "abc");
    }

    #[tokio::test]
    async fn stream_headers_and_retries_still_have_a_deadline() {
        let server = server(vec![
            TestResponse {
                delay: Duration::from_millis(70),
                response: RETRY_RESPONSE,
            },
            TestResponse {
                delay: Duration::from_secs(1),
                response: OK_RESPONSE,
            },
        ])
        .await;
        let client = client_builder().no_proxy().build().unwrap();
        let attempts = Cell::new(0);
        let start = Instant::now();
        let error = send_stream_with_retry_budget(
            || {
                attempts.set(attempts.get() + 1);
                client.get(server.url.clone())
            },
            Duration::from_millis(200),
            Duration::from_millis(20),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("connection deadline exceeded"));
        assert_eq!(attempts.get(), 2);
        assert!(start.elapsed() < Duration::from_millis(500));
    }

    #[tokio::test]
    async fn stalled_response_body_has_read_timeout() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let server = TestServer {
            url,
            task: tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                read_request(&mut stream).await;
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nx")
                    .await
                    .unwrap();
                tokio::time::sleep(Duration::from_secs(1)).await;
            }),
        };
        let client = http_client_builder()
            .no_proxy()
            .read_timeout(Duration::from_millis(50))
            .build()
            .unwrap();
        let response = send_with_retry_budget(
            || client.get(server.url.clone()),
            Duration::from_secs(1),
            Duration::from_millis(20),
        )
        .await
        .unwrap();
        let start = Instant::now();
        let error = response.text().await.unwrap_err();
        assert!(error.is_timeout());
        assert!(start.elapsed() < Duration::from_millis(500));
    }

    #[test]
    fn retry_after_accepts_dates_and_seconds_without_overflow() {
        let now = DateTime::parse_from_rfc2822("Wed, 21 Oct 2015 07:28:00 GMT")
            .unwrap()
            .with_timezone(&Utc);
        assert_eq!(retry_after_delay("2", now), Some(Duration::from_secs(2)));
        assert_eq!(
            retry_after_delay("18446744073709551615", now),
            Some(Duration::from_secs(u64::MAX))
        );
        assert_eq!(
            retry_after_delay("Wed, 21 Oct 2015 07:28:03 GMT", now),
            Some(Duration::from_secs(3))
        );
        assert_eq!(
            retry_after_delay("Wed, 21 Oct 2015 07:27:00 GMT", now),
            Some(Duration::ZERO)
        );
        assert_eq!(retry_after_delay("invalid", now), None);
    }

    fn unreachable(error: anyhow::Error) -> bool {
        crate::sse::completion_request_error("example", error)
            .downcast_ref::<flashmind_types::ProviderUnreachable>()
            .is_some()
    }

    #[tokio::test]
    async fn a_deadline_during_a_retry_still_reports_the_failed_connection() {
        let silent = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let silent = format!("http://{}", silent.local_addr().unwrap());
        let refused = crate::test_server::refused_url().await;
        let client = http_client_builder().no_proxy().build().unwrap();
        for (first, expected) in [(&refused, true), (&silent, false)] {
            let attempts = Cell::new(0);
            let error = send_stream_with_retry_budget(
                || {
                    attempts.set(attempts.get() + 1);
                    client.get(if attempts.get() == 1 { first } else { &silent })
                },
                Duration::from_millis(200),
                Duration::from_millis(20),
            )
            .await
            .unwrap_err();
            assert_eq!(unreachable(error), expected);
        }
    }

    #[tokio::test]
    async fn a_tls_failure_is_not_a_missing_network() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("https://{}", listener.local_addr().unwrap());
        let answer = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            socket.write_all(b"this is not TLS").await.unwrap();
            socket.shutdown().await.unwrap();
        };
        let client = http_client_builder().no_proxy().build().unwrap();
        let (error, ()) = tokio::join!(client.get(url).send(), answer);
        let error = error.unwrap_err();
        assert!(error.is_connect());
        assert!(error.is_connect());
        assert!(!unreachable(error.into()));
    }
}
