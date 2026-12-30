//! Qwen-TTS HTTP synthesis and its published system voice catalog.

use anyhow::{Context, ensure};
use flashmind_types::{
    AudioFormat, CompletionStream, FinishReason, StreamEvent, TtsRequest, Voice,
};
use futures_util::StreamExt;
use reqwest::{Client, Error, RequestBuilder, Response};
use serde::Deserialize;
use serde_json::json;
use url::Url;

pub(crate) const MODEL: &str = "qwen3-tts-flash";
const MAX_INPUT_CHARACTERS: usize = 600;

// https://www.alibabacloud.com/help/en/model-studio/qwen-tts-voice-list
#[rustfmt::skip]
const VOICES: &[&str] = &[
    "Cherry", "Serena", "Ethan", "Chelsie", "Momo", "Vivian", "Moon", "Maia", "Kai", "Nofish",
    "Bella", "Jennifer", "Ryan", "Katerina", "Aiden", "Eldric Sage", "Mia", "Mochi", "Bellona",
    "Vincent", "Bunny", "Neil", "Elias", "Arthur", "Nini", "Seren", "Pip", "Stella", "Bodega",
    "Sonrisa", "Alek", "Dolce", "Sohee", "Ono Anna", "Lenn", "Emilien", "Andre", "Radio Gol",
    "Jada", "Dylan", "Li", "Marcus", "Roy", "Peter", "Sunny", "Eric", "Rocky", "Kiki",
];

pub(crate) fn list_voices(model: &str) -> Option<Vec<Voice>> {
    matches!(model, "" | MODEL).then(|| {
        VOICES
            .iter()
            .map(|&id| Voice {
                id: id.into(),
                name: id.into(),
            })
            .collect()
    })
}

#[derive(Deserialize)]
struct SpeechResponse {
    code: Option<String>,
    output: Option<SpeechOutput>,
}

#[derive(Deserialize)]
struct SpeechOutput {
    audio: SpeechAudio,
}

#[derive(Deserialize)]
struct SpeechAudio {
    url: String,
}

pub(crate) fn generate(
    client: Client,
    builder: RequestBuilder,
    request: TtsRequest,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let response = open_audio(client, builder, request).await?;
        let mut chunks = response.bytes_stream();
        let mut received_audio = 0;
        while let Some(chunk) = chunks.next().await {
            let chunk = chunk.map_err(Error::without_url).context("cannot read Alibaba speech audio")?;
            if !chunk.is_empty() {
                received_audio += chunk.len();
                if received_audio > 32 * 1024 * 1024 {
                    Err(anyhow::anyhow!("Alibaba speech exceeded 32 MiB"))?;
                }
                yield StreamEvent::AudioDelta { data: chunk.to_vec(), format: "wav".into() };
            }
        }
        if received_audio == 0 {
            Err(anyhow::anyhow!("Alibaba speech download returned no audio"))?;
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

async fn open_audio(
    client: Client,
    builder: RequestBuilder,
    request: TtsRequest,
) -> anyhow::Result<Response> {
    ensure!(
        request.model == MODEL,
        "Alibaba speech supports model {MODEL}"
    );
    ensure!(
        matches!(request.response_format, AudioFormat::Wav),
        "Alibaba Qwen3 TTS Flash supports WAV output"
    );
    ensure!(
        !request.input.trim().is_empty(),
        "Alibaba speech requires text"
    );
    ensure!(
        request.input.chars().take(MAX_INPUT_CHARACTERS + 1).count() <= MAX_INPUT_CHARACTERS,
        "Alibaba speech accepts at most {MAX_INPUT_CHARACTERS} characters"
    );
    ensure!(
        !request.voice.trim().is_empty(),
        "Alibaba speech requires a voice"
    );

    let response = builder
        .json(&json!({
            "model": request.model,
            "input": { "text": request.input, "voice": request.voice },
        }))
        .send()
        .await
        .map_err(Error::without_url)
        .context("Alibaba speech request failed")?;
    let status = response.status();
    ensure!(
        status.is_success(),
        "Alibaba speech request returned HTTP {status}"
    );
    let origin = response.url().origin();
    let payload: SpeechResponse = response
        .json()
        .await
        .map_err(Error::without_url)
        .context("invalid Alibaba speech response")?;
    ensure!(
        payload.code.is_none_or(|code| code.is_empty()),
        "Alibaba speech API returned an error"
    );
    let audio = payload
        .output
        .context("Alibaba speech response missing audio")?
        .audio;
    let mut url =
        Url::parse(&audio.url).map_err(|_| anyhow::anyhow!("invalid Alibaba speech audio URL"))?;
    // DashScope can return an HTTP URL for a signed Alibaba Object Storage download.
    if url.scheme() == "http"
        && url
            .domain()
            .is_some_and(|host| host.ends_with(".aliyuncs.com"))
    {
        url.set_scheme("https")
            .map_err(|()| anyhow::anyhow!("invalid Alibaba speech audio URL"))?;
    }
    ensure!(
        (url.scheme() == "https" || (url.scheme() == "http" && url.origin() == origin))
            && url.username().is_empty()
            && url.password().is_none(),
        "invalid Alibaba speech audio URL"
    );
    let response = client
        .get(url)
        .send()
        .await
        .map_err(Error::without_url)
        .context("Alibaba speech download failed")?;
    let status = response.status();
    ensure!(
        status.is_success(),
        "Alibaba speech download returned HTTP {status}"
    );
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OpenAiProvider;
    use crate::openai_compat::OpenAiCompatProfile;
    use crate::test_server::{last_error, serve, serve_one};
    use flashmind_types::LlmProvider;

    fn provider(base_url: &str) -> OpenAiProvider {
        OpenAiProvider::builder(format!("{base_url}/gateway/compatible-mode/v1"))
            .profile(OpenAiCompatProfile::Alibaba)
            .api_key("mock-dashscope-key")
            .build()
            .unwrap()
    }

    fn speech_request() -> TtsRequest {
        TtsRequest {
            model: MODEL.into(),
            input: "Hello from a local test.".into(),
            voice: "Cherry".into(),
            response_format: AudioFormat::Wav,
        }
    }

    #[tokio::test]
    async fn uses_native_speech_endpoint_and_downloads_audio_without_api_key() {
        let server = serve(vec![
            (
                200,
                "application/json",
                json!({
                    "code": "",
                    "output": { "audio": { "data": "", "url": "{base}/speech.wav?signature=mock-signature" } },
                }).to_string(),
            ),
            (200, "audio/wav", "RIFFmockWAVE".into()),
        ]).await;
        let provider = provider(&server.url);
        let voices = provider.list_voices(MODEL).await.unwrap();
        assert_eq!(voices[0].id, "Cherry");
        assert!(voices.iter().any(|voice| voice.id == "Eldric Sage"));
        assert!(
            provider
                .list_voices("qwen3-tts-flash-realtime")
                .await
                .is_none()
        );

        let mut stream = provider.text_to_speech(speech_request());
        let mut audio = Vec::new();
        loop {
            match stream.next().await.unwrap().unwrap() {
                StreamEvent::AudioDelta { data, format } => {
                    assert_eq!(format, "wav");
                    audio.extend(data);
                }
                StreamEvent::Finished(FinishReason::Stop) => break,
                _ => panic!("expected speech audio or successful completion"),
            }
        }
        assert!(stream.next().await.is_none());
        assert_eq!(audio, b"RIFFmockWAVE");

        let requests = server.requests().await;
        assert_eq!(
            requests[0].line,
            "POST /gateway/api/v1/services/aigc/multimodal-generation/generation HTTP/1.1"
        );
        assert!(
            requests[0]
                .headers
                .contains("authorization: bearer mock-dashscope-key")
        );
        assert_eq!(
            requests[0].body,
            json!({
                "model": MODEL,
                "input": { "text": "Hello from a local test.", "voice": "Cherry" },
            })
        );
        assert_eq!(
            requests[1].line,
            "GET /speech.wav?signature=mock-signature HTTP/1.1"
        );
        assert!(!requests[1].headers.contains("authorization:"));
    }

    #[tokio::test]
    async fn rejects_unsupported_format_before_request() {
        let server = serve_one(400, "application/json", "{}".into()).await;
        let request = TtsRequest {
            response_format: AudioFormat::Mp3,
            ..speech_request()
        };
        let events: Vec<_> = provider(&server.url)
            .text_to_speech(request)
            .collect()
            .await;
        assert!(last_error(&events).contains("WAV output"));
    }

    #[tokio::test]
    async fn download_error_omits_signed_url_and_body() {
        let server = serve(vec![
            (
                200,
                "application/json",
                r#"{"output":{"audio":{"url":"{base}/speech.wav?signature=mock-signature"}}}"#
                    .into(),
            ),
            (403, "text/plain", "mock-signature".into()),
        ])
        .await;
        let events: Vec<_> = provider(&server.url)
            .text_to_speech(speech_request())
            .collect()
            .await;
        let error = last_error(&events);
        assert!(error.contains("403"));
        assert!(!error.contains("mock-signature"));
        server.requests().await;
    }
}
