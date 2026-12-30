//! Speech synthesis and voice discovery through xAI's direct REST API.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, ensure};
use flashmind_types::{
    AudioFormat, CompletionStream, FinishReason, StreamEvent, TtsRequest, Voice,
};
use reqwest::{Client, Error};
use secrecy::ExposeSecret;
use serde::Deserialize;
use serde_json::json;
use url::Url;

use crate::http::streaming_http_client;
use crate::media_download::endpoint;
use crate::responses::AccessTokenSource;

// The REST endpoint selects the model itself. This ID identifies it in Flashmind.
pub(super) const MODEL_ID: &str = "grok-tts";
const MAX_TEXT_CHARS: usize = 60_000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15 * 60);

pub(super) fn generate(
    base_url: Url,
    tokens: Arc<dyn AccessTokenSource>,
    request: TtsRequest,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let codec = match request.response_format {
            AudioFormat::Mp3 => "mp3",
            AudioFormat::Wav => "wav",
            AudioFormat::Opus | AudioFormat::Aac | AudioFormat::Flac => {
                Err(anyhow::anyhow!("xAI text-to-speech supports MP3 and WAV output in Flashmind"))?
            }
        };
        ensure_text(&request.input)?;
        let voice_id = match request.voice.trim() {
            "" => "eve",
            voice => voice,
        };
        let url = endpoint(&base_url, &["tts"])?;
        let token = tokens.access_token().await?;
        let mut response = streaming_http_client()
            .post(url)
            .bearer_auth(token.expose_secret())
            .timeout(REQUEST_TIMEOUT)
            .json(&json!({
                "text": request.input,
                "voice_id": voice_id,
                "language": "auto",
                "output_format": { "codec": codec },
            }))
            .send()
            .await
            .map_err(Error::without_url)
            .context("xAI text-to-speech request failed")?;
        let status = response.status();
        if !status.is_success() {
            Err(anyhow::anyhow!("xAI text-to-speech failed ({status})"))?;
        }
        let mut received = 0;
        while let Some(bytes) = response.chunk().await.map_err(Error::without_url)
            .context("xAI text-to-speech audio stream failed")?
        {
            received += bytes.len();
            if received > 256 * 1024 * 1024 {
                Err(anyhow::anyhow!("xAI speech exceeded 256 MiB"))?;
            }
            yield StreamEvent::AudioDelta { data: bytes.to_vec(), format: codec.into() };
        }
        if received == 0 {
            Err(anyhow::anyhow!("xAI returned empty speech audio"))?;
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

pub(super) async fn list_voices(
    client: &Client,
    base_url: &Url,
    tokens: &dyn AccessTokenSource,
) -> Option<Vec<Voice>> {
    #[derive(Deserialize)]
    struct VoiceList {
        voices: Vec<VoiceEntry>,
    }

    #[derive(Deserialize)]
    struct VoiceEntry {
        voice_id: String,
        name: String,
    }

    let url = endpoint(base_url, &["tts", "voices"]).ok()?;
    let token = tokens.access_token().await.ok()?;
    let response: VoiceList = client
        .get(url)
        .bearer_auth(token.expose_secret())
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()?;
    Some(
        response
            .voices
            .into_iter()
            .map(|voice| Voice {
                id: voice.voice_id,
                name: voice.name,
            })
            .collect(),
    )
}

fn ensure_text(text: &str) -> anyhow::Result<()> {
    ensure!(!text.trim().is_empty(), "xAI text-to-speech requires text");
    ensure!(
        text.chars().nth(MAX_TEXT_CHARS).is_none(),
        "xAI text-to-speech accepts up to {MAX_TEXT_CHARS} characters"
    );
    Ok(())
}
