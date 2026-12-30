//! Hosted Magpie speech API: <https://build.nvidia.com/nvidia/magpie-tts-multilingual/api>.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use anyhow::{Context, ensure};
use flashmind_types::{
    AudioFormat, CompletionStream, FinishReason, LlmError, StreamEvent, TtsRequest, Voice,
};
use ratelimit::Ratelimiter;
use reqwest::{RequestBuilder, Response, StatusCode, multipart::Form};
use serde::Deserialize;
use url::Url;

use crate::http::wait_for_rate_limit;

pub(crate) const MODEL: &str = "nvidia/magpie-tts-multilingual";
const HOSTED_URL: &str =
    "https://877104f7-e885-42b9-8de8-f6e4c6303969.invocation.api.nvcf.nvidia.com";

pub(crate) fn url(base: &Url, endpoint: &str) -> Url {
    if super::is_hosted(base) {
        super::endpoint_url(
            &Url::parse(HOSTED_URL).expect("static NVIDIA speech URL is valid"),
            endpoint,
        )
    } else {
        super::endpoint_url(base, endpoint)
    }
}

pub(crate) fn synthesize(
    builder: RequestBuilder,
    request: TtsRequest,
    rate_limiter: Option<Arc<Ratelimiter>>,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let data = synthesize_request(builder, request, rate_limiter).await?;
        yield StreamEvent::AudioDelta { data, format: "wav".into() };
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

pub(crate) async fn list_voices(builder: RequestBuilder) -> Option<Vec<Voice>> {
    #[derive(Deserialize)]
    struct VoiceGroup {
        voices: Vec<String>,
    }

    let response = builder.send().await.ok()?;
    let body = read_response(response, 1024 * 1024).await.ok()?;
    let groups: HashMap<String, VoiceGroup> = serde_json::from_slice(&body).ok()?;
    let ids: BTreeSet<_> = groups
        .into_values()
        .flat_map(|group| group.voices)
        .collect();
    Some(
        ids.into_iter()
            .map(|id| Voice {
                name: id.clone(),
                id,
            })
            .collect(),
    )
}

async fn synthesize_request(
    builder: RequestBuilder,
    request: TtsRequest,
    rate_limiter: Option<Arc<Ratelimiter>>,
) -> anyhow::Result<Vec<u8>> {
    ensure!(request.model == MODEL, "NVIDIA speech supports {MODEL}");
    ensure!(
        matches!(request.response_format, AudioFormat::Wav),
        "NVIDIA speech requires WAV output"
    );
    ensure!(
        !request.input.trim().is_empty(),
        "NVIDIA speech requires text"
    );
    let language = request
        .voice
        .split_once('.')
        .and_then(|(_, suffix)| suffix.split_once('.'))
        .filter(|(_, speaker)| !speaker.is_empty())
        .and_then(|(locale, _)| locale.split_once('-'))
        .filter(|(language, region)| {
            language.len() == 2
                && region.len() == 2
                && language
                    .bytes()
                    .chain(region.bytes())
                    .all(|byte| byte.is_ascii_alphabetic())
        })
        .map(|(language, region)| {
            format!(
                "{}-{}",
                language.to_ascii_lowercase(),
                region.to_ascii_uppercase()
            )
        })
        .context("NVIDIA speech requires a voice ID such as Magpie-Multilingual.EN-US.Aria")?;
    let form = Form::new()
        .text("text", request.input)
        .text("language", language)
        .text("voice", request.voice)
        .text("encoding", "LINEAR_PCM");
    if let Some(limiter) = rate_limiter {
        wait_for_rate_limit(&limiter).await;
    }
    let response = builder
        .multipart(form)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .context("NVIDIA speech request failed")?;
    let data = read_response(response, 32 * 1024 * 1024).await?;
    ensure!(
        data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WAVE"),
        "NVIDIA speech response did not contain WAV audio"
    );
    Ok(data)
}

async fn read_response(mut response: Response, max_bytes: usize) -> anyhow::Result<Vec<u8>> {
    let status = response.status();
    if status != StatusCode::OK {
        return Err(LlmError::classify(format!("NVIDIA speech API error {status}")).into());
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(reqwest::Error::without_url)
        .context("cannot read NVIDIA speech response")?
    {
        ensure!(
            chunk.len() <= max_bytes.saturating_sub(body.len()),
            "NVIDIA speech response exceeds {max_bytes} bytes"
        );
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}
