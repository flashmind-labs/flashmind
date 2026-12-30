use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use flashmind_types::SttRequest;
use reqwest::RequestBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::OpenRouterProvider;

/// Timing detail requested from a transcription provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, strum::EnumString)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum TimestampGranularity {
    /// Start and end times for transcript segments.
    Segment,
    /// Start and end times for individual words.
    Word,
}

/// Structured output and provider-specific controls for OpenRouter transcription.
#[derive(Debug, Clone, Default)]
pub struct TranscriptionOptions {
    /// Request `verbose_json`, including metadata the provider supports.
    pub verbose_json: bool,
    /// Timing detail to request. Nonempty values also enable `verbose_json`.
    pub timestamp_granularities: Vec<TimestampGranularity>,
    /// Provider parameters keyed by endpoint slug, forwarded as `provider.options`.
    /// For example: `{"azure":{"diarization":{"enabled":true}}}`.
    pub provider_options: Map<String, Value>,
}

/// A complete transcription, preserving all fields returned by the provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionResponse {
    /// The complete transcript.
    pub text: String,
    /// Remaining response fields, including segments, words, speakers and usage.
    #[serde(flatten)]
    pub metadata: Map<String, Value>,
}

impl OpenRouterProvider {
    /// Transcribe audio without dropping timing, speaker or provider metadata.
    ///
    /// Diarization is enabled using the serving provider's own parameters in
    /// `options.provider_options`. Unsupported structured output returns an error.
    pub async fn transcribe_detailed(
        &self,
        request: SttRequest,
        options: TranscriptionOptions,
    ) -> Result<TranscriptionResponse> {
        let req = super::attribute(
            self.client
                .post(self.audio_url("transcriptions"))
                .bearer_auth(&self.api_key),
            &self.app_name,
        );
        transcribe(req, request, options).await
    }
}

async fn transcribe(
    req: RequestBuilder,
    request: SttRequest,
    options: TranscriptionOptions,
) -> Result<TranscriptionResponse> {
    let format = request
        .media_type
        .strip_prefix("audio/")
        .filter(|format| !format.is_empty())
        .context("transcription requires an audio MIME type")?;
    let mut body = json!({
        "model": request.model,
        "input_audio": {
            "data": STANDARD.encode(&request.audio),
            "format": format,
        },
        "response_format": if options.verbose_json || !options.timestamp_granularities.is_empty() {
            "verbose_json"
        } else {
            "json"
        },
    });
    if let Some(language) = request.language {
        body["language"] = language.into();
    }
    if !options.timestamp_granularities.is_empty() {
        body["timestamp_granularities"] = json!(options.timestamp_granularities);
    }
    if !options.provider_options.is_empty() {
        body["provider"] = json!({ "options": options.provider_options });
    }

    // Transcription is billed per request, so do not retry a failed upload.
    let response = req.json(&body).send().await.context("STT request failed")?;
    if !response.status().is_success() {
        let status = response.status();
        let message = response.text().await.context("cannot read STT API error")?;
        bail!("STT API error ({status}): {message}");
    }
    response.json().await.context("cannot parse STT response")
}

#[cfg(test)]
mod tests {
    use crate::http::http_client_builder;
    use crate::test_server::serve_one;

    use super::*;

    const TRANSCRIPT: &str = r#"{
        "text":"Hello. Hi.",
        "language":"en",
        "duration":2.5,
        "segments":[
            {"start":0.0,"end":1.0,"text":"Hello.","speaker":0},
            {"start":1.5,"end":2.5,"text":"Hi.","speaker":1}
        ],
        "words":[{"word":"Hello.","start":0.0,"end":1.0,"speaker":0,"confidence":0.99}],
        "usage":{"seconds":2.5,"cost":0.0001},
        "provider_extension":{"tags":["example"]}
    }"#;

    fn request() -> SttRequest {
        SttRequest {
            model: "example/transcribe".into(),
            audio: b"example audio".to_vec(),
            media_type: "audio/mp3".into(),
            language: Some("en".into()),
        }
    }

    #[tokio::test]
    async fn forwards_options_and_preserves_the_complete_response() {
        let server = serve_one(200, "application/json", TRANSCRIPT.into()).await;
        let client = http_client_builder().no_proxy().build().unwrap();
        let options = TranscriptionOptions {
            timestamp_granularities: vec![
                TimestampGranularity::Segment,
                TimestampGranularity::Word,
            ],
            provider_options: serde_json::from_value(json!({
                "azure": {"diarization": {"enabled": true}}
            }))
            .unwrap(),
            ..Default::default()
        };
        let response = transcribe(client.post(&server.url), request(), options)
            .await
            .unwrap();
        assert_eq!(
            server.request().await.body,
            json!({
                "model": "example/transcribe",
                "input_audio": {"data": STANDARD.encode(b"example audio"), "format":"mp3"},
                "language": "en",
                "response_format": "verbose_json",
                "timestamp_granularities": ["segment", "word"],
                "provider": {"options": {"azure": {"diarization": {"enabled": true}}}},
            })
        );
        assert_eq!(response.text, "Hello. Hi.");
        assert_eq!(
            serde_json::to_value(response).unwrap(),
            serde_json::from_str::<Value>(TRANSCRIPT).unwrap()
        );
    }

    #[tokio::test]
    async fn reports_provider_errors_without_falling_back_to_plain_text() {
        let server = serve_one(400, "text/plain", "verbose_json unsupported".into()).await;
        let client = http_client_builder().no_proxy().build().unwrap();
        let options = TranscriptionOptions {
            verbose_json: true,
            ..Default::default()
        };
        let error = transcribe(client.post(&server.url), request(), options)
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(
            server.request().await.body["response_format"],
            "verbose_json"
        );
        assert!(error.contains("400 Bad Request"), "{error}");
        assert!(error.contains("verbose_json unsupported"), "{error}");
    }
}
