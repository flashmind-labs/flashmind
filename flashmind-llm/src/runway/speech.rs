use anyhow::{Context, Result, bail, ensure};
use flashmind_types::{AudioFormat, TtsRequest, Voice};
use reqwest::Method;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use uuid::Uuid;

use super::{CATALOG_TIMEOUT, RunwayProvider};
use crate::http::add_extra_args;

pub(super) const ENDPOINT: &str = "v1/text_to_speech";

const PRESETS: &[&str] = &[
    "Maya", "Arjun", "Serene", "Bernard", "Billy", "Mark", "Clint", "Mabel", "Chad", "Leslie",
    "Eleanor", "Elias", "Elliot", "Grungle", "Brodie", "Sandra", "Kirk", "Kylie", "Lara", "Lisa",
    "Malachi", "Marlene", "Martin", "Miriam", "Monster", "Paula", "Pip", "Rusty", "Ragnar",
    "Xylar", "Maggie", "Jack", "Katie", "Noah", "James", "Rina", "Ella", "Mariah", "Frank",
    "Claudia", "Niki", "Vincent", "Kendrick", "Myrna", "Tom", "Wanda", "Benjamin", "Kiana",
    "Rachel",
];
const MAX_VOICE_PAGES: usize = 100;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VoicePage {
    data: Vec<CustomVoice>,
    next_cursor: Option<String>,
}

#[derive(Deserialize)]
struct CustomVoice {
    #[serde(flatten)]
    voice: Voice,
    status: String,
}

pub(super) fn supports(model: &str) -> bool {
    matches!(
        model,
        "eleven_multilingual_v2" | "eleven_v3" | "eleven_v4" | "eleven_v4_turbo"
    )
}

pub(super) fn build_body(request: TtsRequest, extra_args: &Map<String, Value>) -> Result<Value> {
    let model = request.model.trim();
    ensure!(
        supports(model),
        "unsupported Runway text-to-speech model '{model}'"
    );
    ensure!(
        matches!(request.response_format, AudioFormat::Mp3),
        "Runway ElevenLabs speech only supports MP3"
    );
    ensure!(
        !request.input.trim().is_empty(),
        "Runway speech text is empty"
    );
    if model == "eleven_multilingual_v2" {
        ensure!(
            request.input.encode_utf16().count() <= 1_000,
            "Runway {model} accepts at most 1000 UTF-16 code units of speech text"
        );
    }
    let limit = match model {
        "eleven_v3" => Some(5_000),
        "eleven_v4" => Some(2_500),
        _ => None,
    };
    if let Some(limit) = limit {
        ensure!(
            request.input.chars().count() <= limit,
            "Runway {model} accepts at most {limit} characters of speech text"
        );
    }

    let voice = request.voice.trim();
    let voice = if PRESETS.contains(&voice) {
        json!({"type": "runway-preset", "presetId": voice})
    } else if let Ok(id) = Uuid::parse_str(voice)
        && id.get_version_num() == 4
    {
        json!({"type": "custom", "id": id.to_string()})
    } else {
        bail!("Runway speech requires a documented preset voice or a custom voice UUID");
    };
    add_extra_args(
        json!({"model": model, "promptText": request.input, "voice": voice}),
        extra_args,
    )
}

async fn voices(provider: &RunwayProvider) -> Result<Vec<Voice>> {
    let base_url = provider.url("v1/voices")?;
    let mut voices: Vec<_> = PRESETS
        .iter()
        .map(|&name| Voice {
            id: name.into(),
            name: name.into(),
        })
        .collect();
    let mut cursor = None::<String>;
    for _ in 0..MAX_VOICE_PAGES {
        let mut url = base_url.clone();
        if let Some(cursor) = &cursor {
            url.query_pairs_mut().append_pair("cursor", cursor);
        }
        let page: VoicePage = provider
            .request(Method::GET, url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(reqwest::Error::without_url)
            .context("Runway voice listing request failed")?
            .json()
            .await
            .map_err(reqwest::Error::without_url)
            .context("invalid Runway voice list")?;
        voices.extend(
            page.data
                .into_iter()
                .filter(|entry| entry.status == "READY")
                .map(|entry| entry.voice),
        );
        let Some(next) = page.next_cursor.filter(|cursor| !cursor.is_empty()) else {
            return Ok(voices);
        };
        ensure!(
            cursor.as_ref() != Some(&next),
            "Runway voice listing returned a repeated cursor"
        );
        cursor = Some(next);
    }
    bail!("Runway voice listing exceeded {MAX_VOICE_PAGES} pages")
}

pub(super) async fn list(provider: &RunwayProvider, model: &str) -> Option<Vec<Voice>> {
    if !model.is_empty() && !supports(model.trim()) {
        return None;
    }
    tokio::time::timeout(CATALOG_TIMEOUT, voices(provider))
        .await
        .context("Runway voice listing timed out")
        .and_then(|result| result)
        .inspect_err(|error| tracing::warn!(%error, "Could not list Runway voices"))
        .ok()
}
