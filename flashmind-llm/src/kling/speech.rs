use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use async_stream::try_stream;
use flashmind_types::{
    AudioFormat, CompletionStream, FinishReason, ModelCategory, ModelInfo, StreamEvent, TtsRequest,
    Voice,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::{Envelope, KlingProvider, authorized};
use crate::fal_media::media_model;
use crate::http::add_extra_args;
use crate::media_download::endpoint;

pub(super) const MODEL_ID: &str = "kling-tts";

const MAX_AUDIO_BYTES: usize = 32 * 1024 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

// Kling's TTS Voice Guide, linked from https://kling.ai/document-api/api/audio/tts.
// Voices available in both languages default to English. Set voice_language to select Chinese.
const VOICES: &[(&str, &str, &str)] = &[
    ("oversea_male1", "Anchor", "en"),
    ("genshin_vindi2", "Sunny", "en"),
    ("zhinen_xuesheng", "Sage", "en"),
    ("AOT", "Ace", "en"),
    ("ai_shatang", "Blossom", "en"),
    ("genshin_klee2", "Peppy", "en"),
    ("genshin_kirara", "Dove", "en"),
    ("ai_kaiya", "Shine", "en"),
    ("ai_chenjiahao_712", "Lyric", "en"),
    ("girlfriend_4_speech02", "Melody", "en"),
    ("chat1_female_new-3", "Tender", "en"),
    ("chat_0407_5-1", "Siren", "en"),
    ("cartoon-boy-07", "Zippy", "en"),
    ("uk_boy1", "Bud", "en"),
    ("cartoon-girl-01", "Sprite", "en"),
    ("PeppaPig_platform", "Candy", "en"),
    ("ai_huangzhong_712", "Beacon", "en"),
    ("ai_huangyaoshi_712", "Rock", "en"),
    ("ai_laoguowang_712", "Titan", "en"),
    ("chengshu_jiejie", "Grace", "en"),
    ("you_pingjing", "Helen", "en"),
    ("calm_story1", "Lore", "en"),
    ("uk_man2", "Crag", "en"),
    ("laopopo_speech02", "Prattle", "en"),
    ("heainainai_speech02", "Hearth", "en"),
    ("reader_en_m-v1", "The Reader", "en"),
    ("commercial_lady_en_f-v1", "Commercial Lady", "en"),
    ("tiyuxi_xuedi", "运动少年", "zh"),
    ("tiexin_nanyou", "幽默小哥", "zh"),
    ("girlfriend_1_speech02", "甜美邻家", "zh"),
    ("girlfriend_2_speech02", "职场女青", "zh"),
    ("zhuxi_speech02", "慈祥爷爷", "zh"),
    ("uk_oldman3", "唠叨爷爷", "zh"),
    ("dongbeilaotie_speech02", "东北老铁", "zh"),
    ("chongqingxiaohuo_speech02", "重庆小伙", "zh"),
    ("chuanmeizi_speech02", "四川妹子", "zh"),
    ("chaoshandashu_speech02", "潮汕大叔", "zh"),
    ("ai_taiwan_man2_speech02", "台湾男生", "zh"),
    ("xianzhanggui_speech02", "西安掌柜", "zh"),
    ("tianjinjiejie_speech02", "天津姐姐", "zh"),
    ("diyinnansang_DB_CN_M_04-v2", "新闻播报男", "zh"),
    ("yizhipiannan-v1", "译制片男", "zh"),
    ("guanxiaofang-v2", "元气少女", "zh"),
    ("tianmeixuemei-v1", "撒娇女友", "zh"),
    ("daopianyansang-v1", "刀片烟嗓", "zh"),
    ("mengwa-v1", "乖巧正太", "zh"),
];

#[derive(Deserialize)]
struct SpeechTask {
    task_status: String,
    task_result: Option<SpeechResult>,
}

#[derive(Deserialize)]
struct SpeechResult {
    audios: Vec<SpeechAudio>,
}

#[derive(Deserialize)]
struct SpeechAudio {
    url: String,
}

pub(super) fn model() -> ModelInfo {
    let mut model = media_model(
        MODEL_ID.into(),
        Some("Kling Text to Speech".into()),
        vec![ModelCategory::Tts],
    );
    model.capabilities.audio_output = true;
    model
}

pub(super) fn list_voices(model: &str) -> Option<Vec<Voice>> {
    matches!(model, "" | MODEL_ID).then(|| {
        VOICES
            .iter()
            .map(|&(id, name, language)| Voice {
                id: id.into(),
                name: format!("{name} ({language})"),
            })
            .collect()
    })
}

pub(super) fn generate(provider: &KlingProvider, request: TtsRequest) -> CompletionStream {
    let body = request_body(request, &provider.extra);
    let client = provider.client.clone();
    let key = provider.key.clone();
    let base_url = provider.base_url.clone();

    Box::pin(try_stream! {
        let body = body?;
        let url = endpoint(&base_url, &["v1", "audio", "tts"])?;
        let response = authorized(client.post(url), &key)
            .timeout(REQUEST_TIMEOUT)
            .json(&body)
            .send()
            .await
            .map_err(reqwest::Error::without_url)
            .context("Kling speech request failed")?;
        let status = response.status();
        let reply: Envelope<SpeechTask> = response
            .json()
            .await
            .map_err(reqwest::Error::without_url)
            .with_context(|| format!("invalid Kling speech response (HTTP {status})"))?;
        if !status.is_success() || reply.code != 0 {
            Err(anyhow::anyhow!(
                "Kling speech request failed (HTTP {status}, code {})",
                reply.code
            ))?;
        }
        let task = reply.data.context("Kling speech response missing task data")?;
        let url = task.audio_url(&base_url)?;
        let mut response = client.get(url)
            .timeout(REQUEST_TIMEOUT)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(reqwest::Error::without_url)
            .context("Kling speech download failed")?;

        let mut audio_bytes = 0;
        while let Some(chunk) = response.chunk().await.map_err(reqwest::Error::without_url)? {
            audio_bytes += chunk.len();
            if audio_bytes > MAX_AUDIO_BYTES {
                Err(anyhow::anyhow!("Kling speech download exceeds 32 MiB"))?;
            }
            yield StreamEvent::AudioDelta { data: chunk.to_vec(), format: "mp3".into() };
        }
        if audio_bytes == 0 {
            Err(anyhow::anyhow!("Kling speech download is empty"))?;
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

impl SpeechTask {
    fn audio_url(self, base_url: &Url) -> Result<Url> {
        match self.task_status.as_str() {
            "succeed" => {}
            "failed" => bail!("Kling speech task failed"),
            "submitted" | "processing" => {
                bail!("Kling speech did not finish in the submit response")
            }
            _ => bail!("Kling speech returned an unknown task status"),
        }
        let result = self
            .task_result
            .context("Kling speech response missing task result")?;
        let [audio] = result.audios.as_slice() else {
            bail!("Kling speech must return one audio file");
        };
        let url = Url::parse(&audio.url)
            .map_err(|_| anyhow::anyhow!("invalid Kling speech download URL"))?;
        ensure!(
            url.scheme() == "https" || url.origin() == base_url.origin(),
            "Kling speech download URL must use HTTPS"
        );
        Ok(url)
    }
}

fn request_body(request: TtsRequest, extra: &Map<String, Value>) -> Result<Value> {
    ensure!(
        request.model == MODEL_ID,
        "Kling speech model must be {MODEL_ID}"
    );
    ensure!(
        matches!(request.response_format, AudioFormat::Mp3),
        "Kling speech only supports MP3"
    );
    ensure!(
        !request.input.trim().is_empty() && request.input.chars().take(1001).count() <= 1000,
        "Kling speech requires 1 to 1000 characters"
    );
    ensure!(
        !request.voice.trim().is_empty(),
        "Kling speech requires a voice ID"
    );
    let mut body = add_extra_args(
        json!({"text": request.input, "voice_id": request.voice}),
        extra,
    )?;
    if let Some(language) = body.get("voice_language") {
        ensure!(
            matches!(language.as_str(), Some("en" | "zh")),
            "Kling speech voice_language must be en or zh"
        );
    } else {
        let language = VOICES
            .iter()
            .find(|&&(id, _, _)| id == request.voice)
            .map_or("zh", |&(_, _, language)| language);
        body["voice_language"] = json!(language);
    }
    if let Some(speed) = body.get("voice_speed") {
        ensure!(
            speed
                .as_f64()
                .is_some_and(|speed| (0.8..=2.0).contains(&speed)),
            "Kling speech voice_speed must be between 0.8 and 2.0"
        );
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{last_error, run};
    use flashmind_types::LlmProvider;

    fn request() -> TtsRequest {
        TtsRequest {
            model: MODEL_ID.into(),
            input: "Good morning.".into(),
            voice: "oversea_male1".into(),
            response_format: AudioFormat::Mp3,
        }
    }

    #[tokio::test]
    async fn downloads_speech_without_forwarding_api_key() {
        let reply = json!({
            "code": 0,
            "data": {
                "task_id": "example-task",
                "task_status": "succeed",
                "task_result": {"audios": [{"url": "{base}/speech.mp3?signature=example"}]}
            }
        });
        let (events, requests) = run(
            |base| {
                KlingProvider::new("example-key", Some(base), Map::new())
                    .unwrap()
                    .text_to_speech(request())
            },
            vec![
                (200, "application/json", reply.to_string()),
                (200, "audio/mpeg", "example audio".into()),
            ],
        )
        .await;

        assert_eq!(requests[0].line, "POST /v1/audio/tts HTTP/1.1");
        assert_eq!(
            requests[0].body,
            json!({"text": "Good morning.", "voice_id": "oversea_male1", "voice_language": "en"})
        );
        assert!(
            requests[0]
                .headers
                .contains("authorization: bearer example-key")
        );
        assert_eq!(
            requests[1].line,
            "GET /speech.mp3?signature=example HTTP/1.1"
        );
        assert!(!requests[1].headers.contains("authorization:"));
        let mut audio = Vec::new();
        let mut events = events.into_iter();
        assert!(matches!(
            events.next_back(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));
        for event in events {
            let StreamEvent::AudioDelta { data, format } = event.unwrap() else {
                panic!("expected audio");
            };
            assert_eq!(format, "mp3");
            audio.extend(data);
        }
        assert_eq!(audio, b"example audio");
    }

    #[tokio::test]
    async fn rejects_invalid_requests_without_contacting_kling() {
        for (request, message) in [
            (
                TtsRequest {
                    response_format: AudioFormat::Wav,
                    ..request()
                },
                "MP3",
            ),
            (
                TtsRequest {
                    input: "声".repeat(1001),
                    ..request()
                },
                "1000 characters",
            ),
            (
                TtsRequest {
                    model: "kling-4.0".into(),
                    ..request()
                },
                "kling-tts",
            ),
        ] {
            let (events, requests) = run(
                |base| {
                    KlingProvider::new("example-key", Some(base), Map::new())
                        .unwrap()
                        .text_to_speech(request)
                },
                Vec::<(u16, String)>::new(),
            )
            .await;
            assert!(requests.is_empty());
            assert!(last_error(&events).contains(message));
        }
    }

    #[tokio::test]
    async fn reports_non_success_without_guessing_a_poll_route() {
        for (reply, message) in [
            (
                json!({"code": 1201, "message": "invalid parameter"}),
                "1201",
            ),
            (
                json!({"code": 0, "data": {"task_status": "failed"}}),
                "task failed",
            ),
            (
                json!({"code": 0, "data": {"task_status": "processing"}}),
                "did not finish",
            ),
        ] {
            let (events, _) = run(
                |base| {
                    KlingProvider::new("example-key", Some(base), Map::new())
                        .unwrap()
                        .text_to_speech(request())
                },
                vec![(200, "application/json", reply.to_string())],
            )
            .await;
            assert!(last_error(&events).contains(message));
        }
    }

    #[tokio::test]
    async fn lists_tts_voices_and_selects_their_default_language() {
        let provider = KlingProvider::new("example-key", None, Map::new()).unwrap();
        let voices = provider.list_voices(MODEL_ID).await.unwrap();
        assert_eq!(voices[0].id, "oversea_male1");
        assert!(provider.list_voices("kling-4.0").await.is_none());
        let chinese = voices
            .iter()
            .find(|voice| voice.id == "tiexin_nanyou")
            .unwrap();
        let body = request_body(
            TtsRequest {
                voice: chinese.id.clone(),
                ..request()
            },
            &Map::new(),
        )
        .unwrap();
        assert_eq!(body["voice_language"], "zh");
    }
}
