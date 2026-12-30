//! MiniMax chat, speech, image generation, image editing, and Hailuo video generation.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use flashmind_types::llm::ImageModelCapabilities;
use flashmind_types::{
    AudioFormat, CompletionRequest, CompletionStream, FinishReason, FrameImage, ImageEditRequest,
    ImageGenRequest, ModelCapabilities, ModelCategory, ModelInfo, ModelPricing, ReasoningLevel,
    Role, StreamEvent, TtsRequest, VideoGenRequest, Voice,
};
use futures_util::StreamExt;
use ratelimit::Ratelimiter;
use reqwest::{Client, Method};
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep, timeout_at};
use url::Url;

use crate::http::{add_extra_args, http_client, http_client_builder, wait_for_rate_limit};
use crate::openai_compat::endpoint_url;
use crate::video_progress::JobProgress;

pub(crate) const DEFAULT_URL: &str = "https://api.minimax.io/v1";
pub(crate) const POLL_INTERVAL: Duration = Duration::from_secs(5);
const JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_VIDEO_BYTES: usize = 512 * 1024 * 1024;

pub(crate) struct MiniMaxModelDefaults {
    pub context_length: u32,
    pub capabilities: ModelCapabilities,
}

pub(crate) fn is_minimax_host(host: Option<&str>) -> bool {
    matches!(
        host,
        Some("api.minimax.io" | "api-us.minimax.io" | "api.minimax.cn" | "api.minimaxi.com")
    )
}

pub fn is_us_payg_host(url: &Url) -> bool {
    url.host_str() == Some("api-us.minimax.io")
}

pub(crate) fn model_defaults(id: &str) -> Option<MiniMaxModelDefaults> {
    let bare = id.rsplit('/').next().unwrap_or(id).to_ascii_lowercase();
    if bare.starts_with("minimax-m4") || bare.starts_with("minimax-m3") {
        Some(MiniMaxModelDefaults {
            context_length: 1_000_000,
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: true,
                documents: true,
                reasoning: true,
                ..Default::default()
            },
        })
    } else if bare.starts_with("minimax-m2") {
        Some(MiniMaxModelDefaults {
            context_length: 204_800,
            capabilities: ModelCapabilities {
                tool_calling: true,
                reasoning: true,
                ..Default::default()
            },
        })
    } else if bare.starts_with("minimax-m1") {
        Some(MiniMaxModelDefaults {
            context_length: 1_000_000,
            capabilities: ModelCapabilities {
                tool_calling: true,
                reasoning: true,
                ..Default::default()
            },
        })
    } else if bare == "minimax-text-01" {
        Some(MiniMaxModelDefaults {
            context_length: 1_000_000,
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: true,
                documents: true,
                reasoning: true,
                ..Default::default()
            },
        })
    } else if bare.starts_with("deepseek") {
        Some(MiniMaxModelDefaults {
            context_length: 128_000,
            capabilities: ModelCapabilities {
                tool_calling: true,
                reasoning: true,
                ..Default::default()
            },
        })
    } else {
        None
    }
}

/// Merge documented MiniMax image and Hailuo video models into a catalog.
pub(crate) fn merge_media_models(models: &mut Vec<ModelInfo>) {
    let known = [
        media_model_info(
            "MiniMax-H3-Image",
            &[
                ModelCategory::ImageGeneration,
                ModelCategory::ImageEditing,
                ModelCategory::StyleReference,
            ],
            ImageModelCapabilities {
                editing: true,
                style_references: Some(true),
                max_edit_images: Some(16),
                ..Default::default()
            },
        ),
        media_model_info(
            "MiniMax-H3-Image-Highspeed",
            &[
                ModelCategory::ImageGeneration,
                ModelCategory::ImageEditing,
                ModelCategory::StyleReference,
            ],
            ImageModelCapabilities {
                editing: true,
                style_references: Some(true),
                max_edit_images: Some(16),
                ..Default::default()
            },
        ),
        media_model_info(
            "image-01",
            &[
                ModelCategory::ImageGeneration,
                ModelCategory::StyleReference,
            ],
            ImageModelCapabilities {
                editing: false,
                style_references: Some(true),
                max_edit_images: None,
                ..Default::default()
            },
        ),
        media_model_info(
            "image-01-live",
            &[
                ModelCategory::ImageGeneration,
                ModelCategory::StyleReference,
            ],
            ImageModelCapabilities {
                editing: false,
                style_references: Some(true),
                max_edit_images: None,
                ..Default::default()
            },
        ),
        media_model_info(
            "MiniMax-H3",
            &[ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
            ImageModelCapabilities::default(),
        ),
        media_model_info(
            "MiniMax-Hailuo-2.3",
            &[ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
            ImageModelCapabilities::default(),
        ),
        media_model_info(
            "MiniMax-Hailuo-2.3-Fast",
            &[ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
            ImageModelCapabilities::default(),
        ),
        media_model_info(
            "MiniMax-Hailuo-02",
            &[ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
            ImageModelCapabilities::default(),
        ),
        media_model_info(
            "S2V-01",
            &[ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
            ImageModelCapabilities::default(),
        ),
    ];

    let speech = ["speech-2.8-hd", "speech-2.8-turbo"]
        .map(|id| media_model_info(id, &[ModelCategory::Tts], ImageModelCapabilities::default()));
    for media in known.into_iter().chain(speech) {
        if let Some(existing) = models
            .iter_mut()
            .find(|existing| existing.id.eq_ignore_ascii_case(&media.id))
        {
            for &category in &media.categories {
                if !existing.categories.contains(&category) {
                    existing.categories.push(category);
                }
            }
            existing.capabilities.image_generation |= media.capabilities.image_generation;
            existing.capabilities.video_generation |= media.capabilities.video_generation;
            existing.capabilities.audio_output |= media.capabilities.audio_output;
            existing.image.editing |= media.image.editing;
            existing.image.style_references = media
                .image
                .style_references
                .or(existing.image.style_references);
            existing.image.max_edit_images = media
                .image
                .max_edit_images
                .or(existing.image.max_edit_images);
        } else {
            models.push(media);
        }
    }
}

pub(crate) fn text_to_speech(
    builder: reqwest::RequestBuilder,
    request: TtsRequest,
    extra: Map<String, Value>,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let format = match request.response_format {
            AudioFormat::Mp3 => "mp3",
            AudioFormat::Wav => "wav",
            AudioFormat::Flac => "flac",
            _ => Err(anyhow::anyhow!("MiniMax speech supports MP3, WAV, and FLAC"))?,
        };
        let mut body = add_extra_args(json!({
            "model": request.model,
            "text": request.input,
            "voice_setting": {"voice_id": request.voice},
            "audio_setting": {"format": format},
        }), &extra)?;
        body["stream"] = json!(false);
        body["output_format"] = json!("hex");

        let mut response = builder.json(&body).send().await?.error_for_status()?;
        let mut bytes = Vec::new();
        const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
        while let Some(chunk) = response.chunk().await? {
            if chunk.len() > MAX_RESPONSE_BYTES - bytes.len() {
                Err(anyhow::anyhow!("MiniMax speech response is too large"))?;
            }
            bytes.extend_from_slice(&chunk);
        }
        let payload: Value = serde_json::from_slice(&bytes)?;
        check_base_resp(&payload, "MiniMax speech failed")?;
        let audio = payload.pointer("/data/audio")
            .and_then(Value::as_str)
            .filter(|audio| !audio.is_empty() && audio.len().is_multiple_of(2))
            .context("MiniMax speech returned invalid audio")?;
        let data = audio.as_bytes().as_chunks::<2>().0.iter().map(|pair| {
            let high = char::from(pair[0]).to_digit(16)?;
            let low = char::from(pair[1]).to_digit(16)?;
            Some((high * 16 + low) as u8)
        }).collect::<Option<Vec<_>>>().context("MiniMax speech returned invalid hex audio")?;
        yield StreamEvent::AudioDelta { data, format: format.into() };
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

pub(crate) async fn list_voices(builder: reqwest::RequestBuilder) -> Option<Vec<Voice>> {
    #[derive(Deserialize)]
    struct SystemVoice {
        voice_id: String,
        voice_name: String,
    }

    let response = builder
        .json(&json!({"voice_type": "system"}))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let mut payload: Value = response.json().await.ok()?;
    check_base_resp(&payload, "MiniMax voice listing failed").ok()?;
    let voices: Vec<SystemVoice> = serde_json::from_value(payload["system_voice"].take()).ok()?;
    Some(
        voices
            .into_iter()
            .map(|voice| Voice {
                id: voice.voice_id,
                name: voice.voice_name,
            })
            .collect(),
    )
}

pub(crate) fn prepare_body(fields: &mut Map<String, Value>, request: &CompletionRequest) {
    let raw_model = request.model.capability_name();
    let bare = raw_model
        .rsplit('/')
        .next()
        .unwrap_or(raw_model)
        .to_ascii_lowercase();
    let enabled = request.reasoning.is_on();
    let tunable = bare.starts_with("minimax-m4") || bare.starts_with("minimax-m3.1");

    if tunable {
        if enabled {
            let effort = match request.reasoning {
                ReasoningLevel::Off => unreachable!("checked by is_on"),
                ReasoningLevel::Minimal | ReasoningLevel::Low => "low",
                ReasoningLevel::Medium => "medium",
                ReasoningLevel::High => "high",
                ReasoningLevel::XHigh => "xhigh",
                ReasoningLevel::Max => "max",
            };
            fields.insert("reasoning_effort".into(), json!(effort));
            // MiniMax fixes temperature at 1 when thinking is active on M3.1 and M4.
            fields.remove("temperature");
        }
    } else if bare.starts_with("minimax-m2") {
        // Split <think> blocks out of content into reasoning_details.
        fields.insert("reasoning_split".into(), json!(true));
    } else if bare.starts_with("deepseek") {
        fields.insert(
            "thinking".into(),
            json!({"type": if enabled { "enabled" } else { "disabled" }}),
        );
        if enabled {
            fields.remove("temperature");
        }
    }

    // MiniMax rejects temperature <= 0 or > 1 with HTTP 400.
    if fields.contains_key("temperature")
        && let Some(temp) = request.sampling.temperature
    {
        if temp <= Decimal::ZERO {
            fields.insert("temperature".into(), json!(0.01));
        } else if temp > Decimal::ONE {
            fields.insert("temperature".into(), json!(1.0));
        }
    }

    let Some(messages) = fields.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for (message, source) in messages.iter_mut().zip(&request.messages) {
        if source.role != Role::Assistant {
            continue;
        }
        let native_blocks: Vec<Value> = source
            .reasoning_details
            .iter()
            .filter(|block| block.get("type").and_then(Value::as_str) != Some("chat.reasoning"))
            .cloned()
            .map(Value::Object)
            .collect();
        let has_native_blocks = !native_blocks.is_empty();
        if has_native_blocks {
            message["reasoning_details"] = Value::Array(native_blocks);
        }
        if let Some(reasoning) = source.reasoning.as_ref().filter(|text| !text.is_empty()) {
            message["reasoning_content"] = json!(reasoning);
        } else if enabled
            && !has_native_blocks
            && source
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty())
        {
            message["reasoning_content"] = json!("");
        }
    }
}

pub(crate) fn generate_image(
    client: Client,
    base_url: Url,
    api_key: Option<String>,
    request: ImageGenRequest,
    limiter: Option<Arc<Ratelimiter>>,
    extra: Map<String, Value>,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let (url, body) = build_image_gen_request(&base_url, &request, &extra)?;
        if let Some(limiter) = &limiter {
            wait_for_rate_limit(limiter).await;
        }
        let mut req = client.request(Method::POST, url.as_str()).json(&body);
        if let Some(ref key) = api_key {
            req = req.bearer_auth(key);
        }
        let response = req.send().await.context("MiniMax image request failed")?;
        let status = response.status();
        let bytes = response.bytes().await.context("cannot read MiniMax image response")?;
        if !status.is_success() {
            Err(anyhow::anyhow!(
                "MiniMax image generation failed ({status}): {}",
                String::from_utf8_lossy(&bytes)
            ))?;
        }
        let payload: Value = serde_json::from_slice(&bytes).context("invalid MiniMax image response")?;
        check_base_resp(&payload, "MiniMax image generation failed")?;
        let images = extract_images(&base_url, &payload).await?;
        for (media_type, data) in images {
            yield StreamEvent::FileAttachment {
                filename: String::new(),
                media_type,
                data,
            };
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

pub(crate) fn edit_image(
    client: Client,
    base_url: Url,
    api_key: Option<String>,
    request: ImageEditRequest,
    limiter: Option<Arc<Ratelimiter>>,
    extra: Map<String, Value>,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        if request.markup.is_some() {
            Err(anyhow::anyhow!("MiniMax image editing does not support markup overlays"))?;
        }
        if !request.image_edit_details.is_empty() {
            Err(anyhow::anyhow!("MiniMax image editing does not support image_edit_details"))?;
        }
        let (url, body) = build_image_edit_request(&base_url, &request, &extra)?;
        if let Some(limiter) = &limiter {
            wait_for_rate_limit(limiter).await;
        }
        let mut req = client.request(Method::POST, url.as_str()).json(&body);
        if let Some(ref key) = api_key {
            req = req.bearer_auth(key);
        }
        let response = req.send().await.context("MiniMax image edit request failed")?;
        let status = response.status();
        let bytes = response.bytes().await.context("cannot read MiniMax image edit response")?;
        if !status.is_success() {
            Err(anyhow::anyhow!(
                "MiniMax image edit failed ({status}): {}",
                String::from_utf8_lossy(&bytes)
            ))?;
        }
        let payload: Value = serde_json::from_slice(&bytes).context("invalid MiniMax image edit response")?;
        check_base_resp(&payload, "MiniMax image edit failed")?;
        let images = extract_images(&base_url, &payload).await?;
        for (media_type, data) in images {
            yield StreamEvent::FileAttachment {
                filename: String::new(),
                media_type,
                data,
            };
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

pub(crate) fn generate_video(
    client: Client,
    base_url: Url,
    api_key: Option<String>,
    request: VideoGenRequest,
    extra: Map<String, Value>,
    poll_interval: Duration,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let is_v2 = is_v2_video_model(&request.model);
        let (create_url, body) = if is_v2 {
            (
                api_root_url(&base_url, "v2/video_generation"),
                build_v2_video_body(request, &extra)?,
            )
        } else {
            (
                api_root_url(&base_url, "v1/video_generation"),
                build_v1_video_body(request, &extra)?,
            )
        };

        let response = authed_request(&client, Method::POST, &create_url, api_key.as_deref())
            .json(&body)
            .send()
            .await
            .context("MiniMax video request failed")?;
        let status = response.status();
        let bytes = response.bytes().await.context("cannot read MiniMax video response")?;
        if !status.is_success() {
            Err(anyhow::anyhow!(
                "MiniMax video request failed ({status}): {}",
                String::from_utf8_lossy(&bytes)
            ))?;
        }
        let created: Value = serde_json::from_slice(&bytes).context("invalid MiniMax video response")?;
        check_base_resp(&created, "MiniMax video request failed")?;
        let task_id = extract_task_id(&created)
            .context("MiniMax video response did not include a task_id")?;
        yield StreamEvent::ContentDelta(format!("MiniMax video job: {task_id}\n"));

        let deadline = Instant::now() + JOB_TIMEOUT;
        let mut tracker = JobProgress::new();
        loop {
            timeout_at(deadline, sleep(poll_interval))
                .await
                .context("MiniMax video polling timed out")?;

            let query_url = if is_v2 {
                let mut url = api_root_url(&base_url, "v2/query/video_generation");
                url.path_segments_mut()
                    .map_err(|_| anyhow::anyhow!("invalid MiniMax video query URL"))?
                    .push(&task_id);
                url
            } else {
                let mut url = api_root_url(&base_url, "v1/query/video_generation");
                url.query_pairs_mut().append_pair("task_id", &task_id);
                url
            };

            let req = authed_request(&client, Method::GET, &query_url, api_key.as_deref());
            let response = timeout_at(deadline, req.send())
                .await
                .context("MiniMax video polling timed out")?
                .context("MiniMax video status request failed")?;
            let status = response.status();
            let bytes = timeout_at(deadline, response.bytes())
                .await
                .context("MiniMax video polling timed out")?
                .context("cannot read MiniMax video status")?;
            if !status.is_success() {
                Err(anyhow::anyhow!(
                    "MiniMax video status failed ({status}): {}",
                    String::from_utf8_lossy(&bytes)
                ))?;
            }
            let payload: Value = serde_json::from_slice(&bytes).context("invalid MiniMax video status")?;
            check_base_resp(&payload, &format!("MiniMax video job {task_id} failed"))?;

            let state = parse_video_poll(&payload)?;
            match state {
                VideoPoll::InProgress(label) => {
                    if let Some(line) = tracker.line(&label) {
                        yield StreamEvent::ContentDelta(format!("{line}\n"));
                    }
                }
                VideoPoll::Failed(detail) => {
                    Err(anyhow::anyhow!("MiniMax video job {task_id} failed: {detail}"))?;
                }
                VideoPoll::Completed {
                    direct_url,
                    file_id,
                } => {
                    let download_url = match direct_url {
                        Some(url) => url,
                        None => {
                            let file_id = file_id.context(
                                "MiniMax completed the video job without a download URL or file_id",
                            )?;
                            retrieve_file_url(
                                &client,
                                &base_url,
                                api_key.as_deref(),
                                &file_id,
                                deadline,
                            )
                            .await?
                        }
                    };
                    let data = download_checked_bytes(
                        &http_client(),
                        &base_url,
                        &download_url,
                        MAX_VIDEO_BYTES,
                        Some(deadline),
                        "MiniMax video",
                    )
                    .await?;
                    yield StreamEvent::FileAttachment {
                        filename: String::new(),
                        media_type: "video/mp4".into(),
                        data,
                    };
                    break;
                }
            }
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

fn media_model_info(
    id: &str,
    categories: &[ModelCategory],
    image: ImageModelCapabilities,
) -> ModelInfo {
    ModelInfo {
        id: id.into(),
        name: Some(id.into()),
        created_at: None,
        context_length: None,
        max_completion_tokens: None,
        capabilities: ModelCapabilities {
            image_generation: categories.contains(&ModelCategory::ImageGeneration),
            video_generation: categories.contains(&ModelCategory::VideoGeneration),
            audio_output: categories.contains(&ModelCategory::Tts),
            ..Default::default()
        },
        categories: categories.to_vec(),
        pricing: ModelPricing::default(),
        image,
    }
}

fn authed_request(
    client: &Client,
    method: Method,
    url: &Url,
    api_key: Option<&str>,
) -> reqwest::RequestBuilder {
    let mut req = client.request(method, url.as_str());
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    req
}

/// Resolve an endpoint against the API root, stripping any trailing `/v1` or `/v2`.
fn api_root_url(base: &Url, endpoint: &str) -> Url {
    let mut url = base.clone();
    let trimmed = base.path().trim_end_matches('/');
    let root = trimmed
        .strip_suffix("/v1")
        .or_else(|| trimmed.strip_suffix("/v2"))
        .unwrap_or(trimmed);
    let endpoint = endpoint.trim_start_matches('/');
    url.set_path(&format!("{root}/{endpoint}"));
    url
}

fn is_h3_image_model(model: &str) -> bool {
    let bare = model.rsplit('/').next().unwrap_or(model);
    bare.to_ascii_lowercase().starts_with("minimax-h3-image")
}

fn is_v2_video_model(model: &str) -> bool {
    let bare = model.rsplit('/').next().unwrap_or(model);
    bare.to_ascii_lowercase().starts_with("minimax-h3")
}

fn parse_dimensions(size: &str) -> Option<(u32, u32)> {
    let (w, h) = size.split_once(['x', 'X'])?;
    let width = w.parse::<u32>().ok().filter(|&v| v > 0)?;
    let height = h.parse::<u32>().ok().filter(|&v| v > 0)?;
    Some((width, height))
}

fn parse_area_tier(value: &str) -> Option<&'static str> {
    match value.trim().to_ascii_uppercase().as_str() {
        "1K" => Some("1K"),
        "2K" => Some("2K"),
        "4K" => Some("4K"),
        _ => None,
    }
}

fn apply_h3_dimensions(
    body: &mut Map<String, Value>,
    size: Option<&str>,
    aspect_ratio: Option<&str>,
    quality: Option<&str>,
) -> Result<()> {
    let mut area: Option<&'static str> = None;
    let mut pixel_size: Option<String> = None;

    if let Some(size) = size {
        if let Some(tier) = parse_area_tier(size) {
            area = Some(tier);
        } else if size.eq_ignore_ascii_case("auto") {
            pixel_size = Some("auto".into());
        } else if parse_dimensions(size).is_some() {
            pixel_size = Some(size.to_ascii_lowercase());
        } else {
            bail!("MiniMax H3 image --size must be WIDTHxHEIGHT, auto, 1K, 2K, or 4K");
        }
    }

    if let Some(quality) = quality {
        let tier =
            parse_area_tier(quality).context("MiniMax H3 image --quality accepts 1K, 2K, or 4K")?;
        if let Some(existing) = area
            && existing != tier
        {
            bail!("conflicting MiniMax H3 image resolution tiers: {existing} and {tier}");
        }
        area = Some(tier);
    }

    if let Some(ratio) = aspect_ratio {
        if pixel_size.as_deref().is_some_and(|s| s != "auto") {
            bail!(
                "MiniMax H3 image accepts either --size WIDTHxHEIGHT or --aspect-ratio, not both"
            );
        }
        body.insert("aspect_ratio".into(), json!(ratio));
    } else if let Some(size) = pixel_size {
        body.insert("size".into(), json!(size));
    }

    if let Some(area) = area {
        body.insert("area".into(), json!(area));
    }
    Ok(())
}

fn build_image_gen_request(
    base_url: &Url,
    request: &ImageGenRequest,
    extra: &Map<String, Value>,
) -> Result<(Url, Value)> {
    ensure!(
        request.style.is_none(),
        "MiniMax image generation does not support --style"
    );
    ensure!(
        request.output_format.is_none(),
        "MiniMax image generation does not support --format"
    );
    if let Some(n) = request.n {
        ensure!(
            (1..=9).contains(&n),
            "MiniMax image generation supports -n between 1 and 9"
        );
    }

    if is_h3_image_model(&request.model) {
        let mut fields = Map::new();
        fields.insert("model".into(), json!(request.model));
        fields.insert("prompt".into(), json!(request.prompt));
        fields.insert("response_format".into(), json!("b64_json"));
        if let Some(n) = request.n {
            fields.insert("n".into(), json!(n));
        }
        apply_h3_dimensions(
            &mut fields,
            request.size.as_deref(),
            request.aspect_ratio.as_deref(),
            request.quality.as_deref(),
        )?;
        let path = if request.input_references.is_empty() {
            "v1/images/generations"
        } else {
            ensure!(
                request.input_references.len() <= 16,
                "MiniMax H3 image supports at most 16 reference images"
            );
            let images: Vec<Value> = request
                .input_references
                .iter()
                .map(|url| json!({"image_url": url}))
                .collect();
            fields.insert("images".into(), Value::Array(images));
            "v1/images/edits"
        };
        let body = add_extra_args(Value::Object(fields), extra)?;
        return Ok((endpoint_url(base_url, path), body));
    }

    ensure!(
        request.quality.is_none(),
        "MiniMax image-01 does not support --quality"
    );
    let mut fields = Map::new();
    fields.insert("model".into(), json!(request.model));
    fields.insert("prompt".into(), json!(request.prompt));
    fields.insert("response_format".into(), json!("base64"));
    if let Some(n) = request.n {
        fields.insert("n".into(), json!(n));
    }
    if let Some(size) = request.size.as_deref() {
        ensure!(
            request.aspect_ratio.is_none(),
            "MiniMax image-01 accepts either --size WIDTHxHEIGHT or --aspect-ratio, not both"
        );
        let (width, height) =
            parse_dimensions(size).context("MiniMax image-01 --size must be WIDTHxHEIGHT")?;
        fields.insert("width".into(), json!(width));
        fields.insert("height".into(), json!(height));
    } else if let Some(ratio) = request.aspect_ratio.as_deref() {
        fields.insert("aspect_ratio".into(), json!(ratio));
    }
    if !request.input_references.is_empty() {
        let refs: Vec<Value> = request
            .input_references
            .iter()
            .map(|url| json!({"type": "character", "image_file": url}))
            .collect();
        fields.insert("subject_reference".into(), Value::Array(refs));
    }
    let body = add_extra_args(Value::Object(fields), extra)?;
    Ok((endpoint_url(base_url, "v1/image_generation"), body))
}

fn build_image_edit_request(
    base_url: &Url,
    request: &ImageEditRequest,
    extra: &Map<String, Value>,
) -> Result<(Url, Value)> {
    ensure!(
        is_h3_image_model(&request.model),
        "MiniMax image editing requires MiniMax-H3-Image or MiniMax-H3-Image-Highspeed"
    );
    ensure!(
        !request.images.is_empty() && request.images.len() <= 16,
        "MiniMax H3 image editing requires 1 to 16 input images"
    );
    ensure!(
        request.mask.is_none(),
        "MiniMax H3 image editing does not support --mask"
    );
    ensure!(
        request.output_format.is_none(),
        "MiniMax H3 image editing does not support --format"
    );

    let mut fields = Map::new();
    fields.insert("model".into(), json!(request.model));
    fields.insert("prompt".into(), json!(request.prompt));
    fields.insert("response_format".into(), json!("b64_json"));
    let images: Vec<Value> = request
        .images
        .iter()
        .map(|url| json!({"image_url": url}))
        .collect();
    fields.insert("images".into(), Value::Array(images));
    apply_h3_dimensions(
        &mut fields,
        request.resolution.as_deref(),
        request.aspect_ratio.as_deref(),
        request.quality.as_deref(),
    )?;
    let body = add_extra_args(Value::Object(fields), extra)?;
    Ok((endpoint_url(base_url, "v1/images/edits"), body))
}

fn split_frames(frames: Vec<FrameImage>) -> Result<(Option<String>, Option<String>)> {
    let mut first = None;
    let mut last = None;
    for frame in frames {
        let slot = match frame.frame_type.as_str() {
            "first_frame" => &mut first,
            "last_frame" => &mut last,
            other => bail!("unknown frame type: {other}"),
        };
        ensure!(
            slot.replace(frame.url).is_none(),
            "at most one {} is allowed",
            frame.frame_type
        );
    }
    Ok((first, last))
}

fn build_v1_video_body(request: VideoGenRequest, extra: &Map<String, Value>) -> Result<Value> {
    ensure!(
        request.aspect_ratio.is_none(),
        "Hailuo v1 video models do not support --aspect-ratio; use MiniMax-H3 or --resolution"
    );
    ensure!(
        request.generate_audio.is_none(),
        "Hailuo v1 video models do not support --audio; use MiniMax-H3"
    );
    ensure!(
        request.video_references.is_empty(),
        "Hailuo v1 video models do not support --video-reference; use MiniMax-H3"
    );
    let (first, last) = split_frames(request.frame_images)?;
    let mut fields = Map::new();
    fields.insert("model".into(), json!(request.model));
    fields.insert("prompt".into(), json!(request.description));
    if let Some(duration) = request.duration {
        fields.insert("duration".into(), json!(duration));
    }
    if let Some(resolution) = request.resolution {
        fields.insert("resolution".into(), json!(resolution.to_ascii_uppercase()));
    }
    if let Some(first) = first {
        fields.insert("first_frame_image".into(), json!(first));
    }
    if let Some(last) = last {
        fields.insert("last_frame_image".into(), json!(last));
    }
    if !request.input_references.is_empty() {
        fields.insert(
            "subject_reference".into(),
            json!([{"type": "character", "image": request.input_references}]),
        );
    }
    add_extra_args(Value::Object(fields), extra)
}

fn build_v2_video_body(request: VideoGenRequest, extra: &Map<String, Value>) -> Result<Value> {
    let (first, last) = split_frames(request.frame_images)?;
    let mut content = vec![json!({"type": "text", "text": request.description})];
    if let Some(first) = first {
        content.push(json!({
            "type": "image_url",
            "image_url": {"url": first},
            "role": "first_frame",
        }));
    }
    if let Some(last) = last {
        content.push(json!({
            "type": "image_url",
            "image_url": {"url": last},
            "role": "last_frame",
        }));
    }
    for reference in request.input_references {
        content.push(json!({
            "type": "image_url",
            "image_url": {"url": reference},
            "role": "reference_image",
        }));
    }
    for video in request.video_references {
        content.push(json!({
            "type": "video_url",
            "video_url": {"url": video},
        }));
    }

    let mut fields = Map::new();
    fields.insert("model".into(), json!(request.model));
    fields.insert("content".into(), Value::Array(content));
    if let Some(resolution) = request.resolution {
        fields.insert("resolution".into(), json!(resolution.to_ascii_uppercase()));
    }
    if let Some(duration) = request.duration {
        fields.insert("duration".into(), json!(duration));
    }
    if let Some(ratio) = request.aspect_ratio {
        fields.insert("ratio".into(), json!(ratio));
    }
    if let Some(audio) = request.generate_audio {
        fields.insert("generate_audio".into(), json!(audio));
    }
    add_extra_args(Value::Object(fields), extra)
}

fn check_base_resp(payload: &Value, context: &str) -> Result<()> {
    if let Some(base_resp) = payload.get("base_resp") {
        let code = base_resp
            .get("status_code")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        if code != 0 {
            let msg = base_resp
                .get("status_msg")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("unknown MiniMax API error");
            bail!("{context} (code {code}): {msg}");
        }
    }
    if let Some(error) = payload.get("error").filter(|v| !v.is_null()) {
        let msg = error
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| error.to_string());
        bail!("{context}: {msg}");
    }
    Ok(())
}

fn sniff_image_mime(bytes: &[u8], fallback_format: Option<&str>) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else {
        match fallback_format
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "jpg" | "jpeg" => "image/jpeg",
            "webp" => "image/webp",
            _ => "image/png",
        }
    }
}

async fn extract_images(base_url: &Url, payload: &Value) -> Result<Vec<(String, Vec<u8>)>> {
    let hint = payload.get("output_format").and_then(Value::as_str);
    let mut results = Vec::new();
    let download_client = http_client_builder()
        .timeout(Duration::from_secs(120))
        .build()?;

    if let Some(items) = payload.get("data").and_then(Value::as_array) {
        for item in items {
            if let Some(encoded) = item.get("b64_json").and_then(Value::as_str) {
                results.push(decode_base64_image(encoded, hint)?);
            } else if let Some(raw_url) = item.get("url").and_then(Value::as_str) {
                results.push(download_image(&download_client, base_url, raw_url).await?);
            }
        }
    } else if let Some(data) = payload.get("data").and_then(Value::as_object) {
        if let Some(list) = data.get("image_base64").and_then(Value::as_array) {
            for entry in list {
                if let Some(encoded) = entry.as_str() {
                    results.push(decode_base64_image(encoded, hint)?);
                }
            }
        }
        if results.is_empty()
            && let Some(list) = data.get("image_urls").and_then(Value::as_array)
        {
            for entry in list {
                if let Some(raw_url) = entry.as_str() {
                    results.push(download_image(&download_client, base_url, raw_url).await?);
                }
            }
        }
    }

    ensure!(!results.is_empty(), "MiniMax returned no image");
    Ok(results)
}

fn decode_base64_image(encoded: &str, fallback_format: Option<&str>) -> Result<(String, Vec<u8>)> {
    let payload = encoded
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(',').map(|(_, b64)| b64))
        .unwrap_or(encoded);
    ensure!(
        payload.len() <= (MAX_IMAGE_BYTES / 3 + 1) * 4,
        "MiniMax image exceeds 20 MiB"
    );
    let data = STANDARD
        .decode(payload.trim())
        .context("invalid MiniMax base64 image")?;
    ensure!(
        data.len() <= MAX_IMAGE_BYTES,
        "MiniMax image exceeds 20 MiB"
    );
    let mime = sniff_image_mime(&data, fallback_format);
    Ok((mime.into(), data))
}

async fn download_image(
    client: &Client,
    base_url: &Url,
    raw_url: &str,
) -> Result<(String, Vec<u8>)> {
    let url = Url::parse(raw_url).context("invalid MiniMax image URL")?;
    ensure!(
        url.scheme() == "https" || url.origin() == base_url.origin(),
        "MiniMax image URL must use HTTPS"
    );
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| error.without_url())
        .context("cannot download MiniMax image")?
        .error_for_status()
        .map_err(|error| error.without_url())
        .context("cannot download MiniMax image")?;
    let header_mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_owned();
    let mut data = Vec::new();
    let mut chunks = response.bytes_stream();
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk
            .map_err(|error| error.without_url())
            .context("cannot read MiniMax image")?;
        ensure!(
            chunk.len() <= MAX_IMAGE_BYTES.saturating_sub(data.len()),
            "MiniMax image exceeds 20 MiB"
        );
        data.extend_from_slice(&chunk);
    }
    let media_type = match header_mime.as_str() {
        "image/png" | "image/jpeg" | "image/webp" => header_mime,
        "" | "application/octet-stream" => sniff_image_mime(&data, None).into(),
        other => bail!("unexpected MiniMax image type: {other}"),
    };
    Ok((media_type, data))
}

fn extract_task_id(payload: &Value) -> Option<String> {
    payload
        .get("task_id")
        .or_else(|| payload.pointer("/task/id"))
        .or_else(|| payload.get("id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
}

enum VideoPoll {
    InProgress(String),
    Completed {
        direct_url: Option<Url>,
        file_id: Option<String>,
    },
    Failed(String),
}

fn parse_video_poll(payload: &Value) -> Result<VideoPoll> {
    let node = payload.get("task").unwrap_or(payload);
    let raw_status = node
        .get("status")
        .and_then(Value::as_str)
        .context("MiniMax video status response missing status")?;
    let normalized = raw_status.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "preparing" | "queueing" | "queued" | "pending" | "processing" | "running"
        | "in_progress" => Ok(VideoPoll::InProgress(raw_status.to_owned())),
        "fail" | "failed" | "error" | "cancelled" | "canceled" => {
            let detail = node
                .pointer("/error/message")
                .or_else(|| node.get("error_message"))
                .or_else(|| payload.pointer("/base_resp/status_msg"))
                .and_then(Value::as_str)
                .filter(|msg| !msg.is_empty() && !msg.eq_ignore_ascii_case("success"))
                .unwrap_or(raw_status)
                .to_owned();
            Ok(VideoPoll::Failed(detail))
        }
        "success" | "succeeded" | "completed" => {
            let direct_url = node
                .pointer("/content/url")
                .or_else(|| node.get("video_url"))
                .or_else(|| node.get("download_url"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|raw| Url::parse(raw).context("invalid MiniMax video download URL"))
                .transpose()?;
            let file_id = node
                .get("file_id")
                .or_else(|| payload.get("file_id"))
                .and_then(|value| match value {
                    Value::String(s) if !s.is_empty() => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                });
            Ok(VideoPoll::Completed {
                direct_url,
                file_id,
            })
        }
        other => bail!("unknown MiniMax video status: {other}"),
    }
}

async fn retrieve_file_url(
    client: &Client,
    base_url: &Url,
    api_key: Option<&str>,
    file_id: &str,
    deadline: Instant,
) -> Result<Url> {
    #[derive(Deserialize)]
    struct FileRetrieve {
        file: Option<FileObject>,
    }
    #[derive(Deserialize)]
    struct FileObject {
        download_url: Option<String>,
    }

    let mut url = api_root_url(base_url, "v1/files/retrieve");
    url.query_pairs_mut().append_pair("file_id", file_id);
    let req = authed_request(client, Method::GET, &url, api_key);
    let response = timeout_at(deadline, req.send())
        .await
        .context("MiniMax file retrieval timed out")?
        .context("MiniMax file retrieval request failed")?;
    let status = response.status();
    let bytes = timeout_at(deadline, response.bytes())
        .await
        .context("MiniMax file retrieval timed out")?
        .context("cannot read MiniMax file retrieval response")?;
    if !status.is_success() {
        bail!(
            "MiniMax file retrieval failed ({status}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let payload: Value =
        serde_json::from_slice(&bytes).context("invalid MiniMax file retrieval response")?;
    check_base_resp(&payload, "MiniMax file retrieval failed")?;
    let parsed: FileRetrieve =
        serde_json::from_value(payload).context("invalid MiniMax file metadata")?;
    let raw_url = parsed
        .file
        .and_then(|file| file.download_url)
        .filter(|s| !s.is_empty())
        .context("MiniMax file retrieval returned no download_url")?;
    Url::parse(&raw_url).context("invalid MiniMax file download_url")
}

async fn download_checked_bytes(
    client: &Client,
    base_url: &Url,
    url: &Url,
    max_bytes: usize,
    deadline: Option<Instant>,
    label: &str,
) -> Result<Vec<u8>> {
    ensure!(
        url.scheme() == "https" || url.origin() == base_url.origin(),
        "{label} download URL must use HTTPS"
    );
    let send = async {
        client
            .get(url.clone())
            .send()
            .await
            .map_err(|error| error.without_url())
            .with_context(|| format!("{label} download failed"))?
            .error_for_status()
            .map_err(|error| error.without_url())
            .with_context(|| format!("{label} download failed"))
    };
    let response = match deadline {
        Some(deadline) => timeout_at(deadline, send)
            .await
            .with_context(|| format!("{label} download timed out"))??,
        None => send.await?,
    };
    let read = async {
        let mut data = Vec::new();
        let mut chunks = response.bytes_stream();
        while let Some(chunk) = chunks.next().await {
            let chunk = chunk
                .map_err(|error| error.without_url())
                .with_context(|| format!("cannot read {label}"))?;
            ensure!(
                chunk.len() <= max_bytes.saturating_sub(data.len()),
                "{label} exceeds size limit"
            );
            data.extend_from_slice(&chunk);
        }
        Ok::<Vec<u8>, anyhow::Error>(data)
    };
    match deadline {
        Some(deadline) => timeout_at(deadline, read)
            .await
            .with_context(|| format!("{label} download timed out"))?,
        None => read.await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_builder::{RequestConfig, build_openai_compat_request};
    use crate::test_server::{files, last_error, serve, serve_one};
    use flashmind_types::{Message, ReasoningDetails, ToolCall};

    #[tokio::test]
    async fn minimax_speech_uses_native_endpoint_and_decodes_audio() {
        let server = serve_one(
            200,
            "application/json",
            json!({
                "base_resp": {"status_code": 0},
                "data": {"audio": "00aBff", "status": 2},
            })
            .to_string(),
        )
        .await;
        let provider = crate::OpenAiProvider::builder(format!("{}/v1", server.url))
            .profile(crate::OpenAiCompatProfile::MiniMax)
            .api_key("mock-speech-key")
            .build()
            .unwrap();
        use flashmind_types::LlmProvider;
        let events: Vec<_> = provider
            .text_to_speech(TtsRequest {
                model: "speech-2.8-hd".into(),
                input: "Hello".into(),
                voice: "English_expressive_narrator".into(),
                response_format: AudioFormat::Wav,
            })
            .collect()
            .await;
        assert!(
            matches!(&events[..], [Ok(StreamEvent::AudioDelta {data, format}), Ok(StreamEvent::Finished(FinishReason::Stop))] if data == &[0, 0xab, 0xff] && format == "wav")
        );
        let sent = server.request().await;
        assert!(sent.headers.starts_with("post /v1/t2a_v2 "));
        assert!(
            sent.headers
                .contains("authorization: bearer mock-speech-key")
        );
        assert_eq!(sent.body["text"], "Hello");
        assert_eq!(
            sent.body["voice_setting"]["voice_id"],
            "English_expressive_narrator"
        );
        assert_eq!(sent.body["audio_setting"]["format"], "wav");
        assert_eq!(sent.body["stream"], false);
        assert_eq!(sent.body["output_format"], "hex");
    }

    #[test]
    fn prepares_minimax_reasoning_and_clamps_temperature() {
        let mut assistant = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_1".into(),
                name: "lookup".into(),
                arguments: json!({"q": "x"}),
            }],
        );
        assistant.reasoning = Some("step 1".into());
        assistant.reasoning_details = ReasoningDetails::from_blocks([Map::from_iter([
            ("type".into(), json!("reasoning.text")),
            ("text".into(), json!("step 1")),
        ])]);

        // M4 tunable reasoning drops temperature and sets reasoning_effort.
        let mut m4 = CompletionRequest::new(
            "minimax:MiniMax-M4".parse().unwrap(),
            vec![
                Message::user("hi"),
                assistant.clone(),
                Message::tool_result("call_1", "ok"),
            ],
        );
        m4.reasoning = ReasoningLevel::XHigh;
        m4.sampling.temperature = Some(Decimal::new(2, 1));
        let (base, _) = build_openai_compat_request(&m4, &RequestConfig::default());
        let mut body = serde_json::to_value(base).unwrap();
        prepare_body(body.as_object_mut().unwrap(), &m4);
        assert_eq!(body["reasoning_effort"], "xhigh");
        assert!(body.get("temperature").is_none());
        assert_eq!(body["messages"][1]["reasoning_content"], "step 1");
        assert_eq!(
            body["messages"][1]["reasoning_details"][0]["type"],
            "reasoning.text"
        );

        // M2.7 uses reasoning_split and clamps temperature = 0 to 0.01.
        let mut m2 = CompletionRequest::new(
            "minimax:MiniMax-M2.7".parse().unwrap(),
            vec![Message::user("hi")],
        );
        m2.sampling.temperature = Some(Decimal::ZERO);
        let (base, _) = build_openai_compat_request(&m2, &RequestConfig::default());
        let mut body = serde_json::to_value(base).unwrap();
        prepare_body(body.as_object_mut().unwrap(), &m2);
        assert_eq!(body["reasoning_split"], true);
        assert_eq!(body["temperature"], 0.01);
    }

    #[tokio::test]
    async fn image_01_sends_subject_reference_and_checks_base_resp() {
        let png_b64 = STANDARD.encode(b"\x89PNG\r\n\x1a\npixel");
        let ok_body = json!({
            "id": "img-1",
            "data": { "image_base64": [png_b64] },
            "base_resp": { "status_code": 0, "status_msg": "success" }
        })
        .to_string();
        let server = serve_one(200, "application/json", ok_body).await;
        let base = Url::parse(&format!("{}/v1", server.url)).unwrap();
        let request = ImageGenRequest {
            model: "image-01".into(),
            prompt: "a portrait".into(),
            size: None,
            aspect_ratio: Some("16:9".into()),
            quality: None,
            style: None,
            n: Some(1),
            input_references: vec!["https://example.com/face.jpg".into()],
            output_format: None,
        };
        let events: Vec<_> = generate_image(
            Client::new(),
            base.clone(),
            Some("test-key".into()),
            request.clone(),
            None,
            Default::default(),
        )
        .collect()
        .await;
        let sent = server.request().await;
        assert!(sent.headers.starts_with("post /v1/image_generation "));
        assert!(sent.headers.contains("authorization: bearer test-key\r\n"));
        assert_eq!(sent.body["model"], "image-01");
        assert_eq!(sent.body["aspect_ratio"], "16:9");
        assert_eq!(sent.body["response_format"], "base64");
        assert_eq!(
            sent.body["subject_reference"][0],
            json!({"type": "character", "image_file": "https://example.com/face.jpg"})
        );
        assert_eq!(
            files(&events),
            [("image/png", b"\x89PNG\r\n\x1a\npixel".as_slice())]
        );

        // Non-zero base_resp.status_code on HTTP 200 fails cleanly.
        let err_body = json!({
            "base_resp": { "status_code": 1008, "status_msg": "insufficient balance" }
        })
        .to_string();
        let server = serve_one(200, "application/json", err_body).await;
        let base = Url::parse(&format!("{}/v1", server.url)).unwrap();
        let events: Vec<_> = generate_image(
            Client::new(),
            base,
            Some("test-key".into()),
            request,
            None,
            Default::default(),
        )
        .collect()
        .await;
        let err = last_error(&events);
        assert!(
            err.contains("1008") && err.contains("insufficient balance"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn h3_image_supports_generation_editing_and_rejects_conflicting_dimensions() {
        let jpg_b64 = STANDARD.encode(b"\xff\xd8\xff\xe0jpeg");
        let reply = json!({
            "data": [{"b64_json": jpg_b64}],
            "output_format": "jpeg"
        })
        .to_string();
        let server = serve(vec![
            (200, "application/json", reply.clone()),
            (200, "application/json", reply),
        ])
        .await;
        let base = Url::parse(&format!("{}/v1", server.url)).unwrap();

        let gen_req = ImageGenRequest {
            model: "MiniMax-H3-Image".into(),
            prompt: "mountain sunrise".into(),
            size: Some("4k".into()),
            aspect_ratio: Some("21:9".into()),
            quality: None,
            style: None,
            n: Some(1),
            input_references: vec![],
            output_format: None,
        };
        let gen_events: Vec<_> = generate_image(
            Client::new(),
            base.clone(),
            Some("cp-key".into()),
            gen_req,
            None,
            Default::default(),
        )
        .collect()
        .await;
        assert_eq!(
            files(&gen_events),
            [("image/jpeg", b"\xff\xd8\xff\xe0jpeg".as_slice())]
        );

        let edit_req = ImageEditRequest {
            edit_boxes: Vec::new(),
            model: "MiniMax-H3-Image".into(),
            prompt: "add snow".into(),
            images: vec!["https://example.com/a.png".into()],
            resolution: Some("2K".into()),
            aspect_ratio: Some("3:4".into()),
            quality: None,
            mask: None,
            output_format: None,
            ..Default::default()
        };
        let edit_events: Vec<_> = edit_image(
            Client::new(),
            base.clone(),
            Some("cp-key".into()),
            edit_req,
            None,
            Default::default(),
        )
        .collect()
        .await;
        assert_eq!(
            files(&edit_events),
            [("image/jpeg", b"\xff\xd8\xff\xe0jpeg".as_slice())]
        );

        let sent = server.requests().await;
        assert!(sent[0].headers.starts_with("post /v1/images/generations "));
        assert_eq!(sent[0].body["aspect_ratio"], "21:9");
        assert_eq!(sent[0].body["area"], "4K");
        assert!(sent[0].body.get("size").is_none());

        assert!(sent[1].headers.starts_with("post /v1/images/edits "));
        assert_eq!(
            sent[1].body["images"][0]["image_url"],
            "https://example.com/a.png"
        );
        assert_eq!(sent[1].body["area"], "2K");
        assert_eq!(sent[1].body["aspect_ratio"], "3:4");

        // Pixel size + aspect_ratio is rejected before making a network call.
        let bad = ImageGenRequest {
            model: "MiniMax-H3-Image".into(),
            prompt: "bad".into(),
            size: Some("1024x1024".into()),
            aspect_ratio: Some("16:9".into()),
            quality: None,
            style: None,
            n: None,
            input_references: vec![],
            output_format: None,
        };
        assert!(build_image_gen_request(&base, &bad, &Default::default()).is_err());
    }

    #[tokio::test]
    async fn hailuo_v1_video_creates_polls_retrieves_file_and_downloads() {
        let server = serve(vec![
            (
                200,
                "application/json",
                json!({"task_id": "job-v1", "base_resp": {"status_code": 0, "status_msg": "success"}})
                    .to_string(),
            ),
            (
                200,
                "application/json",
                json!({"task_id": "job-v1", "status": "Processing", "base_resp": {"status_code": 0}})
                    .to_string(),
            ),
            (
                200,
                "application/json",
                json!({
                    "task_id": "job-v1",
                    "status": "Success",
                    "file_id": "file-99",
                    "base_resp": {"status_code": 0}
                })
                .to_string(),
            ),
            (
                200,
                "application/json",
                json!({
                    "file": {"file_id": "file-99", "download_url": "{base}/cdn/hailuo.mp4"},
                    "base_resp": {"status_code": 0}
                })
                .to_string(),
            ),
            (200, "video/mp4", "hailuo-mp4-bytes".into()),
        ])
        .await;

        let base = Url::parse(&format!("{}/v1", server.url)).unwrap();
        let request = VideoGenRequest {
            model: "MiniMax-Hailuo-2.3".into(),
            description: "ocean waves at dusk".into(),
            resolution: Some("768p".into()),
            aspect_ratio: None,
            duration: Some(6),
            generate_audio: None,
            frame_images: vec![
                FrameImage {
                    url: "https://example.com/first.png".into(),
                    frame_type: "first_frame".into(),
                },
                FrameImage {
                    url: "https://example.com/last.png".into(),
                    frame_type: "last_frame".into(),
                },
            ],
            input_references: vec![],
            video_references: vec![],
        };

        let events: Vec<_> = generate_video(
            Client::new(),
            base,
            Some("token-plan-key".into()),
            request,
            Default::default(),
            Duration::from_millis(1),
        )
        .collect()
        .await;
        assert_eq!(
            files(&events),
            [("video/mp4", b"hailuo-mp4-bytes".as_slice())]
        );

        let sent = server.requests().await;
        assert!(sent[0].headers.starts_with("post /v1/video_generation "));
        assert!(
            sent[0]
                .headers
                .contains("authorization: bearer token-plan-key\r\n")
        );
        assert_eq!(sent[0].body["model"], "MiniMax-Hailuo-2.3");
        assert_eq!(sent[0].body["prompt"], "ocean waves at dusk");
        assert_eq!(sent[0].body["resolution"], "768P");
        assert_eq!(sent[0].body["duration"], 6);
        assert_eq!(
            sent[0].body["first_frame_image"],
            "https://example.com/first.png"
        );
        assert_eq!(
            sent[0].body["last_frame_image"],
            "https://example.com/last.png"
        );
        assert!(
            sent[1]
                .headers
                .starts_with("get /v1/query/video_generation?task_id=job-v1 ")
        );
        assert!(
            sent[3]
                .headers
                .starts_with("get /v1/files/retrieve?file_id=file-99 ")
        );
        assert!(sent[4].headers.starts_with("get /cdn/hailuo.mp4 "));
    }

    #[tokio::test]
    async fn h3_v2_video_sends_multimodal_content_and_rejects_insecure_external_urls() {
        let server = serve(vec![
            (
                200,
                "application/json",
                json!({"task_id": "job-v2"}).to_string(),
            ),
            (
                200,
                "application/json",
                json!({
                    "task": {
                        "id": "job-v2",
                        "status": "succeeded",
                        "content": {"url": "http://insecure.example/out.mp4"}
                    }
                })
                .to_string(),
            ),
        ])
        .await;

        let base = Url::parse(&format!("{}/v1", server.url)).unwrap();
        let request = VideoGenRequest {
            model: "MiniMax-H3".into(),
            description: "spaceship launch".into(),
            resolution: Some("2k".into()),
            aspect_ratio: Some("16:9".into()),
            duration: Some(5),
            generate_audio: Some(true),
            frame_images: vec![FrameImage {
                url: "https://example.com/start.jpg".into(),
                frame_type: "first_frame".into(),
            }],
            input_references: vec!["https://example.com/style.jpg".into()],
            video_references: vec![],
        };

        let events: Vec<_> = generate_video(
            Client::new(),
            base,
            Some("v2-key".into()),
            request,
            Default::default(),
            Duration::from_millis(1),
        )
        .collect()
        .await;
        let err = last_error(&events);
        assert!(err.contains("must use HTTPS"), "{err}");

        let sent = server.requests().await;
        assert!(sent[0].headers.starts_with("post /v2/video_generation "));
        assert_eq!(sent[0].body["model"], "MiniMax-H3");
        assert_eq!(sent[0].body["resolution"], "2K");
        assert_eq!(sent[0].body["ratio"], "16:9");
        assert_eq!(sent[0].body["generate_audio"], true);
        assert_eq!(
            sent[0].body["content"],
            json!([
                {"type": "text", "text": "spaceship launch"},
                {"type": "image_url", "image_url": {"url": "https://example.com/start.jpg"}, "role": "first_frame"},
                {"type": "image_url", "image_url": {"url": "https://example.com/style.jpg"}, "role": "reference_image"}
            ])
        );
        assert!(
            sent[1]
                .headers
                .starts_with("get /v2/query/video_generation/job-v2 ")
        );
    }

    #[tokio::test]
    async fn end_to_end_chat_tools_and_catalog_via_openai_provider() {
        use crate::OpenAiProvider;
        use crate::openai_compat::OpenAiCompatProfile;
        use flashmind_types::{LlmProvider, Provider, ToolDefinition};

        let models_body = json!({
            "object": "list",
            "data": [
                {"id": "MiniMax-M4", "object": "model"},
                {"id": "MiniMax-M2.7", "object": "model"}
            ]
        })
        .to_string();

        let sse_turn_1 = concat!(
            "data: {\"id\":\"chat-1\",\"model\":\"MiniMax-M4\",\"choices\":[{\"delta\":{\"reasoning_content\":\"Need weather tool.\"}}]}\n\n",
            "data: {\"id\":\"chat-1\",\"model\":\"MiniMax-M4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_w1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"id\":\"chat-1\",\"model\":\"MiniMax-M4\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10,\"total_tokens\":30}}\n\n",
            "data: [DONE]\n\n"
        );
        let sse_turn_2 = concat!(
            "data: {\"id\":\"chat-2\",\"model\":\"MiniMax-M4\",\"choices\":[{\"delta\":{\"content\":\"Sunny in Tokyo.\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );

        let server = serve(vec![
            (200, "application/json", models_body),
            (200, "text/event-stream", sse_turn_1.into()),
            (200, "text/event-stream", sse_turn_2.into()),
        ])
        .await;

        let provider = OpenAiProvider::builder(format!("{}/v1", server.url))
            .name("minimax-token-plan")
            .provider(Provider::Custom("minimax-token-plan".into()))
            .profile(OpenAiCompatProfile::MiniMax)
            .api_key("sk-cp-mock-key")
            .build()
            .unwrap();

        let models = provider.list_models().await.unwrap();
        let m4 = models.iter().find(|m| m.id == "MiniMax-M4").unwrap();
        assert_eq!(m4.context_length, Some(1_000_000));
        assert!(
            m4.capabilities.tool_calling && m4.capabilities.reasoning && m4.capabilities.images
        );
        assert!(
            models
                .iter()
                .any(|m| m.id == "MiniMax-Hailuo-2.3" && m.capabilities.video_generation)
        );
        assert!(models.iter().any(|m| m.id == "MiniMax-H3-Image"
            && m.capabilities.image_generation
            && m.image.editing));
        assert!(
            models
                .iter()
                .any(|m| m.id == "image-01" && m.capabilities.image_generation)
        );

        let tools = vec![ToolDefinition {
            namespace: None,
            name: "get_weather".into(),
            description: "Fetch weather".into(),
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            deferred: false,
        }];
        let mut req1 = CompletionRequest::new(
            "minimax-token-plan:MiniMax-M4".parse().unwrap(),
            vec![Message::user("Weather in Tokyo?")],
        );
        req1.tools = tools.clone();
        req1.reasoning = ReasoningLevel::High;
        let events1: Vec<_> = provider
            .complete(req1)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(
            events1
                .iter()
                .any(|e| matches!(e, StreamEvent::ReasoningDelta(t) if t == "Need weather tool."))
        );
        assert!(events1.iter().any(|e| matches!(e, StreamEvent::ToolCallStart { id, name, .. } if id == "call_w1" && name == "get_weather")));
        assert!(matches!(
            events1.last(),
            Some(StreamEvent::Finished(FinishReason::ToolCalls))
        ));

        let mut assistant = Message::assistant_with_tool_calls(
            "",
            vec![ToolCall {
                id: "call_w1".into(),
                name: "get_weather".into(),
                arguments: json!({"city": "Tokyo"}),
            }],
        );
        assistant.reasoning = Some("Need weather tool.".into());
        let mut req2 = CompletionRequest::new(
            "minimax-token-plan:MiniMax-M4".parse().unwrap(),
            vec![
                Message::user("Weather in Tokyo?"),
                assistant,
                Message::tool_result("call_w1", "22C sunny"),
            ],
        );
        req2.tools = tools;
        req2.reasoning = ReasoningLevel::High;
        let events2: Vec<_> = provider
            .complete(req2)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(
            events2
                .iter()
                .any(|e| matches!(e, StreamEvent::ContentDelta(t) if t == "Sunny in Tokyo."))
        );

        let sent = server.requests().await;
        assert!(sent[1].headers.starts_with("post /v1/chat/completions "));
        assert!(
            sent[1]
                .headers
                .contains("authorization: bearer sk-cp-mock-key\r\n")
        );
        assert_eq!(sent[1].body["tool_choice"], "auto");
        assert_eq!(sent[1].body["tools"][0]["function"]["name"], "get_weather");
        assert_eq!(sent[1].body["reasoning_effort"], "high");
        assert!(sent[1].body.get("parallel_tool_calls").is_none());
        assert_eq!(
            sent[2].body["messages"][1]["reasoning_content"],
            "Need weather tool."
        );
        assert_eq!(sent[2].body["messages"][2]["tool_call_id"], "call_w1");
    }
}
