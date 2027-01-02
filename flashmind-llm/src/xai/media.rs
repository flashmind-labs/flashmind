//! Grok Imagine image generation, image editing, and asynchronous video generation.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use flashmind_types::{
    CompletionStream, FinishReason, ImageEditRequest, ImageGenRequest, LlmError, LlmErrorKind,
    StreamEvent, VideoGenRequest,
};
use reqwest::{Client, StatusCode};
use secrecy::ExposeSecret;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep, timeout_at};
use url::Url;

use crate::http::{add_extra_args, http_client};
use crate::media_download::{DOWNLOAD_RETRY, Media, download, endpoint};
use crate::responses::AccessTokenSource;
use crate::video_progress::JobProgress;

use super::models::parse_usage;

const VIDEO_JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);
pub(crate) const DEFAULT_VIDEO_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// The one xAI model that takes `reference_audios`.
pub(crate) const AUDIO_REFERENCE_MODEL: &str = "grok-imagine-video-1.5";

fn normalize_image_resolution(raw: Option<&str>) -> Result<Option<&'static str>> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "1k" | "1024x1024" => Ok(Some("1k")),
        "1.5k" => Ok(Some("1.5k")),
        "2k" | "2048x2048" => Ok(Some("2k")),
        _ => bail!("xAI image resolution must be 1k, 1.5k, or 2k (got '{raw}')"),
    }
}

fn normalize_video_resolution(raw: Option<&str>) -> Result<Option<&'static str>> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "480p" => Ok(Some("480p")),
        "720p" => Ok(Some("720p")),
        "1080p" => Ok(Some("1080p")),
        _ => bail!("xAI video resolution must be 480p, 720p, or 1080p (got '{raw}')"),
    }
}

fn validate_download_url(base_url: &Url, raw: &str) -> Result<Url> {
    let parsed =
        Url::parse(raw).map_err(|_| anyhow::anyhow!("xAI returned an invalid media URL"))?;
    ensure!(
        parsed.scheme() == "https" || parsed.origin() == base_url.origin(),
        "xAI returned an insecure media download URL"
    );
    Ok(parsed)
}

#[derive(Deserialize)]
struct ImageResponseWire {
    data: Vec<ImageItemWire>,
    #[serde(default)]
    usage: Option<Value>,
}

#[derive(Deserialize)]
struct ImageItemWire {
    #[serde(default)]
    b64_json: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    mime_type: Option<String>,
}

fn sniff_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else {
        "image/jpeg"
    }
}

async fn resolve_image_item(
    client: &Client,
    base_url: &Url,
    item: ImageItemWire,
    retry: Duration,
) -> Result<(String, Vec<u8>)> {
    if let Some(encoded) = item.b64_json {
        let bytes = STANDARD
            .decode(encoded)
            .context("xAI returned invalid base64 image data")?;
        let mime = item
            .mime_type
            .unwrap_or_else(|| sniff_image_mime(&bytes).to_owned());
        return Ok((mime, bytes));
    }
    if let Some(url) = item.url {
        let validated = validate_download_url(base_url, &url)?;
        let Media { media_type, data } = download(&client.get(validated), retry)
            .await
            .context("xAI image download failed")?;
        let mime = item
            .mime_type
            .or(media_type)
            .unwrap_or_else(|| sniff_image_mime(&data).to_owned());
        return Ok((mime, data));
    }
    bail!("xAI returned an image entry without b64_json or url")
}

fn build_image_gen_request(request: &ImageGenRequest, extra: &Map<String, Value>) -> Result<Value> {
    ensure!(
        request.output_format.is_none(),
        "xAI image generation does not support selecting an output file format"
    );
    ensure!(
        request.style.is_none(),
        "xAI image generation does not support style presets"
    );
    if let Some(n) = request.n {
        ensure!(
            (1..=10).contains(&n),
            "xAI image count n must be between 1 and 10"
        );
    }
    let resolution = normalize_image_resolution(request.size.as_deref())?;
    let mut body = json!({
        "model": request.model,
        "prompt": request.prompt,
        "response_format": "b64_json",
    });
    if let Some(n) = request.n {
        body["n"] = json!(n);
    }
    if let Some(ratio) = &request.aspect_ratio {
        body["aspect_ratio"] = json!(ratio);
    }
    if let Some(res) = resolution {
        body["resolution"] = json!(res);
    }
    if let Some(quality) = &request.quality {
        body["quality"] = json!(quality.to_ascii_lowercase());
    }
    add_extra_args(body, extra)
}

pub(crate) fn generate_image(
    base_url: Url,
    tokens: Arc<dyn AccessTokenSource>,
    request: ImageGenRequest,
    extra: Map<String, Value>,
) -> CompletionStream {
    if !request.input_references.is_empty() {
        return edit_image_with_count(
            base_url,
            tokens,
            ImageEditRequest {
                edit_boxes: Vec::new(),
                model: request.model,
                prompt: request.prompt,
                images: request.input_references,
                resolution: request.size,
                aspect_ratio: request.aspect_ratio,
                quality: request.quality,
                mask: None,
                output_format: request.output_format,
            },
            request.n,
            request.style,
            extra,
        );
    }

    Box::pin(async_stream::try_stream! {
        let body = build_image_gen_request(&request, &extra)?;
        let client = http_client();
        let url = endpoint(&base_url, &["images", "generations"])?;
        let token = tokens.access_token().await?;
        let response = client
            .post(url)
            .bearer_auth(token.expose_secret())
            .json(&body)
            .send()
            .await
            .context("xAI image generation request failed")?;
        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .context("cannot read xAI image generation response")?;
        if !status.is_success() {
            Err(anyhow::anyhow!(
                "xAI image generation failed ({status}): {}",
                String::from_utf8_lossy(&bytes)
            ))?;
        }
        let parsed: ImageResponseWire =
            serde_json::from_slice(&bytes).context("invalid xAI image generation response")?;
        if parsed.data.is_empty() {
            Err(anyhow::anyhow!("xAI returned no generated images"))?;
        }
        if let Some(usage) = &parsed.usage {
            yield StreamEvent::Usage(parse_usage(usage, Some(request.model.clone()))?);
        }
        for item in parsed.data {
            let (media_type, data) =
                resolve_image_item(&client, &base_url, item, DOWNLOAD_RETRY).await?;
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
    base_url: Url,
    tokens: Arc<dyn AccessTokenSource>,
    request: ImageEditRequest,
    extra: Map<String, Value>,
) -> CompletionStream {
    edit_image_with_count(base_url, tokens, request, None, None, extra)
}

fn build_image_edit_request(
    request: &ImageEditRequest,
    n: Option<u32>,
    style: Option<&str>,
    extra: &Map<String, Value>,
) -> Result<Value> {
    ensure!(
        request.mask.is_none(),
        "xAI image edit does not support mask images"
    );
    ensure!(
        request.output_format.is_none(),
        "xAI image edit does not support selecting an output file format"
    );
    ensure!(
        style.is_none(),
        "xAI image edit does not support style presets"
    );
    ensure!(
        (1..=5).contains(&request.images.len()),
        "xAI image edit requires one to five input images"
    );
    if let Some(n) = n {
        ensure!(
            (1..=10).contains(&n),
            "xAI image count n must be between 1 and 10"
        );
    }
    let resolution = normalize_image_resolution(request.resolution.as_deref())?;
    let mut body = json!({
        "model": request.model,
        "prompt": request.prompt,
        "response_format": "b64_json",
    });
    if request.images.len() == 1 {
        body["image"] = json!({
            "url": request.images[0],
            "type": "image_url",
        });
    } else {
        let images: Vec<Value> = request
            .images
            .iter()
            .map(|url| json!({"url": url, "type": "image_url"}))
            .collect();
        body["images"] = Value::Array(images);
    }
    if let Some(n) = n {
        body["n"] = json!(n);
    }
    if let Some(ratio) = &request.aspect_ratio {
        body["aspect_ratio"] = json!(ratio);
    }
    if let Some(res) = resolution {
        body["resolution"] = json!(res);
    }
    if let Some(quality) = &request.quality {
        body["quality"] = json!(quality.to_ascii_lowercase());
    }
    add_extra_args(body, extra)
}

fn edit_image_with_count(
    base_url: Url,
    tokens: Arc<dyn AccessTokenSource>,
    request: ImageEditRequest,
    n: Option<u32>,
    style: Option<String>,
    extra: Map<String, Value>,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let body = build_image_edit_request(&request, n, style.as_deref(), &extra)?;
        let client = http_client();
        let url = endpoint(&base_url, &["images", "edits"])?;
        let token = tokens.access_token().await?;
        let response = client
            .post(url)
            .bearer_auth(token.expose_secret())
            .json(&body)
            .send()
            .await
            .context("xAI image edit request failed")?;
        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .context("cannot read xAI image edit response")?;
        if !status.is_success() {
            Err(anyhow::anyhow!(
                "xAI image edit failed ({status}): {}",
                String::from_utf8_lossy(&bytes)
            ))?;
        }
        let parsed: ImageResponseWire =
            serde_json::from_slice(&bytes).context("invalid xAI image edit response")?;
        if parsed.data.is_empty() {
            Err(anyhow::anyhow!("xAI returned no edited images"))?;
        }
        if let Some(usage) = &parsed.usage {
            yield StreamEvent::Usage(parse_usage(usage, Some(request.model.clone()))?);
        }
        for item in parsed.data {
            let (media_type, data) =
                resolve_image_item(&client, &base_url, item, DOWNLOAD_RETRY).await?;
            yield StreamEvent::FileAttachment {
                filename: String::new(),
                media_type,
                data,
            };
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

#[derive(Deserialize)]
struct VideoSubmitWire {
    request_id: String,
}

#[derive(Deserialize)]
struct VideoStatusWire {
    status: String,
    #[serde(default)]
    progress: Option<u32>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    video: Option<VideoResultWire>,
    #[serde(default)]
    usage: Option<Value>,
    #[serde(default)]
    error: Option<VideoErrorWire>,
}

#[derive(Deserialize)]
struct VideoResultWire {
    #[serde(default)]
    url: Option<String>,
    #[serde(default = "default_true")]
    respect_moderation: bool,
}

const fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct VideoErrorWire {
    #[serde(default)]
    code: Option<String>,
    message: String,
}

fn build_video_request(
    request: &VideoGenRequest,
    extra: &Map<String, Value>,
) -> Result<(&'static [&'static str], Value)> {
    ensure!(
        request.audio_references.is_empty()
            || request.model == AUDIO_REFERENCE_MODEL && request.video_references.is_empty(),
        "xAI takes audio references only for {AUDIO_REFERENCE_MODEL} video generation"
    );
    if !request.video_references.is_empty() {
        ensure!(
            request.generate_audio != Some(false),
            "xAI video edit does not support disabling audio"
        );
        ensure!(
            request.video_references.len() == 1,
            "xAI video edit accepts only one reference video"
        );
        ensure!(
            request.frame_images.is_empty() && request.input_references.is_empty(),
            "xAI video edit cannot combine a reference video with frame or reference images"
        );
        ensure!(
            request.duration.is_none()
                && request.aspect_ratio.is_none()
                && request.resolution.is_none(),
            "xAI video edit preserves the source video duration, aspect ratio, and resolution"
        );
        let body = json!({
            "model": request.model,
            "prompt": request.description,
            "video": {"url": request.video_references[0]},
        });
        return Ok((&["videos", "edits"], add_extra_args(body, extra)?));
    }

    if let Some(duration) = request.duration {
        ensure!(
            (1..=15).contains(&duration),
            "xAI video duration must be between 1 and 15 seconds"
        );
    }
    let resolution = normalize_video_resolution(request.resolution.as_deref())?;
    let mut body = json!({
        "model": request.model,
        "prompt": request.description,
    });
    for frame in &request.frame_images {
        let field = match frame.frame_type.as_str() {
            "first_frame" => "image",
            "last_frame" => "last_frame",
            other => bail!("unsupported xAI video frame type '{other}'"),
        };
        ensure!(
            body.get(field).is_none(),
            "xAI video generation accepts one {}",
            frame.frame_type
        );
        body[field] = json!({"url": frame.url});
    }
    if let Some(generate_audio) = request.generate_audio {
        body["generate_audio"] = json!(generate_audio);
    }
    if let Some(duration) = request.duration {
        body["duration"] = json!(duration);
    }
    if let Some(ratio) = &request.aspect_ratio {
        body["aspect_ratio"] = json!(ratio);
    }
    if let Some(res) = resolution {
        body["resolution"] = json!(res);
    }
    if !request.input_references.is_empty() {
        let refs: Vec<Value> = request
            .input_references
            .iter()
            .map(|url| json!({"url": url}))
            .collect();
        body["reference_images"] = Value::Array(refs);
    }
    if !request.audio_references.is_empty() {
        let audio: Vec<Value> = request
            .audio_references
            .iter()
            .map(|url| json!({"url": url}))
            .collect();
        body["reference_audios"] = Value::Array(audio);
    }
    Ok((&["videos", "generations"], add_extra_args(body, extra)?))
}

pub(crate) fn generate_video(
    base_url: Url,
    tokens: Arc<dyn AccessTokenSource>,
    request: VideoGenRequest,
    extra: Map<String, Value>,
    poll_interval: Duration,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let (segments, body) = build_video_request(&request, &extra)?;
        let client = http_client();
        let submit_url = endpoint(&base_url, segments)?;
        let submit_token = tokens.access_token().await?;
        let response = client
            .post(submit_url)
            .bearer_auth(submit_token.expose_secret())
            .json(&body)
            .send()
            .await
            .context("xAI video generation request failed")?;
        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .context("cannot read xAI video submission response")?;
        if !status.is_success() {
            Err(anyhow::anyhow!(
                "xAI video request failed ({status}): {}",
                String::from_utf8_lossy(&bytes)
            ))?;
        }
        let submitted: VideoSubmitWire =
            serde_json::from_slice(&bytes).context("invalid xAI video submission response")?;
        if submitted.request_id.trim().is_empty() {
            Err(anyhow::anyhow!("xAI returned an empty video request_id"))?;
        }
        yield StreamEvent::ContentDelta(format!("xAI video job: {}\n", submitted.request_id));

        let status_url = endpoint(&base_url, &["videos", &submitted.request_id])?;
        let deadline = Instant::now() + VIDEO_JOB_TIMEOUT;
        let mut tracker = JobProgress::new();
        loop {
            timeout_at(deadline, sleep(poll_interval))
                .await
                .context("xAI video polling timed out")?;
            let poll_token = tokens.access_token().await?;
            let poll_response = timeout_at(
                deadline,
                client
                    .get(status_url.clone())
                    .bearer_auth(poll_token.expose_secret())
                    .send(),
            )
            .await
            .context("xAI video polling timed out")?
            .context("xAI video status request failed")?;

            let poll_status = poll_response.status();
            let poll_bytes = timeout_at(deadline, poll_response.bytes())
                .await
                .context("xAI video polling timed out")?
                .context("cannot read xAI video status")?;

            if poll_status == StatusCode::ACCEPTED && poll_bytes.is_empty() {
                if let Some(line) = tracker.line("pending") {
                    yield StreamEvent::ContentDelta(format!("{line}\n"));
                }
                continue;
            }
            if !poll_status.is_success() {
                Err(anyhow::anyhow!(
                    "xAI video status failed ({poll_status}): {}",
                    String::from_utf8_lossy(&poll_bytes)
                ))?;
            }

            let update: VideoStatusWire =
                serde_json::from_slice(&poll_bytes).context("invalid xAI video status response")?;
            match update.status.as_str() {
                "done" => {
                    if let Some(usage) = &update.usage {
                        let model = update.model.or_else(|| Some(request.model.clone()));
                        yield StreamEvent::Usage(parse_usage(usage, model)?);
                    }
                    let video = update
                        .video
                        .context("xAI completed video job without a video object")?;
                    if !video.respect_moderation {
                        Err(LlmError::new(
                            LlmErrorKind::ContentFiltered,
                            "xAI video output was withheld by content moderation",
                        ))?;
                    }
                    let raw_url = video
                        .url
                        .filter(|u| !u.is_empty())
                        .context("xAI completed video job without a video URL")?;
                    let download_url = validate_download_url(&base_url, &raw_url)?;
                    let Media { media_type, data } = timeout_at(
                        deadline,
                        download(&client.get(download_url), poll_interval.min(DOWNLOAD_RETRY)),
                    )
                    .await
                    .context("xAI video download timed out")?
                    .context("xAI video download failed")?;
                    yield StreamEvent::FileAttachment {
                        filename: String::new(),
                        media_type: media_type.unwrap_or_else(|| "video/mp4".into()),
                        data,
                    };
                    break;
                }
                "failed" => {
                    let detail = match update.error {
                        Some(VideoErrorWire {
                            code: Some(code),
                            message,
                        }) if !code.is_empty() => format!("{code}: {message}"),
                        Some(VideoErrorWire { message, .. }) => message,
                        None => "failed".into(),
                    };
                    Err(anyhow::anyhow!(
                        "xAI video job {} failed: {detail}",
                        submitted.request_id
                    ))?;
                }
                "expired" => {
                    Err(anyhow::anyhow!(
                        "xAI video job {} expired before completion",
                        submitted.request_id
                    ))?;
                }
                "pending" | "queued" | "in_progress" => {
                    let label = match update.progress {
                        Some(pct) => format!("{} ({pct}%)", update.status),
                        None => update.status,
                    };
                    if let Some(line) = tracker.line(&label) {
                        yield StreamEvent::ContentDelta(format!("{line}\n"));
                    }
                }
                other => {
                    Err(anyhow::anyhow!("unknown xAI video job status: {other}"))?;
                }
            }
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_references_go_only_to_the_model_that_takes_them() {
        let request = |model: &str| VideoGenRequest {
            model: model.into(),
            description: "a song".into(),
            resolution: None,
            aspect_ratio: None,
            duration: None,
            generate_audio: None,
            frame_images: vec![],
            input_references: vec![],
            video_references: vec![],
            audio_references: vec!["https://example.com/song.mp3".into()],
        };

        let (_, body) = build_video_request(&request(AUDIO_REFERENCE_MODEL), &Map::new()).unwrap();
        assert_eq!(
            body["reference_audios"],
            json!([{"url": "https://example.com/song.mp3"}])
        );
        assert!(build_video_request(&request("grok-imagine-video"), &Map::new()).is_err());
    }
}
