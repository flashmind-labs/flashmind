//! Alibaba DashScope Wan asynchronous video generation (`video-synthesis` + `/tasks/{task_id}`).

use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use flashmind_types::{CompletionStream, FinishReason, FrameImage, StreamEvent, VideoGenRequest};
use reqwest::RequestBuilder;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep, timeout_at};
use url::Url;

use crate::alibaba::chat::dashscope_api_url;
use crate::alibaba::image::validate_input_image;
use crate::http::{add_extra_args, http_client};
use crate::media_download::fetch;
use crate::video_progress::{JobProgress, Poller};

const JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Generate a video via Alibaba DashScope Wan models (T2V, I2V, first-and-last-frame, and R2V).
pub(crate) fn generate(
    base_url: Url,
    api_key: Option<String>,
    request: VideoGenRequest,
    extra: Map<String, Value>,
) -> CompletionStream {
    generate_with_poll_interval(base_url, api_key, request, extra, POLL_INTERVAL)
}

pub(crate) fn generate_with_poll_interval(
    base_url: Url,
    api_key: Option<String>,
    request: VideoGenRequest,
    extra: Map<String, Value>,
    poll_interval: Duration,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let prepared = prepare_video_request(&base_url, request, &extra)?;
        let client = http_client();
        let create = authed(client.post(prepared.create_url), api_key.as_deref())
            .header("X-DashScope-Async", "enable")
            .json(&prepared.body);

        let response = create
            .send()
            .await
            .context("Alibaba Wan video task request failed")?;
        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .context("cannot read Alibaba Wan video task response")?;
        if !status.is_success() {
            Err(anyhow::anyhow!(
                "Alibaba Wan video task creation failed ({status}): {}",
                String::from_utf8_lossy(&bytes)
            ))?;
        }
        let created: TaskResponse =
            serde_json::from_slice(&bytes).context("invalid Alibaba Wan video task response")?;
        if let Some(code) = created.code.filter(|code| !code.is_empty()) {
            let message = created.message.unwrap_or_default();
            Err(anyhow::anyhow!(
                "Alibaba Wan video task creation failed ({code}): {message}"
            ))?;
        }
        let mut output = created
            .output
            .context("Alibaba Wan video response missing output")?;
        let task_id = output
            .task_id
            .clone()
            .filter(|id| !id.is_empty())
            .context("Alibaba Wan video response missing task_id")?;

        yield StreamEvent::ContentDelta(format!("Alibaba Wan video job: {task_id}\n"));

        let task_url = dashscope_api_url(&base_url, &format!("tasks/{task_id}"));
        let deadline = Instant::now() + JOB_TIMEOUT;
        let mut tracker = JobProgress::new();
        let mut poller = Poller::default();

        loop {
            match output.task_status.as_deref().unwrap_or("PENDING") {
                "SUCCEEDED" => {
                    let video_url = output
                        .video_url
                        .or_else(|| output.results.into_iter().find_map(|item| item.url))
                        .context("Alibaba Wan video task succeeded without a video_url")?;
                    let media = timeout_at(deadline, fetch(&client, &video_url))
                        .await
                        .context("Alibaba Wan video download timed out")?
                        .context("Alibaba Wan video download failed")?;
                    let media_type = media.media_type.unwrap_or_else(|| "video/mp4".into());
                    yield StreamEvent::FileAttachment {
                        filename: String::new(),
                        media_type,
                        data: media.data,
                    };
                    break;
                }
                "FAILED" | "CANCELED" | "CANCELLED" => {
                    let detail = format_task_error(output.code.as_deref(), output.message.as_deref())
                        .unwrap_or_else(|| {
                            output
                                .task_status
                                .as_deref()
                                .unwrap_or("FAILED")
                                .to_owned()
                        });
                    Err(anyhow::anyhow!(
                        "Alibaba Wan video job {task_id} failed: {detail}"
                    ))?;
                }
                "UNKNOWN" => {
                    Err(anyhow::anyhow!(
                        "Alibaba Wan video job {task_id} returned UNKNOWN (expired or not found)"
                    ))?;
                }
                state @ ("PENDING" | "RUNNING" | "SUSPENDED") => {
                    if let Some(line) = tracker.line(state) {
                        yield StreamEvent::ContentDelta(format!("{line}\n"));
                    }
                }
                other => {
                    Err(anyhow::anyhow!(
                        "unknown Alibaba Wan video task status: {other}"
                    ))?;
                }
            }

            timeout_at(deadline, sleep(poll_interval))
                .await
                .context("Alibaba Wan video polling timed out")?;
            let poll_req = authed(client.get(task_url.clone()), api_key.as_deref());
            if let Some(next) = timeout_at(deadline, poller.poll::<TaskResponse>(poll_req, &task_id))
                .await
                .context("Alibaba Wan video polling timed out")??
            {
                if let Some(code) = next.code.filter(|code| !code.is_empty()) {
                    let message = next.message.unwrap_or_default();
                    Err(anyhow::anyhow!(
                        "Alibaba Wan video job {task_id} failed ({code}): {message}"
                    ))?;
                }
                if let Some(next_output) = next.output {
                    output = next_output;
                }
            }
        }

        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

struct PreparedVideoRequest {
    create_url: Url,
    body: Value,
}

#[derive(Deserialize)]
struct TaskResponse {
    output: Option<TaskOutput>,
    code: Option<String>,
    message: Option<String>,
}

#[derive(Deserialize)]
struct TaskOutput {
    task_id: Option<String>,
    task_status: Option<String>,
    video_url: Option<String>,
    code: Option<String>,
    message: Option<String>,
    #[serde(default)]
    results: Vec<TaskResultItem>,
}

#[derive(Deserialize)]
struct TaskResultItem {
    url: Option<String>,
}

fn authed(builder: RequestBuilder, api_key: Option<&str>) -> RequestBuilder {
    match api_key {
        Some(key) => builder.bearer_auth(key),
        None => builder,
    }
}

fn format_task_error(code: Option<&str>, message: Option<&str>) -> Option<String> {
    match (
        code.filter(|c| !c.is_empty()),
        message.filter(|m| !m.is_empty()),
    ) {
        (Some(c), Some(m)) => Some(format!("{c}: {m}")),
        (Some(c), None) => Some(c.to_owned()),
        (None, Some(m)) => Some(m.to_owned()),
        (None, None) => None,
    }
}

fn prepare_video_request(
    base_url: &Url,
    request: VideoGenRequest,
    extra: &Map<String, Value>,
) -> Result<PreparedVideoRequest> {
    for key in ["model", "input"] {
        ensure!(
            !extra.contains_key(key),
            "{key} is controlled by the video command"
        );
    }

    ensure!(
        request.audio_references.is_empty(),
        "Alibaba video does not take audio input here"
    );
    let model_lower = request.model.to_ascii_lowercase();
    let wan27_i2v = wan27_model(&model_lower, "wan2.7-i2v");
    let wan27_r2v = wan27_model(&model_lower, "wan2.7-r2v");
    let continuation = wan27_i2v && !request.video_references.is_empty();
    let (first_frame, last_frame) = extract_frames(&request.frame_images)?;
    let has_references =
        !request.input_references.is_empty() || !request.video_references.is_empty();
    ensure!(
        last_frame.is_none() || first_frame.is_some() || continuation,
        "Alibaba Wan video requires a first frame or a continuation clip before the last frame"
    );
    if wan27_i2v {
        ensure!(
            request.input_references.is_empty()
                && request.video_references.len() <= 1
                && first_frame.is_some() != continuation,
            "Wan 2.7 image-to-video requires a first frame or one continuation clip"
        );
        ensure!(
            request.aspect_ratio.is_none(),
            "Wan 2.7 image-to-video inherits the aspect ratio from its input"
        );
        if let Some(clip) = request.video_references.first() {
            ensure!(
                clip.starts_with("https://"),
                "Wan continuation requires an HTTPS video URL"
            );
        }
    } else if wan27_r2v {
        let reference_count = request.input_references.len() + request.video_references.len();
        ensure!(
            (1..=5).contains(&reference_count) && last_frame.is_none(),
            "Wan 2.7 reference-to-video requires 1 to 5 references and accepts an optional first frame"
        );
    } else {
        ensure!(
            !(first_frame.is_some() && has_references),
            "Alibaba Wan video does not allow combining frame images with reference images or videos"
        );
    }
    for reference in &request.input_references {
        validate_input_image(reference)?;
    }
    for video in &request.video_references {
        validate_input_video(video)?;
    }

    let unified_media = is_wan_unified_media(&model_lower);
    let legacy_keyframes = !unified_media && (last_frame.is_some() || model_lower.contains("kf2v"));
    let endpoint_path = if legacy_keyframes {
        "services/aigc/image2video/video-synthesis"
    } else {
        "services/aigc/video-generation/video-synthesis"
    };

    let mut input = Map::new();
    input.insert("prompt".into(), json!(request.description));
    let mut parameters = Map::new();

    if unified_media {
        let mut media = Vec::new();
        if let Some(url) = first_frame {
            media.push(json!({"type": "first_frame", "url": url}));
        }
        let video_type = if continuation {
            "first_clip"
        } else {
            "reference_video"
        };
        for url in request.video_references {
            media.push(json!({"type": video_type, "url": url}));
        }
        if let Some(url) = last_frame {
            media.push(json!({"type": "last_frame", "url": url}));
        }
        for url in request.input_references {
            media.push(json!({"type": "reference_image", "url": url}));
        }
        if !media.is_empty() {
            input.insert("media".into(), Value::Array(media));
        }
        if let Some(res) = request.resolution {
            parameters.insert("resolution".into(), json!(normalize_resolution_tier(&res)?));
        }
        if let Some(ratio) = request.aspect_ratio {
            parameters.insert("ratio".into(), json!(ratio));
        }
    } else if legacy_keyframes {
        let first = first_frame.context("Alibaba Wan keyframe video requires --first-frame")?;
        input.insert("first_frame_url".into(), json!(first));
        if let Some(last) = last_frame {
            input.insert("last_frame_url".into(), json!(last));
        }
        ensure!(
            request.aspect_ratio.is_none(),
            "Alibaba Wan keyframe video inherits aspect ratio from the input frames; omit --aspect-ratio"
        );
        if let Some(res) = request.resolution {
            parameters.insert("resolution".into(), json!(normalize_resolution_tier(&res)?));
        }
    } else if first_frame.is_some() || model_lower.contains("-i2v") {
        let first =
            first_frame.context("Alibaba Wan image-to-video models require --first-frame")?;
        input.insert("img_url".into(), json!(first));
        ensure!(
            request.aspect_ratio.is_none(),
            "Alibaba Wan image-to-video inherits aspect ratio from --first-frame"
        );
        if let Some(res) = request.resolution {
            parameters.insert("resolution".into(), json!(normalize_resolution_tier(&res)?));
        }
    } else {
        if has_references {
            let mut refs = request.input_references;
            refs.extend(request.video_references);
            input.insert("reference_urls".into(), json!(refs));
        }
        if let Some(size) = resolve_legacy_video_size(
            request.resolution.as_deref(),
            request.aspect_ratio.as_deref(),
        )? {
            parameters.insert("size".into(), json!(size));
        }
    }

    if let Some(seconds) = request.duration {
        ensure!(seconds > 0, "video duration must be positive");
        parameters.insert("duration".into(), json!(seconds));
    }
    if wan27_i2v || wan27_r2v || wan27_model(&model_lower, "wan2.7-t2v") {
        ensure!(
            request.generate_audio != Some(false),
            "Wan 2.7 generates audio automatically"
        );
    } else if let Some(audio) = request.generate_audio {
        parameters.insert("audio".into(), json!(audio));
    }

    let mut body = json!({
        "model": request.model,
        "input": Value::Object(input),
    });
    if !parameters.is_empty() {
        body["parameters"] = Value::Object(parameters);
    }
    let body = add_extra_args(body, extra)?;
    Ok(PreparedVideoRequest {
        create_url: dashscope_api_url(base_url, endpoint_path),
        body,
    })
}

fn extract_frames(frames: &[FrameImage]) -> Result<(Option<String>, Option<String>)> {
    let mut first = None;
    let mut last = None;
    for frame in frames {
        validate_input_image(&frame.url)?;
        let slot = match frame.frame_type.as_str() {
            "first_frame" => &mut first,
            "last_frame" => &mut last,
            other => bail!("unknown frame type '{other}'"),
        };
        ensure!(
            slot.replace(frame.url.clone()).is_none(),
            "at most one {} is supported",
            frame.frame_type
        );
    }
    Ok((first, last))
}

fn validate_input_video(value: &str) -> Result<()> {
    if let Some(rest) = value.strip_prefix("data:") {
        let Some((meta, _)) = rest.split_once(',') else {
            bail!("invalid reference video data URI");
        };
        let Some(mime) = meta.strip_suffix(";base64") else {
            bail!("expected a base64 reference video data URI");
        };
        ensure!(
            mime.starts_with("video/"),
            "unsupported reference video MIME type: {mime}"
        );
        return Ok(());
    }
    let url = Url::parse(value).context("invalid reference video URL")?;
    ensure!(
        url.scheme() == "https",
        "reference video URL must use HTTPS"
    );
    Ok(())
}

fn wan27_model(id: &str, model: &str) -> bool {
    id == model
        || id
            .strip_prefix(model)
            .is_some_and(|suffix| suffix.starts_with('-'))
}

fn is_wan_unified_media(model_lower: &str) -> bool {
    let slug = model_lower.rsplit('/').next().unwrap_or(model_lower);
    if let Some(rest) = slug.strip_prefix("wan") {
        if let Some((major_str, after_dot)) = rest.split_once('.') {
            if let Ok(major) = major_str.parse::<u32>() {
                if major >= 3 {
                    return true;
                }
                let minor_digits: String = after_dot
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(minor) = minor_digits.parse::<u32>() {
                    return (major, minor) >= (2, 7);
                }
            }
        } else {
            let major_digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(major) = major_digits.parse::<u32>() {
                return major >= 3;
            }
        }
    }
    false
}

fn normalize_resolution_tier(raw: &str) -> Result<String> {
    let upper = raw.trim().to_ascii_uppercase();
    match upper.as_str() {
        "480P" | "540P" | "720P" | "1080P" => Ok(upper),
        _ => {
            bail!("unsupported Alibaba Wan resolution '{raw}'; expected 480P, 540P, 720P, or 1080P")
        }
    }
}

fn resolve_legacy_video_size(
    resolution: Option<&str>,
    aspect_ratio: Option<&str>,
) -> Result<Option<String>> {
    if resolution.is_none() && aspect_ratio.is_none() {
        return Ok(None);
    }
    if let Some(raw) = resolution
        && let Some((w, h)) = raw.trim().split_once(['x', 'X', '*'])
    {
        ensure!(
            aspect_ratio.is_none(),
            "pass either WIDTHxHEIGHT --resolution or --aspect-ratio, not both"
        );
        let (Ok(w), Ok(h)) = (w.parse::<u32>(), h.parse::<u32>()) else {
            bail!("Alibaba Wan video dimensions must be positive integers");
        };
        ensure!(
            w > 0 && h > 0,
            "Alibaba Wan video dimensions must be positive integers"
        );
        return Ok(Some(format!("{w}*{h}")));
    }
    let tier = match resolution {
        Some(res) => normalize_resolution_tier(res)?,
        None => "720P".into(),
    };
    let ratio = aspect_ratio.map(str::trim).unwrap_or("16:9");
    let size = match (tier.as_str(), ratio) {
        ("480P", "16:9") => "832*480",
        ("480P", "9:16") => "480*832",
        ("480P", "1:1") => "624*624",
        ("720P", "16:9") => "1280*720",
        ("720P", "9:16") => "720*1280",
        ("720P", "1:1") => "960*960",
        ("720P", "4:3") => "1088*832",
        ("720P", "3:4") => "832*1088",
        ("1080P", "16:9") => "1920*1080",
        ("1080P", "9:16") => "1080*1920",
        ("1080P", "1:1") => "1440*1440",
        ("1080P", "4:3") => "1632*1248",
        ("1080P", "3:4") => "1248*1632",
        _ => bail!(
            "unsupported Alibaba Wan size combination: resolution {tier} with aspect ratio {ratio}"
        ),
    };
    Ok(Some(size.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{files, last_error, serve};
    use futures_util::StreamExt;

    fn base_request(model: &str) -> VideoGenRequest {
        VideoGenRequest {
            audio_references: Vec::new(),
            model: model.into(),
            description: "a paper boat floating down a stream".into(),
            resolution: Some("720p".into()),
            aspect_ratio: Some("16:9".into()),
            duration: Some(5),
            generate_audio: Some(true),
            frame_images: vec![],
            input_references: vec![],
            video_references: vec![],
        }
    }

    #[tokio::test]
    async fn wan27_continues_clip_to_last_frame_and_downloads_video() {
        let server = serve(vec![
            (
                200,
                "application/json",
                json!({"output": {"task_id": "task-123", "task_status": "PENDING"}}).to_string(),
            ),
            (
                200,
                "application/json",
                json!({"output": {"task_id": "task-123", "task_status": "RUNNING"}}).to_string(),
            ),
            (
                200,
                "application/json",
                json!({
                    "output": {
                        "task_id": "task-123",
                        "task_status": "SUCCEEDED",
                        "video_url": "data:video/mp4;base64,dmlkZW8="
                    }
                })
                .to_string(),
            ),
        ])
        .await;

        let base = Url::parse(&format!("{}/compatible-mode/v1", server.url)).unwrap();
        let mut req = base_request("wan2.7-i2v");
        req.aspect_ratio = None;
        req.video_references = vec!["https://example.com/clip.mp4".into()];
        req.frame_images = vec![FrameImage {
            url: "https://example.com/last.png".into(),
            frame_type: "last_frame".into(),
        }];

        let events: Vec<_> = generate_with_poll_interval(
            base,
            Some("example-key".into()),
            req,
            Map::new(),
            Duration::from_millis(1),
        )
        .collect()
        .await;
        let sent = server.requests().await;
        assert_eq!(sent.len(), 3);
        assert!(
            sent[0]
                .headers
                .starts_with("post /api/v1/services/aigc/video-generation/video-synthesis ")
        );
        assert!(sent[0].headers.contains("x-dashscope-async: enable"));
        assert!(
            sent[0]
                .headers
                .contains("authorization: bearer example-key")
        );
        assert_eq!(
            sent[0].body,
            json!({
                "model": "wan2.7-i2v",
                "input": {
                    "prompt": "a paper boat floating down a stream",
                    "media": [
                        {"type": "first_clip", "url": "https://example.com/clip.mp4"},
                        {"type": "last_frame", "url": "https://example.com/last.png"},
                    ]
                },
                "parameters": {
                    "resolution": "720P",
                    "duration": 5,
                }
            })
        );
        assert!(sent[1].headers.starts_with("get /api/v1/tasks/task-123 "));
        assert!(sent[2].headers.starts_with("get /api/v1/tasks/task-123 "));
        assert_eq!(files(&events), [("video/mp4", b"video".as_slice())]);
    }

    #[tokio::test]
    async fn wan26_and_kf2v_map_legacy_fields_and_report_task_failures() {
        let base = Url::parse("https://dashscope-intl.aliyuncs.com/compatible-mode/v1").unwrap();

        // Wan 2.6 T2V converts resolution + aspect_ratio to width*height size.
        let t2v = prepare_video_request(&base, base_request("wan2.6-t2v"), &Map::new()).unwrap();
        assert_eq!(
            t2v.create_url.path(),
            "/api/v1/services/aigc/video-generation/video-synthesis"
        );
        assert_eq!(t2v.body["parameters"]["size"], "1280*720");
        assert_eq!(t2v.body["parameters"]["audio"], true);

        // Wan 2.6 I2V uses img_url and resolution tier.
        let mut i2v_req = base_request("wan2.6-i2v");
        i2v_req.aspect_ratio = None;
        i2v_req.frame_images = vec![FrameImage {
            url: "https://example.com/start.jpg".into(),
            frame_type: "first_frame".into(),
        }];
        let i2v = prepare_video_request(&base, i2v_req, &Map::new()).unwrap();
        assert_eq!(
            i2v.body["input"]["img_url"],
            "https://example.com/start.jpg"
        );
        assert_eq!(i2v.body["parameters"]["resolution"], "720P");

        // Wan 2.2 KF2V uses image2video/video-synthesis with first_frame_url and last_frame_url.
        let mut kf_req = base_request("wan2.2-kf2v-flash");
        kf_req.aspect_ratio = None;
        kf_req.frame_images = vec![
            FrameImage {
                url: "https://example.com/start.jpg".into(),
                frame_type: "first_frame".into(),
            },
            FrameImage {
                url: "https://example.com/end.jpg".into(),
                frame_type: "last_frame".into(),
            },
        ];
        let kf = prepare_video_request(&base, kf_req, &Map::new()).unwrap();
        assert_eq!(
            kf.create_url.path(),
            "/api/v1/services/aigc/image2video/video-synthesis"
        );
        assert_eq!(
            kf.body["input"]["first_frame_url"],
            "https://example.com/start.jpg"
        );
        assert_eq!(
            kf.body["input"]["last_frame_url"],
            "https://example.com/end.jpg"
        );

        // Failed async job surfaces DashScope error code and message.
        let server = serve(vec![(
            200,
            "application/json",
            json!({
                "output": {
                    "task_id": "task-fail",
                    "task_status": "FAILED",
                    "code": "DataInspectionFailed",
                    "message": "content blocked"
                }
            })
            .to_string(),
        )])
        .await;
        let events: Vec<_> = generate_with_poll_interval(
            Url::parse(&server.url).unwrap(),
            Some("example-key".into()),
            base_request("wan2.6-t2v"),
            Map::new(),
            Duration::from_millis(1),
        )
        .collect()
        .await;
        let _ = server.requests().await;
        let err = last_error(&events);
        assert!(
            err.contains("DataInspectionFailed") && err.contains("content blocked"),
            "{err}"
        );
    }

    #[test]
    fn wan27_reference_video_accepts_first_frame_and_mixed_references() {
        let base = Url::parse("https://dashscope-intl.aliyuncs.com/compatible-mode/v1").unwrap();
        let mut request = base_request("wan2.7-r2v");
        request.frame_images = vec![FrameImage {
            url: "https://example.com/first.png".into(),
            frame_type: "first_frame".into(),
        }];
        request.input_references = vec!["https://example.com/reference.png".into()];
        request.video_references = vec!["https://example.com/reference.mp4".into()];
        let body = prepare_video_request(&base, request, &Map::new())
            .unwrap()
            .body;
        assert_eq!(
            body["input"]["media"],
            json!([
                {"type": "first_frame", "url": "https://example.com/first.png"},
                {"type": "reference_video", "url": "https://example.com/reference.mp4"},
                {"type": "reference_image", "url": "https://example.com/reference.png"},
            ])
        );
        assert!(body["parameters"].get("audio").is_none());
    }

    #[test]
    fn rejects_invalid_frame_and_reference_combinations() {
        let base = Url::parse("https://dashscope-intl.aliyuncs.com/compatible-mode/v1").unwrap();

        // Last frame without first frame.
        let mut only_last = base_request("wan2.7-i2v");
        only_last.frame_images = vec![FrameImage {
            url: "https://example.com/end.png".into(),
            frame_type: "last_frame".into(),
        }];
        assert!(prepare_video_request(&base, only_last, &Map::new()).is_err());

        // Mixing frames with reference images.
        let mut mixed = base_request("wan2.7-i2v");
        mixed.frame_images = vec![FrameImage {
            url: "https://example.com/start.png".into(),
            frame_type: "first_frame".into(),
        }];
        mixed.input_references = vec!["https://example.com/ref.png".into()];
        assert!(prepare_video_request(&base, mixed, &Map::new()).is_err());

        // Insecure HTTP input reference.
        let mut http_ref = base_request("wan2.7-r2v");
        http_ref.input_references = vec!["http://example.com/ref.png".into()];
        assert!(prepare_video_request(&base, http_ref, &Map::new()).is_err());
    }
}
