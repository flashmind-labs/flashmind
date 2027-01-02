use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use flashmind_types::{ModelCategory, ModelInfo, VideoGenRequest};
use serde_json::{Map, Value, json};
use url::Url;

use super::{check_extra_args, encode_url_or_base64};
use crate::fal_media::media_model;
use crate::http::add_extra_args;

const FLUX_3: &str = "flux-3-video";
const FLUX_31: &str = "flux-3.1-video";
const MAX_REFERENCE_VIDEO_BYTES: usize = 50_000_000;

pub(super) fn catalog_models() -> [ModelInfo; 2] {
    use ModelCategory::{ImageToVideo, StyleReference, VideoGeneration};
    [
        media_model(
            FLUX_31.into(),
            Some("FLUX 3.1 Video".into()),
            vec![VideoGeneration, ImageToVideo, StyleReference],
        ),
        media_model(
            FLUX_3.into(),
            Some("FLUX 3 Video".into()),
            vec![VideoGeneration, ImageToVideo],
        ),
    ]
}

pub(super) fn build_body(
    base_url: &Url,
    request: VideoGenRequest,
    extra: &Map<String, Value>,
) -> Result<Value> {
    ensure!(
        matches!(request.model.as_str(), FLUX_3 | FLUX_31),
        "BFL video generation requires {FLUX_3} or {FLUX_31}"
    );
    check_extra_args(extra)?;
    for key in ["keyframes", "start_frame", "start_video", "references"] {
        ensure!(
            !extra.contains_key(key),
            "BFL video input '{key}' must be set through the video request"
        );
    }

    ensure!(
        request.audio_references.is_empty(),
        "BFL video does not take audio input here"
    );
    let mut first_frame = None;
    let mut last_frame = None;
    for frame in request.frame_images {
        let slot = match frame.frame_type.as_str() {
            "first_frame" => &mut first_frame,
            "last_frame" => &mut last_frame,
            other => bail!("unknown BFL video frame position '{other}'"),
        };
        ensure!(slot.is_none(), "duplicate BFL video {}", frame.frame_type);
        *slot = Some(frame.url);
    }
    ensure!(
        last_frame.is_none() || first_frame.is_some(),
        "BFL requires a first frame when using a last frame"
    );

    let mut body = Map::from_iter([("prompt".into(), json!(request.description))]);
    if let Some(duration) = request.duration {
        ensure!(
            (5..=20).contains(&duration),
            "BFL video duration must be 5 to 20 seconds"
        );
        body.insert("duration".into(), json!(duration));
    }
    if let Some(aspect_ratio) = request.aspect_ratio {
        body.insert("aspect_ratio".into(), json!(aspect_ratio));
    }
    if let Some(resolution) = request.resolution {
        let tier = resolution.to_ascii_lowercase();
        let tier = match tier.as_str() {
            "720p" | "hd" => "hd",
            "1080p" | "fhd" => "fhd",
            "1440p" | "qhd" => "qhd",
            "2160p" | "4k" | "uhd" => "uhd",
            _ => bail!("BFL video resolution must be hd, fhd, qhd, or uhd"),
        };
        body.insert("resolution".into(), json!(tier));
    }

    if request.model == FLUX_3 {
        ensure!(
            request.input_references.is_empty() && request.video_references.is_empty(),
            "Use {FLUX_31} for BFL video reference images or videos"
        );
        let mode = if let Some(first_frame) = first_frame {
            let first = encode_url_or_base64(base_url, &first_frame)?;
            let keyframes = match last_frame {
                Some(last) => json!([first, encode_url_or_base64(base_url, &last)?]),
                None => json!(first),
            };
            body.insert("keyframes".into(), keyframes);
            "i2v"
        } else {
            "t2v"
        };
        body.insert("mode".into(), json!(mode));
        if let Some(audio) = request.generate_audio {
            body.insert("generate_audio".into(), json!(audio));
        }
    } else {
        ensure!(
            last_frame.is_none(),
            "Use {FLUX_3} for BFL video with a last frame"
        );
        ensure!(
            request.generate_audio != Some(false) && !extra.contains_key("generate_audio"),
            "{FLUX_31} always generates audio"
        );

        let count = request.input_references.len() + request.video_references.len();
        ensure!(count <= 8, "{FLUX_31} accepts at most 8 references");
        if let Some(first_frame) = first_frame {
            ensure!(
                count == 0,
                "{FLUX_31} cannot combine a start frame and references"
            );
            body.insert(
                "start_frame".into(),
                json!(encode_url_or_base64(base_url, &first_frame)?),
            );
        } else if count > 0 {
            let mut references = Vec::with_capacity(count);
            for image in request.input_references {
                let input = encode_url_or_base64(base_url, &image)?;
                let field = if image.starts_with("data:") {
                    "base64"
                } else {
                    "url"
                };
                references.push(json!({"type": "image", field: input}));
            }
            for video in request.video_references {
                references.push(video_reference(&video)?);
            }
            body.insert("references".into(), json!(references));
        }
    }

    add_extra_args(Value::Object(body), extra)
}

fn video_reference(value: &str) -> Result<Value> {
    if value.starts_with("data:video/") {
        let (_, encoded) = value
            .split_once(";base64,")
            .context("invalid BFL video data URL")?;
        ensure!(
            encoded.len() <= MAX_REFERENCE_VIDEO_BYTES.div_ceil(3) * 4,
            "BFL reference video exceeds 50 MB"
        );
        let bytes = STANDARD.decode(encoded).context("invalid BFL video data")?;
        ensure!(!bytes.is_empty(), "BFL reference video is empty");
        ensure!(
            bytes.len() <= MAX_REFERENCE_VIDEO_BYTES,
            "BFL reference video exceeds 50 MB"
        );
        return Ok(json!({"type": "video", "base64": value}));
    }

    let url = Url::parse(value).context("invalid BFL reference video URL")?;
    ensure!(
        matches!(url.scheme(), "http" | "https"),
        "BFL reference video URL must use HTTP or HTTPS"
    );
    Ok(json!({"type": "video", "url": value}))
}

#[cfg(test)]
mod tests {
    use flashmind_types::{FinishReason, FrameImage, LlmProvider, StreamEvent};

    use super::*;
    use crate::bfl::tests::test_provider;
    use crate::test_server::{Reply, files, last_error, run};

    fn request(model: &str) -> VideoGenRequest {
        VideoGenRequest {
            audio_references: Vec::new(),
            model: model.into(),
            description: "A paper boat drifts downstream".into(),
            resolution: None,
            aspect_ratio: None,
            duration: None,
            generate_audio: None,
            frame_images: Vec::new(),
            input_references: Vec::new(),
            video_references: Vec::new(),
        }
    }

    fn frame(position: &str, url: &str) -> FrameImage {
        FrameImage {
            frame_type: position.into(),
            url: url.into(),
        }
    }

    #[tokio::test]
    async fn flux3_pins_frames_and_downloads_mp4_without_key() {
        let mut request = request(FLUX_3);
        request.frame_images = vec![
            frame("last_frame", "https://example.com/end.jpg"),
            frame("first_frame", "data:image/png;base64,YQ=="),
        ];
        request.resolution = Some("1080p".into());
        request.aspect_ratio = Some("16:9".into());
        request.duration = Some(8);
        request.generate_audio = Some(false);
        let replies: Vec<Reply> = vec![
            (
                200,
                json!({"id": "job", "polling_url": "{base}/v1/get_result?id=job"}).to_string(),
            )
                .into(),
            (200, json!({"status": "Pending"}).to_string()).into(),
            (
                200,
                json!({"status": "Ready", "result": {"sample": "{base}/delivery"}}).to_string(),
            )
                .into(),
            (200, "application/octet-stream", "MP4DATA".to_owned()).into(),
        ];

        let (events, requests) =
            run(|base| test_provider(base).generate_video(request), replies).await;

        assert_eq!(files(&events), [("video/mp4", b"MP4DATA".as_slice())]);
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));
        assert_eq!(requests[0].line, "POST /v1/flux-3-video HTTP/1.1");
        assert_eq!(
            requests[0].body,
            json!({
                "prompt": "A paper boat drifts downstream",
                "mode": "i2v",
                "keyframes": ["YQ==", "https://example.com/end.jpg"],
                "resolution": "fhd",
                "aspect_ratio": "16:9",
                "duration": 8,
                "generate_audio": false,
            })
        );
        for request in &requests[..3] {
            assert!(request.headers.contains("x-key: example-key\r\n"));
        }
        assert_eq!(requests[3].line, "GET /delivery HTTP/1.1");
        assert!(!requests[3].headers.contains("x-key"));
    }

    #[tokio::test]
    async fn flux31_submits_typed_references() {
        let mut request = request(FLUX_31);
        request.input_references = vec!["data:image/webp;base64,YQ==".into()];
        request.video_references = vec![
            "https://example.com/motion.mp4".into(),
            "data:video/mp4;base64,Yg==".into(),
        ];
        request.generate_audio = Some(true);

        let (events, requests) = run(
            |base| test_provider(base).generate_video(request),
            vec![
                (
                    200,
                    json!({"id": "job", "polling_url": "{base}/v1/get_result?id=job"}).to_string(),
                ),
                (
                    200,
                    json!({"status": "Ready", "result": {"sample": "data:video/mp4;base64,YQ=="}})
                        .to_string(),
                ),
            ],
        )
        .await;

        assert_eq!(files(&events), [("video/mp4", b"a".as_slice())]);
        assert_eq!(requests[0].line, "POST /v1/flux-3.1-video HTTP/1.1");
        assert_eq!(
            requests[0].body,
            json!({
                "prompt": "A paper boat drifts downstream",
                "references": [
                    {"type": "image", "base64": "YQ=="},
                    {"type": "video", "url": "https://example.com/motion.mp4"},
                    {"type": "video", "base64": "data:video/mp4;base64,Yg=="}
                ],
            })
        );
    }

    #[test]
    fn both_models_support_text_and_an_opening_frame() {
        let base = Url::parse("https://api.bfl.ai").unwrap();
        let opening = "https://example.com/start.png";
        for (model, expected) in [(FLUX_3, Some("t2v")), (FLUX_31, None)] {
            let mut request = request(model);
            let extra = Map::new();
            let text_body = build_body(&base, request.clone(), &extra).unwrap();
            assert_eq!(text_body.get("mode").and_then(Value::as_str), expected);
            request.frame_images.push(frame("first_frame", opening));
            let frame_body = build_body(&base, request, &extra).unwrap();
            if model == FLUX_3 {
                assert_eq!(frame_body["mode"], "i2v");
                assert_eq!(frame_body["keyframes"], opening);
            } else {
                assert_eq!(frame_body["start_frame"], opening);
            }
        }
    }

    #[tokio::test]
    async fn flux31_rejects_mixed_frame_and_references_before_submission() {
        let mut request = request(FLUX_31);
        request
            .frame_images
            .push(frame("first_frame", "https://example.com/start.png"));
        request
            .input_references
            .push("https://example.com/reference.png".into());

        let (events, requests) = run(
            |base| test_provider(base).generate_video(request),
            Vec::<Reply>::new(),
        )
        .await;

        assert!(last_error(&events).contains("cannot combine a start frame and references"));
        assert!(requests.is_empty());
    }
}
