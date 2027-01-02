//! Video generation jobs: submit, poll and download.

use std::time::Duration;

use anyhow::{Context, ensure};
use async_stream::try_stream;
use flashmind_types::{CompletionStream, FinishReason, StreamEvent, TokenUsage, VideoGenRequest};
use reqwest::{Client, RequestBuilder};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::time::{Instant, sleep};
use url::Url;

use super::{ApiInputReference, OpenRouterProvider};
use crate::media_download::{DOWNLOAD_RETRY, download};
use crate::video_progress::{JobProgress, Poller};
use crate::wire_types::{ApiImageUrl, optional_usd};

/// Waits and limits of a video job.
#[derive(Clone, Copy)]
struct JobTiming {
    poll_interval: Duration,
    /// Guards against a job that never reaches a terminal state. OpenRouter
    /// reports its own time limit as `expired`.
    limit: Duration,
    download_retry: Duration,
}

const JOB_TIMING: JobTiming = JobTiming {
    poll_interval: Duration::from_secs(10),
    limit: Duration::from_secs(30 * 60),
    download_retry: DOWNLOAD_RETRY,
};

#[derive(Serialize)]
struct ApiVideoGenRequest {
    model: String,
    #[serde(rename = "prompt")]
    description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generate_audio: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    frame_images: Vec<ApiFrameImage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    input_references: Vec<ApiInputReference>,
}

#[derive(Serialize)]
struct ApiFrameImage {
    #[serde(rename = "type")]
    content_type: String,
    image_url: ApiImageUrl,
    frame_type: String,
}

impl From<VideoGenRequest> for ApiVideoGenRequest {
    fn from(r: VideoGenRequest) -> Self {
        Self {
            model: r.model,
            description: r.description,
            resolution: r.resolution,
            aspect_ratio: r.aspect_ratio,
            duration: r.duration,
            generate_audio: r.generate_audio,
            frame_images: r
                .frame_images
                .into_iter()
                .map(|f| ApiFrameImage {
                    content_type: "image_url".into(),
                    image_url: ApiImageUrl { url: f.url },
                    frame_type: f.frame_type,
                })
                .collect(),
            input_references: r
                .input_references
                .into_iter()
                .map(|url| ApiInputReference::Image {
                    image_url: ApiImageUrl { url },
                })
                .chain(
                    r.video_references
                        .into_iter()
                        .map(|url| ApiInputReference::Video {
                            video_url: ApiImageUrl { url },
                        }),
                )
                .chain(
                    r.audio_references
                        .into_iter()
                        .map(|url| ApiInputReference::Audio {
                            audio_url: ApiImageUrl { url },
                        }),
                )
                .collect(),
        }
    }
}

#[derive(Deserialize)]
struct SubmitResponse {
    id: Option<String>,
    error: Option<Value>,
}

#[derive(Deserialize)]
struct PollResponse {
    status: JobStatus,
    #[serde(default)]
    unsigned_urls: Option<Vec<String>>,
    #[serde(default)]
    error: Option<Value>,
    #[serde(default)]
    usage: Option<JobUsage>,
}

#[derive(Deserialize)]
struct JobUsage {
    #[serde(default, deserialize_with = "optional_usd")]
    cost: Option<Decimal>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, strum::Display)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
enum JobStatus {
    Completed,
    Failed,
    Cancelled,
    Expired,
    /// Any state in which the job still runs.
    #[serde(untagged)]
    #[strum(to_string = "{0}")]
    Running(String),
}

/// OpenRouter sends errors as text or as an object with a message.
fn error_text(error: &Value) -> String {
    match error
        .as_str()
        .or_else(|| error.get("message").and_then(Value::as_str))
    {
        Some(text) => text.to_owned(),
        None => error.to_string(),
    }
}

/// Request for the finished video. Only OpenRouter's own URLs get the API key.
fn video_download_request(
    client: &Client,
    api_key: &str,
    job_url: &Url,
    video_url: Option<&str>,
) -> anyhow::Result<RequestBuilder> {
    let url = match video_url {
        Some(raw) => Url::parse(raw).map_err(|_| anyhow::anyhow!("invalid video download URL"))?,
        None => child_url(job_url, "content")?,
    };
    if url.origin() == job_url.origin() {
        return Ok(client.get(url).bearer_auth(api_key));
    }
    ensure!(url.scheme() == "https", "video download URL must use HTTPS");
    Ok(client.get(url))
}

fn child_url(base: &Url, segment: &str) -> anyhow::Result<Url> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|_| anyhow::anyhow!("invalid video API URL"))?
        .push(segment);
    Ok(url)
}

impl OpenRouterProvider {
    pub(super) fn video_stream(&self, request: VideoGenRequest) -> CompletionStream {
        self.video_job(request, JOB_TIMING)
    }

    fn video_job(&self, request: VideoGenRequest, timing: JobTiming) -> CompletionStream {
        let client = self.client.clone();
        let api_key = self.api_key.clone();
        let videos_url = self.videos_url();
        let extra_args = self.extra_args.clone();

        Box::pin(try_stream! {
            let videos_url = Url::parse(&videos_url).context("invalid video API URL")?;
            let body = serde_json::to_value(ApiVideoGenRequest::from(request))?;
            let body = crate::http::add_extra_args(body, &extra_args)?;

            yield StreamEvent::ContentDelta("Submitting video generation job...\n".into());

            let response = client
                .post(videos_url.clone())
                .bearer_auth(&api_key)
                .json(&body)
                .send()
                .await
                .context("Video generation request failed")?;
            let status = response.status();
            let text = response
                .text()
                .await
                .context("Cannot read the video job response")?;
            if !status.is_success() {
                Err(anyhow::anyhow!("Video generation API error ({status}): {text}"))?;
            }
            let job: SubmitResponse = serde_json::from_str(&text)
                .with_context(|| format!("Failed to parse video job response: {text}"))?;
            if let Some(error) = job.error {
                Err(anyhow::anyhow!("Video generation API error: {}", error_text(&error)))?;
            }
            let job_id = job
                .id
                .with_context(|| format!("Video generation response missing job ID. Body: {text}"))?;
            let job_url = child_url(&videos_url, &job_id)?;

            yield StreamEvent::ContentDelta(format!("Video job submitted: {job_id}\n"));

            let deadline = Instant::now() + timing.limit;
            let mut progress = JobProgress::new();
            let mut poller = Poller::default();
            let finished = loop {
                sleep(timing.poll_interval).await;
                if Instant::now() > deadline {
                    Err(anyhow::anyhow!(
                        "Stopped waiting for video job {job_id} after {} minutes. \
                         The job can still finish and be charged; see https://openrouter.ai/activity",
                        timing.limit.as_secs() / 60
                    ))?;
                }
                let request = client.get(job_url.clone()).bearer_auth(&api_key);
                match poller.poll(request, &job_id).await? {
                    Some(PollResponse { status: JobStatus::Running(status), .. }) => {
                        if let Some(line) = progress.line(&status) {
                            yield StreamEvent::ContentDelta(format!("{line}\n"));
                        }
                    }
                    Some(finished) => break finished,
                    None => {}
                }
            };

            // Before the download, so that a failed download still reports the charge.
            if let Some(cost) = finished.usage.and_then(|usage| usage.cost) {
                yield StreamEvent::Usage(TokenUsage {
                    billed_usd: Some(cost),
                    ..Default::default()
                });
            }
            if finished.status != JobStatus::Completed {
                let reason = finished
                    .error
                    .filter(|error| !error.is_null())
                    .map_or_else(|| "no reason given".into(), |error| error_text(&error));
                Err(anyhow::anyhow!("Video generation {}: {reason}", finished.status))?;
            }

            let video_url = finished.unsigned_urls.unwrap_or_default().into_iter().next();
            let request =
                video_download_request(&client, &api_key, &job_url, video_url.as_deref())?;
            yield StreamEvent::ContentDelta("Downloading video...\n".into());
            let video = download(&request, timing.download_retry)
                .await
                .with_context(|| format!("Video download failed for finished job {job_id}"))?;
            let media_type = video.media_type.unwrap_or_else(|| "video/mp4".into());
            let ext = media_type.split('/').next_back().unwrap_or("mp4");
            yield StreamEvent::FileAttachment {
                filename: format!("generated_video.{ext}"),
                media_type,
                data: video.data,
            };
            yield StreamEvent::Finished(FinishReason::Stop);
        })
    }
}

#[cfg(test)]
mod tests {
    use reqwest::header;
    use serde_json::json;

    use super::*;
    use crate::test_server::{self, Request, files, last_error};

    const TIMING: JobTiming = JobTiming {
        poll_interval: Duration::from_millis(1),
        limit: Duration::from_secs(30),
        download_retry: Duration::from_millis(1),
    };

    fn request() -> VideoGenRequest {
        VideoGenRequest {
            audio_references: Vec::new(),
            model: "example/model".into(),
            description: "a chair".into(),
            resolution: None,
            aspect_ratio: None,
            duration: Some(4),
            generate_audio: None,
            frame_images: vec![],
            input_references: vec![],
            video_references: vec![],
        }
    }

    async fn run(
        timing: JobTiming,
        replies: Vec<(u16, String)>,
    ) -> (Vec<anyhow::Result<StreamEvent>>, Vec<Request>) {
        let start = |mut base: Url| {
            base.set_path("/api/v1");
            OpenRouterProvider::new("example-key".to_owned())
                .with_base_url(base)
                .video_job(request(), timing)
        };
        test_server::run(start, replies).await
    }

    fn submitted() -> (u16, String) {
        (
            202,
            json!({"id": "example-job", "status": "pending"}).to_string(),
        )
    }

    fn completed() -> (u16, String) {
        let body = json!({
            "id": "example-job",
            "status": "completed",
            "unsigned_urls": ["{base}/api/v1/videos/example-job/content?index=0"],
            "usage": {"cost": 0.25, "is_byok": false},
        });
        (200, body.to_string())
    }

    fn billed(events: &[anyhow::Result<StreamEvent>]) -> Option<Decimal> {
        events.iter().find_map(|event| match event {
            Ok(StreamEvent::Usage(usage)) => usage.billed_usd,
            _ => None,
        })
    }

    #[tokio::test]
    async fn a_finished_job_reports_its_cost_and_downloads_with_the_key() {
        let (events, requests) = run(
            TIMING,
            vec![
                submitted(),
                (
                    200,
                    json!({"id": "example-job", "status": "in_progress"}).to_string(),
                ),
                completed(),
                (503, "busy".into()),
                (200, "video-data".into()),
            ],
        )
        .await;
        assert_eq!(billed(&events), Some("0.25".parse().unwrap()));
        assert_eq!(files(&events), [("video/mp4", b"video-data".as_slice())]);
        assert!(matches!(events.last(), Some(Ok(StreamEvent::Finished(_)))));
        assert!(requests[0].headers.starts_with("post /api/v1/videos "));
        assert!(
            requests[1]
                .headers
                .starts_with("get /api/v1/videos/example-job ")
        );
        let download = &requests.last().unwrap().headers;
        assert!(download.starts_with("get /api/v1/videos/example-job/content?index=0 "));
        assert!(download.contains("authorization: bearer example-key"));
    }

    #[tokio::test]
    async fn a_failed_download_still_reports_the_cost() {
        let (events, _) = run(TIMING, vec![submitted(), completed(), (410, String::new())]).await;
        assert_eq!(billed(&events), Some("0.25".parse().unwrap()));
        assert!(last_error(&events).contains("example-job"));
    }

    #[tokio::test]
    async fn every_unsuccessful_end_stops_the_job_with_its_reason() {
        for status in ["failed", "cancelled", "expired"] {
            for error in [
                json!("example reason"),
                json!({"message": "example reason"}),
            ] {
                let end = json!({"id": "example-job", "status": status, "error": error});
                let (events, _) = run(TIMING, vec![submitted(), (200, end.to_string())]).await;
                let error = last_error(&events);
                assert!(
                    error.contains(status) && error.contains("example reason"),
                    "{error}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_job_past_the_limit_names_the_job_that_can_still_be_charged() {
        let timing = JobTiming {
            limit: Duration::ZERO,
            ..TIMING
        };
        let (events, _) = run(timing, vec![submitted()]).await;
        let error = last_error(&events);
        assert!(
            error.contains("example-job") && error.contains("charged"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn polls_end_when_the_provider_keeps_refusing_them() {
        let refused = || (404, String::new());
        let (events, _) = run(
            TIMING,
            vec![
                submitted(),
                refused(),
                refused(),
                (503, String::new()),
                refused(),
                refused(),
                refused(),
            ],
        )
        .await;
        let error = last_error(&events);
        assert!(
            error.contains("example-job") && error.contains("404"),
            "{error}"
        );
    }

    #[test]
    fn only_the_api_origin_gets_the_key() {
        let client = Client::new();
        let job = Url::parse("https://openrouter.ai/api/v1/videos/example-job").unwrap();
        for (url, has_key) in [
            (None, true),
            (
                Some("https://openrouter.ai/api/v1/videos/example-job/content?index=0"),
                true,
            ),
            (Some("https://example.com/video.mp4"), false),
        ] {
            let request = video_download_request(&client, "example-key", &job, url)
                .unwrap()
                .build()
                .unwrap();
            assert_eq!(
                request.headers().contains_key(header::AUTHORIZATION),
                has_key,
                "{url:?}"
            );
        }
        for url in [
            "http://example.com/video.mp4",
            "http://openrouter.ai/video.mp4",
        ] {
            assert!(video_download_request(&client, "example-key", &job, Some(url)).is_err());
        }
    }

    #[test]
    fn video_requests_include_image_video_and_audio_references() {
        let request = VideoGenRequest {
            audio_references: vec!["https://example.com/song.mp3".into()],
            model: "example/model".into(),
            description: "example".into(),
            resolution: Some("720p".into()),
            aspect_ratio: Some("16:9".into()),
            duration: Some(6),
            generate_audio: Some(false),
            frame_images: vec![flashmind_types::FrameImage {
                url: "https://example.com/frame.png".into(),
                frame_type: "first_frame".into(),
            }],
            input_references: vec!["https://example.com/image.png".into()],
            video_references: vec!["https://example.com/video.mp4".into()],
        };
        let body = serde_json::to_value(ApiVideoGenRequest::from(request)).unwrap();
        assert_eq!(body["model"], "example/model");
        assert_eq!(body["prompt"], "example");
        assert_eq!(body["resolution"], "720p");
        assert_eq!(body["aspect_ratio"], "16:9");
        assert_eq!(body["duration"], 6);
        assert_eq!(body["generate_audio"], false);
        assert_eq!(body["frame_images"][0]["type"], "image_url");
        assert_eq!(
            body["frame_images"][0]["image_url"]["url"],
            "https://example.com/frame.png"
        );
        assert_eq!(body["frame_images"][0]["frame_type"], "first_frame");
        assert_eq!(body["input_references"][0]["type"], "image_url");
        assert_eq!(
            body["input_references"][0]["image_url"]["url"],
            "https://example.com/image.png"
        );
        assert_eq!(body["input_references"][1]["type"], "video_url");
        assert_eq!(
            body["input_references"][1]["video_url"]["url"],
            "https://example.com/video.mp4"
        );
        assert_eq!(body["input_references"][2]["type"], "audio_url");
        assert_eq!(
            body["input_references"][2]["audio_url"]["url"],
            "https://example.com/song.mp3"
        );
    }
}
