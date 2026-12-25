//! Video generation with Gemini Omni through the Gemini Interactions API.

use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use async_stream::try_stream;
use flashmind_types::{CompletionStream, FinishReason, StreamEvent, VideoGenRequest};
use reqwest::{Client, RequestBuilder};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep, timeout_at};
use url::Url;

use crate::http::{http_client, streaming_http_client};
use crate::image_edit::{endpoint, load_data_uri};
use crate::media_download::{DOWNLOAD_RETRY, Media, download, fetch};
use crate::video_progress::JobProgress;

const JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const POLL_INTERVAL: Duration = Duration::from_secs(5);
/// Response layout with `steps`, which this module reads.
const API_REVISION: &str = "2026-05-20";

pub(crate) struct GoogleVideo {
    pub(crate) base: Url,
    pub(crate) key: SecretString,
    pub(crate) extra: Map<String, Value>,
    pub(crate) poll_interval: Duration,
}

#[derive(Deserialize)]
struct Interaction {
    status: String,
    #[serde(default)]
    steps: Vec<Step>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize)]
struct Step {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    content: Vec<Content>,
}

#[derive(Deserialize)]
struct Content {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    mime_type: Option<String>,
    #[serde(default)]
    data: Option<String>,
    #[serde(default)]
    uri: Option<String>,
    #[serde(default)]
    text: Option<String>,
}

impl Interaction {
    fn into_video(self) -> Result<Content> {
        let mut said = String::new();
        for step in self.steps {
            if step.kind != "model_output" {
                continue;
            }
            for content in step.content {
                if content.kind == "video" {
                    return Ok(content);
                }
                said.push_str(&content.text.unwrap_or_default());
            }
        }
        let reason = self.error.map_or(said, |error| error.to_string());
        bail!("Google returned no video ({}): {reason}", self.status)
    }
}

/// Omni takes the role of each image from the prompt.
async fn body(
    client: &Client,
    request: VideoGenRequest,
    extra: &Map<String, Value>,
) -> Result<Value> {
    ensure!(
        request.generate_audio != Some(false),
        "Google video always has sound; leave the sound option out or turn it on"
    );
    ensure!(
        request.video_references.is_empty(),
        "Google video does not support reference videos here"
    );
    let mut first = None;
    let mut last = None;
    for frame in request.frame_images {
        let slot = match frame.frame_type.as_str() {
            "first_frame" => &mut first,
            "last_frame" => &mut last,
            other => bail!("unknown frame type {other}"),
        };
        ensure!(
            slot.replace(frame.url).is_none(),
            "only one {} is possible",
            frame.frame_type
        );
    }
    ensure!(
        last.is_none() || first.is_some(),
        "Google video needs a first frame when there is a last frame"
    );
    let mut prompt = request.description;
    for (role, present) in [
        (
            "The first image is the first frame of the video.",
            first.is_some(),
        ),
        (
            "The second image is the last frame of the video.",
            last.is_some(),
        ),
        (
            "The other images are references for the look of the subjects.",
            first.is_some() && !request.input_references.is_empty(),
        ),
    ] {
        if present {
            prompt.push('\n');
            prompt.push_str(role);
        }
    }
    let mut input = Vec::new();
    for url in first
        .into_iter()
        .chain(last)
        .chain(request.input_references)
    {
        let (mime_type, data) = load_data_uri(client, &url).await?;
        input.push(json!({"type": "image", "mime_type": mime_type, "data": data}));
    }
    input.push(json!({"type": "text", "text": prompt}));

    // A URI has no size limit, unlike a video inside the response.
    let mut format = json!({"type": "video", "delivery": "uri"});
    if let Some(resolution) = request.resolution {
        format["resolution"] = json!(resolution.to_ascii_lowercase());
    }
    if let Some(ratio) = request.aspect_ratio {
        format["aspect_ratio"] = json!(ratio);
    }
    if let Some(seconds) = request.duration {
        format["duration"] = json!(format!("{seconds}s"));
    }
    crate::http::add_extra_args(
        json!({"model": request.model, "input": input, "response_format": format}),
        extra,
    )
}

/// The file resource behind a download URI, which reports when it is ready.
fn file_url(download: &Url) -> Result<Url> {
    let mut url = download.clone();
    url.set_query(None);
    let path = url
        .path()
        .strip_suffix(":download")
        .context("Google returned an unexpected video URI")?
        .to_owned();
    url.set_path(&path);
    Ok(url)
}

impl GoogleVideo {
    pub(crate) fn new(base: Url, key: SecretString, extra: Map<String, Value>) -> Self {
        Self {
            base,
            key,
            extra,
            poll_interval: POLL_INTERVAL,
        }
    }

    fn authorized(&self, request: RequestBuilder) -> RequestBuilder {
        request.header("x-goog-api-key", self.key.expose_secret())
    }

    async fn file_state(&self, client: &Client, file: &Url) -> Result<String> {
        #[derive(Deserialize)]
        struct File {
            state: String,
        }
        let file: File = self
            .authorized(client.get(file.clone()))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(file.state)
    }

    pub(crate) fn generate(self, request: VideoGenRequest) -> CompletionStream {
        Box::pin(try_stream! {
            let client = http_client();
            let body = body(&client, request, &self.extra).await?;
            yield StreamEvent::ContentDelta("Generating video with Google...\n".into());

            let deadline = Instant::now() + JOB_TIMEOUT;
            // The answer comes when the video is done, so only the deadline limits the wait.
            let create = self
                .authorized(streaming_http_client().post(endpoint(&self.base, &["v1beta", "interactions"])?))
                .header("Api-Revision", API_REVISION)
                .json(&body);
            let (status, text) = timeout_at(deadline, async {
                let response = create.send().await?;
                let status = response.status();
                Ok::<_, reqwest::Error>((status, response.text().await?))
            })
            .await
            .context("Google video generation timed out. It can still finish and be charged")?
            .context("Google video request failed")?;
            if !status.is_success() {
                Err(anyhow::anyhow!("Google video generation failed ({status}): {text}"))?;
            }
            let interaction: Interaction =
                serde_json::from_str(&text).context("invalid Google video response")?;
            let video = interaction.into_video()?;
            let mime = video.mime_type.unwrap_or_else(|| "video/mp4".into());

            let media = if let Some(data) = video.data {
                fetch(&client, &format!("data:{mime};base64,{data}")).await?
            } else {
                let uri = video.uri.context("Google returned a video without data")?;
                let uri = Url::parse(&uri).context("Google returned an invalid video URI")?;
                if uri.origin() != self.base.origin() {
                    Err(anyhow::anyhow!("Google returned a video on another host"))?;
                }
                let file = file_url(&uri)?;
                let mut progress = JobProgress::new();
                loop {
                    match self.file_state(&client, &file).await {
                        Ok(state) if state == "ACTIVE" => break,
                        Ok(state) if state == "FAILED" => {
                            Err(anyhow::anyhow!("Google could not process the video"))?;
                        }
                        Ok(state) => {
                            if let Some(line) = progress.line(&state) {
                                yield StreamEvent::ContentDelta(format!("{line}\n"));
                            }
                        }
                        Err(error) => tracing::warn!(%error, "Google file poll failed"),
                    }
                    if Instant::now() > deadline {
                        Err(anyhow::anyhow!("Google did not finish the video file in time"))?;
                    }
                    sleep(self.poll_interval).await;
                }
                download(&self.authorized(client.get(uri)), DOWNLOAD_RETRY)
                    .await
                    .context("Google video download failed")?
            };
            let Media { data, .. } = media;
            yield StreamEvent::FileAttachment { filename: String::new(), media_type: mime, data };
            yield StreamEvent::Finished(FinishReason::Stop);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{files, last_error, run};
    use flashmind_types::FrameImage;

    fn request() -> VideoGenRequest {
        VideoGenRequest {
            model: "example-omni".into(),
            description: "a chair".into(),
            resolution: Some("4K".into()),
            aspect_ratio: Some("9:16".into()),
            duration: Some(8),
            generate_audio: Some(true),
            frame_images: vec![],
            input_references: vec![],
            video_references: vec![],
        }
    }

    fn start(base: Url) -> CompletionStream {
        GoogleVideo {
            poll_interval: Duration::from_millis(1),
            ..GoogleVideo::new(base, "example-key".into(), Map::new())
        }
        .generate(request())
    }

    fn interaction(content: Value) -> (u16, String) {
        let body = json!({"status": "completed", "steps": [
            {"type": "user_input", "content": [{"type": "text", "text": "a chair"}]},
            {"type": "model_output", "content": [content]},
        ]});
        (200, body.to_string())
    }

    #[tokio::test]
    async fn a_video_is_downloaded_when_its_file_is_active() {
        let (events, requests) = run(
            start,
            vec![
                interaction(json!({
                    "type": "video",
                    "mime_type": "video/mp4",
                    "uri": "{base}/v1beta/files/example:download?alt=media",
                })),
                (200, json!({"state": "PROCESSING"}).to_string()),
                (200, json!({"state": "ACTIVE"}).to_string()),
                (200, "video-data".into()),
            ],
        )
        .await;
        assert_eq!(files(&events), [("video/mp4", b"video-data".as_slice())]);
        assert!(
            requests[0]
                .headers
                .starts_with("post /v1beta/interactions ")
        );
        assert_eq!(
            requests[0].body,
            json!({
                "model": "example-omni",
                "input": [{"type": "text", "text": "a chair"}],
                "response_format": {
                    "type": "video",
                    "delivery": "uri",
                    "resolution": "4k",
                    "aspect_ratio": "9:16",
                    "duration": "8s",
                },
            })
        );
        assert!(
            requests[1]
                .headers
                .starts_with("get /v1beta/files/example ")
        );
        assert!(
            requests[3]
                .headers
                .starts_with("get /v1beta/files/example:download?alt=media ")
        );
        for request in &requests {
            assert!(request.headers.contains("x-goog-api-key: example-key"));
        }
    }

    #[tokio::test]
    async fn a_video_inside_the_response_is_accepted() {
        let content = json!({"type": "video", "mime_type": "video/mp4", "data": "YQ=="});
        let (events, _) = run(start, vec![interaction(content)]).await;
        assert_eq!(files(&events), [("video/mp4", b"a".as_slice())]);
    }

    #[tokio::test]
    async fn an_answer_without_a_video_gives_the_reason() {
        let content = json!({"type": "text", "text": "example refusal"});
        let (events, _) = run(start, vec![interaction(content)]).await;
        assert!(last_error(&events).contains("example refusal"));
        let (events, _) = run(start, vec![(429, "example limit".into())]).await;
        assert!(last_error(&events).contains("example limit"));
    }

    #[tokio::test]
    async fn frames_come_first_and_the_prompt_gives_their_roles() {
        let frame = |frame_type: &str, data: &str| FrameImage {
            url: format!("data:image/png;base64,{data}"),
            frame_type: frame_type.into(),
        };
        let request = VideoGenRequest {
            frame_images: vec![frame("last_frame", "Yg=="), frame("first_frame", "YQ==")],
            input_references: vec!["data:image/png;base64,Yw==".into()],
            ..request()
        };
        let body = body(&http_client(), request, &Map::new()).await.unwrap();
        let data: Vec<_> = (0..3).map(|i| body["input"][i]["data"].as_str()).collect();
        assert_eq!(data, [Some("YQ=="), Some("Yg=="), Some("Yw==")]);
        let prompt = body["input"][3]["text"].as_str().unwrap();
        assert!(prompt.contains("first frame") && prompt.contains("last frame"));
        assert!(prompt.contains("references"));
    }

    #[tokio::test]
    async fn options_that_google_cannot_follow_are_errors() {
        let only_last = vec![FrameImage {
            url: "data:image/png;base64,YQ==".into(),
            frame_type: "last_frame".into(),
        }];
        for request in [
            VideoGenRequest {
                generate_audio: Some(false),
                ..request()
            },
            VideoGenRequest {
                frame_images: only_last,
                ..request()
            },
        ] {
            assert!(body(&http_client(), request, &Map::new()).await.is_err());
        }
    }
}
