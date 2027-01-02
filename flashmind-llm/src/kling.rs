//! Direct image, video and speech generation through the Kling AI REST API.

mod image;
mod speech;

use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use async_stream::try_stream;
use async_trait::async_trait;
use flashmind_types::{
    CompletionRequest, CompletionStream, FinishReason, ImageEditRequest, ImageGenRequest,
    LlmProvider, ModelCategory, ModelInfo, Provider, StreamEvent, TtsRequest, VideoGenRequest,
    VideoModelCapabilities, Voice,
};
use reqwest::{Client, RequestBuilder};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep};
use url::Url;

use crate::fal_media::media_model;
use crate::http::{add_extra_args, http_client};
use crate::media_download::{DOWNLOAD_RETRY, Media, data_image, download, endpoint, fetch};
use crate::video_progress::{JobProgress, Poller};

const DEFAULT_BASE_URL: &str = "https://api-singapore.klingai.com/";
const POLL_INTERVAL: Duration = Duration::from_secs(5);
const JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const PREVIEW45_MAX_REFERENCE_IMAGES: u32 = 9;
/// Frames and references together.
const OMNI4_MAX_IMAGES: u32 = 10;
const OMNI3_MAX_REFERENCE_IMAGES: u32 = 7;

const RATIOS_LEGACY: &[&str] = &["16:9", "9:16", "1:1"];
const RATIOS_WIDE: &[&str] = &["21:9", "16:9", "9:16", "1:1", "4:3", "3:4"];
const RATIOS_ADAPTIVE: &[&str] = &["21:9", "16:9", "9:16", "1:1", "4:3", "3:4", "adaptive"];

/// Direct Kling AI image, video and speech generation provider.
pub struct KlingProvider {
    client: Client,
    key: SecretString,
    base_url: Url,
    extra: Map<String, Value>,
    poll_interval: Duration,
}

impl KlingProvider {
    /// Create a Kling provider, optionally overriding the API base URL.
    pub fn new(
        key: impl Into<SecretString>,
        base_url: Option<Url>,
        extra: Map<String, Value>,
    ) -> Result<Self> {
        let base_url = match base_url {
            Some(url) => url,
            None => Url::parse(DEFAULT_BASE_URL)?,
        };
        Ok(Self {
            client: http_client(),
            key: key.into(),
            base_url,
            extra,
            poll_interval: POLL_INTERVAL,
        })
    }
}

#[async_trait]
impl LlmProvider for KlingProvider {
    fn name(&self) -> &str {
        "kling"
    }

    fn provider(&self) -> Provider {
        Provider::Custom("kling".into())
    }

    fn complete(&self, _request: CompletionRequest) -> CompletionStream {
        Box::pin(futures_util::stream::once(async {
            Err(anyhow::anyhow!(
                "Kling only supports image, video and speech generation"
            ))
        }))
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        Some(
            MODELS
                .iter()
                .map(|spec| {
                    let mut model = media_model(
                        spec.slug.to_owned(),
                        Some(spec.display_name.to_owned()),
                        vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
                    );
                    image::add_capabilities(&mut model);
                    model.video = spec.video_capabilities();
                    model
                })
                .chain(std::iter::once(speech::model()))
                .collect(),
        )
    }

    async fn list_voices(&self, model: &str) -> Option<Vec<Voice>> {
        speech::list_voices(model)
    }

    fn text_to_speech(&self, request: TtsRequest) -> CompletionStream {
        speech::generate(self, request)
    }

    fn generate_video(&self, request: VideoGenRequest) -> CompletionStream {
        self.generate_media(build_request(request, &self.extra), "video", "video/mp4")
    }

    fn generate_image(&self, request: ImageGenRequest) -> CompletionStream {
        self.generate_media(image::prepare(request, &self.extra), "image", "image/png")
    }

    fn edit_image(&self, mut request: ImageEditRequest) -> CompletionStream {
        let edit_boxes = std::mem::take(&mut request.edit_boxes);
        let base_image = request.images.first().cloned();
        let output_format = request.output_format;
        let inner = {
            self.generate_media(
                image::prepare_edit(request, &self.extra),
                "image",
                "image/png",
            )
        };
        crate::image_edit::with_edit_boxes(
            self.client.clone(),
            base_image,
            edit_boxes,
            output_format,
            inner,
        )
    }
}

impl KlingProvider {
    fn generate_media(
        &self,
        prepared: Result<PreparedRequest>,
        kind: &'static str,
        fallback_media_type: &'static str,
    ) -> CompletionStream {
        let client = self.client.clone();
        let key = self.key.clone();
        let base_url = self.base_url.clone();
        let poll_interval = self.poll_interval;
        let retry_delay = DOWNLOAD_RETRY.min(poll_interval.max(Duration::from_millis(1)));

        Box::pin(try_stream! {
            let prepared = prepared?;
            let submit_url = endpoint(&base_url, &[prepared.route, prepared.slug])?;
            let response = authorized(client.post(submit_url), &key)
                .json(&prepared.body)
                .send()
                .await
                .context("Kling submit request failed")?;
            let status = response.status();
            let text = response
                .text()
                .await
                .context("cannot read Kling submit response")?;
            if !status.is_success() {
                let detail = parse_error_detail(&text);
                let detail = detail.as_deref().unwrap_or(&text);
                Err(anyhow::anyhow!("Kling submit failed ({status}): {detail}"))?;
            }
            let envelope: Envelope<CreatedTask> =
                serde_json::from_str(&text).context("invalid Kling submit response")?;
            if envelope.code != 0 {
                Err(anyhow::anyhow!(
                    "Kling submit failed (code {}): {}",
                    envelope.code,
                    envelope.message
                ))?;
            }
            let created = envelope
                .data
                .context("Kling submit response missing task data")?;
            if created.id.is_empty() {
                Err(anyhow::anyhow!("Kling submit response returned an empty task ID"))?;
            }
            if created.status == "failed" {
                Err(anyhow::anyhow!("Kling job {} failed on submit", created.id))?;
            }
            yield StreamEvent::ContentDelta(format!("Kling job submitted: {}\n", created.id));

            let mut poll_url = endpoint(&base_url, &["tasks"])?;
            poll_url
                .query_pairs_mut()
                .append_pair("task_ids", &created.id);

            let deadline = Instant::now() + JOB_TIMEOUT;
            let mut progress = JobProgress::new();
            let mut poller = Poller::default();
            let urls = loop {
                sleep(poll_interval).await;
                if Instant::now() > deadline {
                    Err(anyhow::anyhow!(
                        "Stopped waiting for Kling job {} after {} minutes. It can still finish and be charged",
                        created.id,
                        JOB_TIMEOUT.as_secs() / 60
                    ))?;
                }
                let poll = authorized(client.get(poll_url.clone()), &key);
                let Some(reply) = poller
                    .poll::<Envelope<Vec<TaskStatus>>>(poll, &created.id)
                    .await?
                else {
                    continue;
                };
                if reply.code != 0 {
                    Err(anyhow::anyhow!(
                        "Kling status query for job {} failed (code {}): {}",
                        created.id,
                        reply.code,
                        reply.message
                    ))?;
                }
                let tasks = reply.data.unwrap_or_default();
                let task = tasks
                    .iter()
                    .find(|item| item.id == created.id)
                    .or_else(|| tasks.first())
                    .with_context(|| format!("Kling returned no status for job {}", created.id))?;
                match task.status.as_str() {
                    "succeeded" | "succeed" => {
                        let urls: Vec<String> = task
                            .outputs
                            .iter()
                            .filter(|item| item.kind.is_empty() || item.kind == kind)
                            .filter_map(|item| item.url.as_deref())
                            .filter(|url| !url.is_empty())
                            .map(str::to_owned)
                            .collect();
                        if urls.is_empty() {
                            Err(anyhow::anyhow!(
                                "Kling job {} succeeded without a {kind} URL",
                                created.id
                            ))?;
                        }
                        break urls;
                    }
                    "failed" => {
                        let reason = if task.message.trim().is_empty() {
                            "task failed"
                        } else {
                            task.message.trim()
                        };
                        Err(anyhow::anyhow!("Kling job {} failed: {reason}", created.id))?;
                    }
                    "submitted" | "processing" => {
                        if let Some(line) = progress.line(&task.status) {
                            yield StreamEvent::ContentDelta(format!("{line}\n"));
                        }
                    }
                    other => {
                        Err(anyhow::anyhow!(
                            "unknown Kling status for job {}: {other}",
                            created.id
                        ))?;
                    }
                }
            };

            for url in urls {
                let media = download_output(&client, &base_url, &url, retry_delay)
                    .await
                    .with_context(|| {
                        format!("download failed for finished Kling job {}", created.id)
                    })?;
                yield StreamEvent::FileAttachment {
                    filename: String::new(),
                    media_type: media.media_type.unwrap_or_else(|| fallback_media_type.into()),
                    data: media.data,
                };
            }
            yield StreamEvent::Finished(FinishReason::Stop);
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RouteSupport {
    /// Text-to-video and first/last-frame image-to-video only.
    Standard,
    /// Text-to-video, plus image-to-video supporting either first/last frame or 1..=9 reference images.
    Preview45,
    /// Text-to-video, image-to-video and Omni video (`refer_image` and `feature_video`).
    StandardAndOmni,
    /// Single `/omni-video/{slug}` endpoint handling text, frames, reference images and reference videos.
    OmniOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DurationRule {
    Range { min: u32, max: u32 },
    FixedFiveOrTen,
}

impl DurationRule {
    fn accepts(self, seconds: u32) -> bool {
        match self {
            Self::Range { min, max } => (min..=max).contains(&seconds),
            Self::FixedFiveOrTen => matches!(seconds, 5 | 10),
        }
    }

    fn describe(self) -> String {
        match self {
            Self::Range { min, max } => format!("{min}..={max}s"),
            Self::FixedFiveOrTen => "5s or 10s".into(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AudioRule {
    /// Model always generates audio; `generate_audio: Some(false)` is unsupported.
    AlwaysOn,
    /// Model outputs silent video only; `generate_audio: Some(true)` is unsupported.
    SilentOnly,
    /// `settings.audio` accepts `"native"` or `"off"`.
    NativeOrOff,
    /// `settings.audio` accepts `"original"` (with reference video) or `"off"`.
    OriginalOrOff,
}

struct ModelSpec {
    slug: &'static str,
    aliases: &'static [&'static str],
    display_name: &'static str,
    routes: RouteSupport,
    resolutions: &'static [&'static str],
    durations: DurationRule,
    text_ratios: &'static [&'static str],
    omni_ratios: &'static [&'static str],
    supports_last_frame: bool,
    audio: AudioRule,
}

const MODELS: &[ModelSpec] = &[
    ModelSpec {
        slug: "kling-4.5-preview",
        aliases: &[],
        display_name: "Kling 4.5 Preview",
        routes: RouteSupport::Preview45,
        resolutions: &["480p", "1080p"],
        durations: DurationRule::Range { min: 3, max: 45 },
        text_ratios: RATIOS_ADAPTIVE,
        omni_ratios: RATIOS_ADAPTIVE,
        supports_last_frame: true,
        audio: AudioRule::AlwaysOn,
    },
    ModelSpec {
        slug: "kling-4.0",
        aliases: &[],
        display_name: "Kling 4.0",
        routes: RouteSupport::StandardAndOmni,
        resolutions: &["720p", "1080p", "4k"],
        durations: DurationRule::Range { min: 3, max: 30 },
        text_ratios: RATIOS_WIDE,
        omni_ratios: RATIOS_ADAPTIVE,
        supports_last_frame: true,
        audio: AudioRule::AlwaysOn,
    },
    ModelSpec {
        slug: "kling-4.0-flash",
        aliases: &[],
        display_name: "Kling 4.0 Flash",
        routes: RouteSupport::StandardAndOmni,
        resolutions: &["720p"],
        durations: DurationRule::Range { min: 3, max: 20 },
        text_ratios: RATIOS_WIDE,
        omni_ratios: RATIOS_ADAPTIVE,
        supports_last_frame: false,
        audio: AudioRule::AlwaysOn,
    },
    ModelSpec {
        slug: "kling-3.0-turbo",
        aliases: &[],
        display_name: "Kling 3.0 Turbo",
        routes: RouteSupport::Standard,
        resolutions: &["720p", "1080p"],
        durations: DurationRule::Range { min: 3, max: 15 },
        text_ratios: RATIOS_LEGACY,
        omni_ratios: RATIOS_LEGACY,
        supports_last_frame: true,
        audio: AudioRule::SilentOnly,
    },
    ModelSpec {
        slug: "kling-3.0",
        aliases: &["kling-v3"],
        display_name: "Kling 3.0",
        routes: RouteSupport::Standard,
        resolutions: &["720p", "1080p", "4k"],
        durations: DurationRule::Range { min: 3, max: 15 },
        text_ratios: RATIOS_LEGACY,
        omni_ratios: RATIOS_LEGACY,
        supports_last_frame: true,
        audio: AudioRule::NativeOrOff,
    },
    ModelSpec {
        slug: "kling-3.0-omni",
        aliases: &["kling-v3-omni"],
        display_name: "Kling 3.0 Omni",
        routes: RouteSupport::OmniOnly,
        resolutions: &["720p", "1080p", "4k"],
        durations: DurationRule::Range { min: 3, max: 15 },
        text_ratios: RATIOS_LEGACY,
        omni_ratios: RATIOS_LEGACY,
        supports_last_frame: true,
        audio: AudioRule::NativeOrOff,
    },
    ModelSpec {
        slug: "kling-o1",
        aliases: &["kling-video-o1"],
        display_name: "Kling O1",
        routes: RouteSupport::OmniOnly,
        resolutions: &["720p", "1080p"],
        durations: DurationRule::Range { min: 3, max: 10 },
        text_ratios: RATIOS_LEGACY,
        omni_ratios: RATIOS_LEGACY,
        supports_last_frame: true,
        audio: AudioRule::OriginalOrOff,
    },
    ModelSpec {
        slug: "kling-2.6",
        aliases: &["kling-v2-6"],
        display_name: "Kling 2.6",
        routes: RouteSupport::Standard,
        resolutions: &["720p", "1080p"],
        durations: DurationRule::FixedFiveOrTen,
        text_ratios: RATIOS_LEGACY,
        omni_ratios: RATIOS_LEGACY,
        supports_last_frame: true,
        audio: AudioRule::NativeOrOff,
    },
    ModelSpec {
        slug: "kling-2.5-turbo",
        aliases: &["kling-v2-5-turbo"],
        display_name: "Kling 2.5 Turbo",
        routes: RouteSupport::Standard,
        resolutions: &["720p", "1080p"],
        durations: DurationRule::FixedFiveOrTen,
        text_ratios: RATIOS_LEGACY,
        omni_ratios: RATIOS_LEGACY,
        supports_last_frame: true,
        audio: AudioRule::SilentOnly,
    },
];

impl ModelSpec {
    fn video_capabilities(&self) -> VideoModelCapabilities {
        let max_reference_images = match self.routes {
            RouteSupport::Standard => None,
            RouteSupport::Preview45 => Some(PREVIEW45_MAX_REFERENCE_IMAGES),
            RouteSupport::StandardAndOmni => Some(OMNI4_MAX_IMAGES),
            RouteSupport::OmniOnly => Some(OMNI3_MAX_REFERENCE_IMAGES),
        };
        VideoModelCapabilities {
            first_frame: Some(true),
            reference_images: Some(max_reference_images.is_some()),
            max_reference_images,
            // Kling takes stored voice profiles, not audio files.
            audio_references: Some(false),
        }
    }

    fn lookup(name: &str) -> Result<&'static Self> {
        MODELS
            .iter()
            .find(|spec| spec.slug == name || spec.aliases.contains(&name))
            .with_context(|| {
                let known: Vec<&str> = MODELS.iter().map(|spec| spec.slug).collect();
                format!(
                    "unknown Kling model '{name}'. Supported models: {}",
                    known.join(", ")
                )
            })
    }
}

struct PreparedRequest {
    route: &'static str,
    slug: &'static str,
    body: Value,
}

#[derive(Deserialize)]
struct Envelope<T> {
    code: i32,
    #[serde(default)]
    message: String,
    data: Option<T>,
}

#[derive(Deserialize)]
struct CreatedTask {
    id: String,
    #[serde(default)]
    status: String,
}

#[derive(Deserialize)]
struct TaskStatus {
    id: String,
    status: String,
    #[serde(default)]
    message: String,
    #[serde(default)]
    outputs: Vec<TaskOutput>,
}

#[derive(Deserialize)]
struct TaskOutput {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    url: Option<String>,
}

fn authorized(request: RequestBuilder, key: &SecretString) -> RequestBuilder {
    request.bearer_auth(key.expose_secret())
}

fn parse_error_detail(text: &str) -> Option<String> {
    let envelope: Envelope<Value> = serde_json::from_str(text).ok()?;
    (!envelope.message.is_empty()).then(|| format!("code {}: {}", envelope.code, envelope.message))
}

/// Kling expects either an HTTPS URL or a raw Base64 payload without a `data:` prefix.
fn encode_image_input(value: &str) -> Result<String> {
    if value.starts_with("data:") {
        let image = data_image(value)?;
        ensure!(
            matches!(image.media_type.as_str(), "image/png" | "image/jpeg"),
            "Kling images must be PNG or JPEG, got {}",
            image.media_type
        );
        let (_, encoded) = value.split_once(',').context("invalid image data URL")?;
        return Ok(encoded.to_owned());
    }
    let url = Url::parse(value).context("invalid image URL")?;
    ensure!(url.scheme() == "https", "image URL must use HTTPS");
    Ok(value.to_owned())
}

fn encode_video_input(value: &str) -> Result<String> {
    if value.starts_with("data:") {
        bail!("Kling reference videos must be HTTPS URLs, not local files or data URLs");
    }
    let url = Url::parse(value).context("invalid reference video URL")?;
    ensure!(
        url.scheme() == "https",
        "reference video URL must use HTTPS"
    );
    Ok(value.to_owned())
}

fn build_request(request: VideoGenRequest, extra: &Map<String, Value>) -> Result<PreparedRequest> {
    let spec = ModelSpec::lookup(&request.model)?;
    ensure!(
        !request.description.trim().is_empty(),
        "video description cannot be empty"
    );

    ensure!(
        request.audio_references.is_empty(),
        "Kling does not take audio files as video input"
    );

    let mut first_frame = None;
    let mut last_frame = None;
    for frame in request.frame_images {
        let encoded = encode_image_input(&frame.url)?;
        let slot = match frame.frame_type.as_str() {
            "first_frame" => &mut first_frame,
            "last_frame" => &mut last_frame,
            other => bail!("unknown frame type '{other}'"),
        };
        ensure!(
            slot.replace(encoded).is_none(),
            "only one {} is supported",
            frame.frame_type
        );
    }
    ensure!(
        last_frame.is_none() || first_frame.is_some(),
        "Kling requires a first frame when a last frame is provided"
    );
    if last_frame.is_some() {
        ensure!(
            spec.supports_last_frame,
            "Kling model {} does not support a last frame",
            spec.slug
        );
    }

    let references: Vec<String> = request
        .input_references
        .iter()
        .map(|url| encode_image_input(url))
        .collect::<Result<_>>()?;
    let videos: Vec<String> = request
        .video_references
        .iter()
        .map(|url| encode_video_input(url))
        .collect::<Result<_>>()?;

    let has_frames = first_frame.is_some();
    let has_refs = !references.is_empty();
    let has_videos = !videos.is_empty();

    let route = match spec.routes {
        RouteSupport::OmniOnly => "omni-video",
        RouteSupport::StandardAndOmni => {
            if has_refs || has_videos {
                "omni-video"
            } else if has_frames {
                "image-to-video"
            } else {
                "text-to-video"
            }
        }
        RouteSupport::Preview45 => {
            ensure!(
                !has_videos,
                "Kling model {} does not support reference videos; use kling:kling-4.0, kling:kling-4.0-flash, kling:kling-3.0-omni or kling:kling-o1",
                spec.slug
            );
            ensure!(
                !(has_frames && has_refs),
                "Kling model {} cannot combine first/last frames with reference images",
                spec.slug
            );
            ensure!(
                references.len() <= PREVIEW45_MAX_REFERENCE_IMAGES as usize,
                "Kling model {} supports at most {PREVIEW45_MAX_REFERENCE_IMAGES} reference images",
                spec.slug
            );
            if has_frames || has_refs {
                "image-to-video"
            } else {
                "text-to-video"
            }
        }
        RouteSupport::Standard => {
            ensure!(
                !has_refs && !has_videos,
                "Kling model {} does not support reference images or videos; use kling:kling-4.0, kling:kling-4.0-flash, kling:kling-3.0-omni or kling:kling-o1",
                spec.slug
            );
            if has_frames {
                "image-to-video"
            } else {
                "text-to-video"
            }
        }
    };

    if route == "omni-video" {
        validate_omni_limits(
            spec,
            first_frame.is_some(),
            last_frame.is_some(),
            references.len(),
            videos.len(),
        )?;
    }

    let mut settings = Map::new();

    if let Some(raw_resolution) = request.resolution.as_deref() {
        let normalized = raw_resolution.to_ascii_lowercase();
        ensure!(
            spec.resolutions.contains(&normalized.as_str()),
            "Kling model {} does not support resolution '{raw_resolution}'. Supported: {}",
            spec.slug,
            spec.resolutions.join(", ")
        );
        if matches!(spec.slug, "kling-2.5-turbo" | "kling-2.6")
            && last_frame.is_some()
            && normalized != "1080p"
        {
            bail!(
                "Kling model {} requires 1080p resolution when a last frame is provided",
                spec.slug
            );
        }
        if spec.slug == "kling-2.6" && normalized == "720p" && request.generate_audio == Some(true)
        {
            bail!("Kling model kling-2.6 supports generated audio only at 1080p");
        }
        settings.insert("resolution".into(), json!(normalized));
    }

    if let Some(seconds) = request.duration {
        ensure!(
            spec.durations.accepts(seconds),
            "Kling model {} does not support duration {seconds}s. Supported: {}",
            spec.slug,
            spec.durations.describe()
        );
        if spec.slug == "kling-o1"
            && first_frame.is_some()
            && !has_refs
            && !has_videos
            && !matches!(seconds, 5 | 10)
        {
            bail!(
                "Kling model kling-o1 supports only 5s or 10s when using a first frame without reference images or videos"
            );
        }
        settings.insert("duration".into(), json!(seconds));
    }

    if let Some(ratio) = request.aspect_ratio.as_deref() {
        if route == "image-to-video" && has_frames {
            bail!(
                "Kling image-to-video uses the aspect ratio of the first frame; omit --aspect-ratio"
            );
        }
        let allowed =
            if route == "omni-video" || (spec.routes == RouteSupport::Preview45 && has_refs) {
                spec.omni_ratios
            } else {
                spec.text_ratios
            };
        ensure!(
            allowed.contains(&ratio),
            "Kling model {} does not support aspect ratio '{ratio}'. Supported: {}",
            spec.slug,
            allowed.join(", ")
        );
        settings.insert("aspect_ratio".into(), json!(ratio));
    } else if matches!(spec.slug, "kling-3.0-omni" | "kling-o1") && !has_frames && !has_videos {
        // Kling 3.0 Omni and O1 require aspect_ratio when neither a first frame nor a reference video sets it.
        settings.insert("aspect_ratio".into(), json!("16:9"));
    }

    apply_audio_setting(
        spec,
        request.generate_audio,
        last_frame.is_some(),
        has_videos,
        &mut settings,
    )?;

    let mut body = Map::new();
    if route == "text-to-video" {
        body.insert("prompt".into(), json!(request.description));
    } else {
        let mut contents = vec![json!({
            "type": "prompt",
            "text": request.description,
        })];
        if let Some(first) = first_frame {
            contents.push(json!({
                "type": "first_frame",
                "url": first,
            }));
        }
        for (index, url) in references.into_iter().enumerate() {
            contents.push(json!({
                "type": "refer_image",
                "url": url,
                "id": format!("image_{}", index + 1),
            }));
        }
        if let Some(last) = last_frame {
            contents.push(json!({
                "type": "last_frame",
                "url": last,
            }));
        }
        for (index, url) in videos.into_iter().enumerate() {
            contents.push(json!({
                "type": "feature_video",
                "url": url,
                "id": format!("video_{}", index + 1),
            }));
        }
        body.insert("contents".into(), Value::Array(contents));
    }

    Ok(PreparedRequest {
        route,
        slug: spec.slug,
        body: request_body(body, settings, extra)?,
    })
}

fn request_body(
    mut body: Map<String, Value>,
    mut settings: Map<String, Value>,
    extra: &Map<String, Value>,
) -> Result<Value> {
    let mut remaining_extra = extra.clone();
    if let Some(extra_settings) = remaining_extra.remove("settings") {
        let extra_map = extra_settings
            .as_object()
            .context("extra argument 'settings' must be a JSON object")?;
        for (key, value) in extra_map {
            ensure!(
                !settings.contains_key(key),
                "extra argument 'settings.{key}' conflicts with a request field"
            );
            settings.insert(key.clone(), value.clone());
        }
    }
    if !settings.is_empty() {
        body.insert("settings".into(), Value::Object(settings));
    }

    add_extra_args(Value::Object(body), &remaining_extra)
}

fn validate_omni_limits(
    spec: &ModelSpec,
    has_first: bool,
    has_last: bool,
    reference_images: usize,
    reference_videos: usize,
) -> Result<()> {
    let total_images = usize::from(has_first) + usize::from(has_last) + reference_images;
    match spec.slug {
        "kling-4.0" | "kling-4.0-flash" => {
            ensure!(
                total_images <= OMNI4_MAX_IMAGES as usize,
                "Kling model {} supports at most {OMNI4_MAX_IMAGES} images per request",
                spec.slug
            );
            ensure!(
                reference_videos <= 5,
                "Kling model {} supports at most 5 reference videos per request",
                spec.slug
            );
            ensure!(
                total_images + reference_videos <= 15,
                "Kling model {} supports at most 15 combined image and video inputs",
                spec.slug
            );
        }
        "kling-3.0-omni" | "kling-o1" => {
            ensure!(
                reference_videos <= 1,
                "Kling model {} supports at most 1 reference video",
                spec.slug
            );
            if has_last {
                ensure!(
                    reference_images == 0 && reference_videos == 0,
                    "Kling model {} cannot combine first and last frames with reference images or videos",
                    spec.slug
                );
            }
            let max_images = if reference_videos > 0 {
                4
            } else {
                OMNI3_MAX_REFERENCE_IMAGES as usize
            };
            ensure!(
                reference_images <= max_images,
                "Kling model {} supports at most {max_images} reference images in this configuration",
                spec.slug
            );
        }
        _ => {}
    }
    Ok(())
}

fn apply_audio_setting(
    spec: &ModelSpec,
    generate_audio: Option<bool>,
    has_last_frame: bool,
    has_videos: bool,
    settings: &mut Map<String, Value>,
) -> Result<()> {
    match (spec.audio, generate_audio) {
        (_, None) => Ok(()),
        (AudioRule::AlwaysOn, Some(true)) => Ok(()),
        (AudioRule::AlwaysOn, Some(false)) => bail!(
            "Kling model {} always includes audio; omit the audio option or set it to true",
            spec.slug
        ),
        (AudioRule::SilentOnly, Some(false)) => Ok(()),
        (AudioRule::SilentOnly, Some(true)) => {
            bail!(
                "Kling model {} does not support audio generation",
                spec.slug
            )
        }
        (AudioRule::NativeOrOff, Some(true)) => {
            if spec.slug == "kling-2.6" && has_last_frame {
                bail!("Kling model kling-2.6 does not support audio generation with a last frame");
            }
            if spec.slug == "kling-3.0-omni" && has_videos {
                bail!(
                    "Kling model kling-3.0-omni does not support native audio generation with a reference video"
                );
            }
            settings.insert("audio".into(), json!("native"));
            Ok(())
        }
        (AudioRule::NativeOrOff, Some(false)) => {
            settings.insert("audio".into(), json!("off"));
            Ok(())
        }
        (AudioRule::OriginalOrOff, Some(true)) => {
            ensure!(
                has_videos,
                "Kling model {} supports audio only when retaining sound from a reference video",
                spec.slug
            );
            settings.insert("audio".into(), json!("original"));
            Ok(())
        }
        (AudioRule::OriginalOrOff, Some(false)) => {
            settings.insert("audio".into(), json!("off"));
            Ok(())
        }
    }
}

/// Download a finished output without forwarding the Kling API key.
async fn download_output(
    client: &Client,
    base_url: &Url,
    url: &str,
    retry_delay: Duration,
) -> Result<Media> {
    if url.starts_with("data:") {
        return fetch(client, url).await;
    }
    let parsed = Url::parse(url).map_err(|_| anyhow::anyhow!("invalid download URL"))?;
    ensure!(
        parsed.scheme() == "https" || parsed.origin() == base_url.origin(),
        "download URL must use HTTPS"
    );
    download(&client.get(parsed), retry_delay).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{files, last_error, run};
    use flashmind_types::{FrameImage, ImageEditProfile};

    fn provider(base: Url) -> KlingProvider {
        KlingProvider {
            poll_interval: Duration::from_millis(1),
            ..KlingProvider::new("example-kling-key", Some(base), Map::new()).unwrap()
        }
    }

    fn video_request(model: &str) -> VideoGenRequest {
        VideoGenRequest {
            audio_references: Vec::new(),
            model: model.into(),
            description: "a paper boat on a lake".into(),
            resolution: None,
            aspect_ratio: None,
            duration: None,
            generate_audio: None,
            frame_images: vec![],
            input_references: vec![],
            video_references: vec![],
        }
    }

    fn frame(frame_type: &str, url: &str) -> FrameImage {
        FrameImage {
            url: url.into(),
            frame_type: frame_type.into(),
        }
    }

    #[tokio::test]
    async fn text_to_video_submits_polls_tasks_and_downloads_without_leaking_auth() {
        let created = json!({
            "code": 0,
            "message": "SUCCEED",
            "request_id": "req-1",
            "data": {
                "id": "task-42",
                "status": "submitted",
            },
        });
        let processing = json!({
            "code": 0,
            "message": "SUCCEED",
            "data": [{
                "id": "task-42",
                "status": "processing",
            }],
        });
        let succeeded = json!({
            "code": 0,
            "message": "SUCCEED",
            "data": [{
                "id": "task-42",
                "status": "succeeded",
                "outputs": [{
                    "type": "video",
                    "id": "vid-1",
                    "url": "{base}/cdn/output.mp4",
                    "duration": "10",
                }],
            }],
        });

        let request = VideoGenRequest {
            resolution: Some("4K".into()),
            aspect_ratio: Some("16:9".into()),
            duration: Some(10),
            generate_audio: Some(true),
            ..video_request("kling-4.0")
        };

        let (events, requests) = run(
            |base| provider(base).generate_video(request),
            vec![
                (200, "application/json", created.to_string()),
                (200, "application/json", processing.to_string()),
                (200, "application/json", succeeded.to_string()),
                (200, "video/mp4", "mp4-bytes".into()),
            ],
        )
        .await;

        assert_eq!(files(&events), [("video/mp4", b"mp4-bytes".as_slice())]);
        assert!(matches!(events.last(), Some(Ok(StreamEvent::Finished(_)))));

        assert!(
            requests[0]
                .headers
                .starts_with("post /text-to-video/kling-4.0 ")
        );
        assert!(
            requests[0]
                .headers
                .contains("authorization: bearer example-kling-key")
        );
        assert_eq!(
            requests[0].body,
            json!({
                "prompt": "a paper boat on a lake",
                "settings": {
                    "resolution": "4k",
                    "aspect_ratio": "16:9",
                    "duration": 10,
                },
            })
        );

        assert!(
            requests[1]
                .headers
                .starts_with("get /tasks?task_ids=task-42 ")
        );
        assert!(
            requests[1]
                .headers
                .contains("authorization: bearer example-kling-key")
        );
        assert!(requests[3].headers.starts_with("get /cdn/output.mp4 "));
        assert!(!requests[3].headers.contains("authorization:"));
    }

    #[test]
    fn image_to_video_strips_data_uri_prefix_and_orders_first_and_last_frames() {
        let request = VideoGenRequest {
            resolution: Some("1080p".into()),
            duration: Some(5),
            generate_audio: Some(false),
            frame_images: vec![
                frame("last_frame", "https://example.com/end.jpg"),
                frame("first_frame", "data:image/png;base64,YQ=="),
            ],
            ..video_request("kling-v3")
        };

        let prepared = build_request(request, &Map::new()).unwrap();
        assert_eq!(prepared.route, "image-to-video");
        assert_eq!(prepared.slug, "kling-3.0");
        assert_eq!(
            prepared.body,
            json!({
                "contents": [
                    {"type": "prompt", "text": "a paper boat on a lake"},
                    {"type": "first_frame", "url": "YQ=="},
                    {"type": "last_frame", "url": "https://example.com/end.jpg"},
                ],
                "settings": {
                    "resolution": "1080p",
                    "duration": 5,
                    "audio": "off",
                },
            })
        );
    }

    #[test]
    fn omni_routes_reference_images_and_videos_with_stable_ids() {
        let request = VideoGenRequest {
            resolution: Some("1080p".into()),
            aspect_ratio: Some("adaptive".into()),
            duration: Some(12),
            frame_images: vec![
                frame("first_frame", "https://example.com/start.png"),
                frame("last_frame", "https://example.com/end.png"),
            ],
            input_references: vec![
                "https://example.com/char.png".into(),
                "data:image/jpeg;base64,Yg==".into(),
            ],
            video_references: vec!["https://example.com/motion.mp4".into()],
            ..video_request("kling-4.0")
        };

        let prepared = build_request(request, &Map::new()).unwrap();
        assert_eq!(prepared.route, "omni-video");
        assert_eq!(prepared.slug, "kling-4.0");
        assert_eq!(
            prepared.body,
            json!({
                "contents": [
                    {"type": "prompt", "text": "a paper boat on a lake"},
                    {"type": "first_frame", "url": "https://example.com/start.png"},
                    {"type": "refer_image", "url": "https://example.com/char.png", "id": "image_1"},
                    {"type": "refer_image", "url": "Yg==", "id": "image_2"},
                    {"type": "last_frame", "url": "https://example.com/end.png"},
                    {"type": "feature_video", "url": "https://example.com/motion.mp4", "id": "video_1"},
                ],
                "settings": {
                    "resolution": "1080p",
                    "aspect_ratio": "adaptive",
                    "duration": 12,
                },
            })
        );
    }

    #[test]
    fn listed_reference_image_limits_are_the_enforced_ones() {
        for spec in MODELS {
            let capabilities = spec.video_capabilities();
            let request = |count| VideoGenRequest {
                input_references: vec!["https://example.com/char.png".into(); count],
                ..video_request(spec.slug)
            };
            let max = capabilities.max_reference_images.unwrap_or(0) as usize;
            assert!(
                build_request(request(max), &Map::new()).is_ok(),
                "{}",
                spec.slug
            );
            assert!(
                build_request(request(max + 1), &Map::new()).is_err(),
                "{}",
                spec.slug
            );
        }
    }

    #[test]
    fn omni_only_models_default_required_aspect_ratio_and_accept_legacy_aliases() {
        let prepared = build_request(video_request("kling-v3-omni"), &Map::new()).unwrap();
        assert_eq!(prepared.route, "omni-video");
        assert_eq!(prepared.slug, "kling-3.0-omni");
        assert_eq!(
            prepared.body,
            json!({
                "contents": [{"type": "prompt", "text": "a paper boat on a lake"}],
                "settings": {"aspect_ratio": "16:9"},
            })
        );

        let o1 = build_request(
            VideoGenRequest {
                video_references: vec!["https://example.com/base.mp4".into()],
                generate_audio: Some(true),
                ..video_request("kling-video-o1")
            },
            &Map::new(),
        )
        .unwrap();
        assert_eq!(o1.route, "omni-video");
        assert_eq!(o1.slug, "kling-o1");
        assert_eq!(o1.body["settings"]["audio"], "original");
        assert!(o1.body["settings"].get("aspect_ratio").is_none());
    }

    #[test]
    fn extra_settings_merge_without_overwriting_explicit_fields() {
        let mut extra = Map::new();
        extra.insert("settings".into(), json!({"dynamic_range": "hdr"}));
        extra.insert(
            "options".into(),
            json!({"watermark_info": {"enabled": false}}),
        );
        let prepared = build_request(
            VideoGenRequest {
                resolution: Some("4K".into()),
                ..video_request("kling-4.0")
            },
            &extra,
        )
        .unwrap();
        assert_eq!(prepared.body["settings"]["resolution"], "4k");
        assert_eq!(prepared.body["settings"]["dynamic_range"], "hdr");
        assert_eq!(prepared.body["options"]["watermark_info"]["enabled"], false);

        let mut conflict = Map::new();
        conflict.insert("settings".into(), json!({"resolution": "720p"}));
        assert!(
            build_request(
                VideoGenRequest {
                    resolution: Some("4K".into()),
                    ..video_request("kling-4.0")
                },
                &conflict,
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn unsupported_options_fail_before_submitting_any_request() {
        for bad in [
            // Unknown model
            video_request("kling-unknown"),
            // Last frame without first frame
            VideoGenRequest {
                frame_images: vec![frame("last_frame", "https://example.com/end.png")],
                ..video_request("kling-4.0")
            },
            // Last frame on kling-4.0-flash
            VideoGenRequest {
                frame_images: vec![
                    frame("first_frame", "https://example.com/start.png"),
                    frame("last_frame", "https://example.com/end.png"),
                ],
                ..video_request("kling-4.0-flash")
            },
            // Reference image on non-Omni model
            VideoGenRequest {
                input_references: vec!["https://example.com/ref.png".into()],
                ..video_request("kling-3.0")
            },
            // Turning off always-on audio on Kling 4.0
            VideoGenRequest {
                generate_audio: Some(false),
                ..video_request("kling-4.0")
            },
            // Requesting audio on silent-only Turbo model
            VideoGenRequest {
                generate_audio: Some(true),
                ..video_request("kling-3.0-turbo")
            },
            // WebP data URL (Kling only accepts PNG/JPEG)
            VideoGenRequest {
                frame_images: vec![frame("first_frame", "data:image/webp;base64,YQ==")],
                ..video_request("kling-4.0")
            },
            // Data URL for reference video (Kling requires HTTPS URL)
            VideoGenRequest {
                video_references: vec!["data:video/mp4;base64,YQ==".into()],
                ..video_request("kling-4.0")
            },
            // Out-of-range duration
            VideoGenRequest {
                duration: Some(7),
                ..video_request("kling-2.6")
            },
        ] {
            let (events, requests) = run(
                |base| provider(base).generate_video(bad.clone()),
                Vec::<(u16, String)>::new(),
            )
            .await;
            assert!(requests.is_empty(), "{bad:?}");
            assert!(!last_error(&events).is_empty());
        }
    }

    #[tokio::test]
    async fn reports_api_error_codes_and_failed_task_messages() {
        let param_err = json!({
            "code": 1201,
            "message": "Invalid parameter: prompt",
            "request_id": "req-bad",
        });
        let (events, _) = run(
            |base| provider(base).generate_video(video_request("kling-4.0")),
            vec![(200, "application/json", param_err.to_string())],
        )
        .await;
        let error = last_error(&events);
        assert!(
            error.contains("1201") && error.contains("Invalid parameter: prompt"),
            "{error}"
        );

        let submitted = json!({
            "code": 0,
            "data": {"id": "task-99", "status": "submitted"},
        });
        let failed = json!({
            "code": 0,
            "data": [{
                "id": "task-99",
                "status": "failed",
                "message": "content risk control triggered",
            }],
        });
        let (events, _) = run(
            |base| provider(base).generate_video(video_request("kling-4.0")),
            vec![
                (200, "application/json", submitted.to_string()),
                (200, "application/json", failed.to_string()),
            ],
        )
        .await;
        let error = last_error(&events);
        assert!(
            error.contains("task-99") && error.contains("content risk control triggered"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn generates_and_edits_images_via_the_same_task_endpoint() {
        let generation = ImageGenRequest {
            model: "kling-4.0".into(),
            prompt: "Draw a paper boat".into(),
            size: Some("4K".into()),
            aspect_ratio: Some("3:2".into()),
            quality: None,
            style: None,
            n: Some(1),
            input_references: vec![],
            output_format: None,
        };
        let edit = ImageEditRequest {
            edit_boxes: Vec::new(),
            model: generation.model.clone(),
            prompt: "Make the boat blue".into(),
            images: vec![
                "data:image/png;base64,YQ==".into(),
                "https://example.com/reference.jpg".into(),
            ],
            resolution: Some("2k".into()),
            aspect_ratio: None,
            quality: None,
            mask: None,
            output_format: None,
        };
        for (editing, expected_body) in [
            (
                false,
                json!({
                    "contents": [{"type": "prompt", "text": "Draw a paper boat"}],
                    "settings": {"resolution": "4k", "aspect_ratio": "3:2", "result_type": "single", "n": 1},
                }),
            ),
            (
                true,
                json!({
                    "contents": [
                        {"type": "prompt", "text": "Edit @image_1 according to these instructions:\nMake the boat blue"},
                        {"type": "refer_image", "id": "image_1", "url": "YQ=="},
                        {"type": "refer_image", "id": "image_2", "url": "https://example.com/reference.jpg"},
                    ],
                    "settings": {"resolution": "2k"},
                }),
            ),
        ] {
            let (events, requests) = run(
                |base| {
                    let provider = provider(base);
                    if editing {
                        provider.edit_image(edit.clone())
                    } else {
                        provider.generate_image(generation.clone())
                    }
                },
                vec![
                    (200, "application/json", r#"{"code":0,"data":{"id":"image-task","status":"submitted"}}"#.into()),
                    (200, "application/json", r#"{"code":0,"data":[{"id":"image-task","status":"succeeded","outputs":[{"type":"image","url":"{base}/output.jpg"}]}]}"#.into()),
                    (200, "image/jpeg", "image-bytes".into()),
                ],
            ).await;
            assert_eq!(files(&events), [("image/jpeg", b"image-bytes".as_slice())]);
            assert!(matches!(events.last(), Some(Ok(StreamEvent::Finished(_)))));
            assert!(
                requests[0]
                    .headers
                    .starts_with("post /image-generation/kling-4.0 ")
            );
            assert_eq!(requests[0].body, expected_body);
            assert!(
                requests[1]
                    .headers
                    .starts_with("get /tasks?task_ids=image-task ")
            );
            assert!(requests[0..2].iter().all(|request| {
                request
                    .headers
                    .contains("authorization: bearer example-kling-key")
            }));
            assert!(requests[2].headers.starts_with("get /output.jpg "));
            assert!(!requests[2].headers.contains("authorization:"));
        }

        let (events, requests) = run(
            |base| {
                provider(base).edit_image(ImageEditRequest {
                    edit_boxes: Vec::new(),
                    mask: Some("https://example.com/mask.png".into()),
                    ..edit
                })
            },
            Vec::<(u16, String)>::new(),
        )
        .await;
        assert!(requests.is_empty());
        assert!(last_error(&events).contains("does not support masks"));
    }

    #[tokio::test]
    async fn lists_video_and_image_models() {
        let kling = KlingProvider::new("example-key", None, Map::new()).unwrap();
        let models = kling.list_models().await.unwrap();
        let image_models: Vec<_> = models
            .iter()
            .filter(|m| m.capabilities.image_generation)
            .collect();
        assert_eq!(image_models.len(), 1);
        assert_eq!(image_models[0].id, "kling-4.0");
        assert!(image_models[0].image.editing);
        assert_eq!(image_models[0].image.max_edit_images, Some(10));

        for model in &models {
            let profile = ImageEditProfile::for_model(&kling.provider(), &model.id);
            assert_eq!(
                profile.supports_editing, model.image.editing,
                "{}",
                model.id
            );
            assert!(!profile.supports_quality);
            assert!(!profile.supports_output_format);
        }

        assert!(
            image_models[0]
                .categories
                .contains(&ModelCategory::ImageGeneration)
        );
        assert!(
            image_models[0]
                .categories
                .contains(&ModelCategory::ImageEditing)
        );
        assert!(models.iter().any(|m| m.id == "kling-3.0-omni"));
        let speech = models.iter().find(|m| m.id == speech::MODEL_ID).unwrap();
        assert!(speech.capabilities.audio_output);
        assert!(speech.categories.contains(&ModelCategory::Tts));
        assert!(models.iter().filter(|m| m.id != speech::MODEL_ID).all(|m| {
            m.capabilities.video_generation
                && m.categories.contains(&ModelCategory::VideoGeneration)
                && m.categories.contains(&ModelCategory::ImageToVideo)
        }));
    }
}
