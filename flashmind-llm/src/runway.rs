//! Direct image, video, and speech generation through the Runway API (`https://api.dev.runwayml.com`).
//!
//! Runway starts asynchronous generation and edit tasks, then reports progress,
//! final credit charges, and ephemeral asset URLs on `/v1/tasks/{id}`.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use async_stream::try_stream;
use async_trait::async_trait;
use flashmind_types::{
    CompletionRequest, CompletionStream, CreditBalance, CreditScope, CreditUnit, FinishReason,
    ImageEditRequest, ImageGenRequest, LlmProvider, ModelCategory, ModelInfo, Provider,
    StreamEvent, TokenUsage, TtsRequest, VideoGenRequest, Voice,
};
use futures_util::TryStreamExt;
use reqwest::{Client, Method, RequestBuilder};
use rust_decimal::Decimal;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep};
use url::Url;

use crate::fal_media::media_model;
use crate::http::{add_extra_args, http_client};
use crate::media_download::{DOWNLOAD_RETRY, Media, download, fetch};
use crate::video_progress::{JobProgress, Poller};

mod speech;

const DEFAULT_BASE_URL: &str = "https://api.dev.runwayml.com/";
const API_VERSION: &str = "2024-11-06";
const POLL_INTERVAL: Duration = Duration::from_secs(5);
const JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const CATALOG_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_PROMPT_UTF16_UNITS: usize = 1000;
/// Runway bills $0.01 USD per credit across API endpoints.
const USD_PER_CREDIT: Decimal = Decimal::from_parts(1, 0, 0, false, 2);

/// Direct Runway provider for image and video generation, editing, and speech.
#[derive(Clone)]
pub struct RunwayProvider {
    api_key: SecretString,
    base_url: Url,
    client: Client,
    extra_args: Map<String, Value>,
    poll_interval: Duration,
}

impl RunwayProvider {
    /// Create a Runway provider with the default API root (`https://api.dev.runwayml.com`).
    pub fn new(api_key: impl Into<SecretString>) -> Result<Self> {
        Ok(Self {
            api_key: api_key.into(),
            base_url: Url::parse(DEFAULT_BASE_URL).context("invalid Runway base URL")?,
            client: http_client(),
            extra_args: Map::new(),
            poll_interval: POLL_INTERVAL,
        })
    }

    /// Override the Runway API root URL. Accepts either the host root or a `/v1` prefix.
    pub fn with_base_url(mut self, url: Url) -> Self {
        self.base_url = url;
        self
    }

    /// Merge extra JSON fields into generation task submission payloads.
    pub fn with_extra_args(mut self, extra: Map<String, Value>) -> Self {
        self.extra_args = extra;
        self
    }

    fn url(&self, endpoint: &str) -> Result<Url> {
        ensure!(!self.base_url.cannot_be_a_base(), "invalid Runway base URL");
        let mut url = self.base_url.clone();
        let prefix = url.path().trim_end_matches('/');
        let endpoint = endpoint.trim_start_matches('/');
        let endpoint = if prefix.ends_with("/v1") {
            endpoint.strip_prefix("v1/").unwrap_or(endpoint)
        } else {
            endpoint
        };
        url.set_path(&format!("{prefix}/{endpoint}"));
        Ok(url)
    }

    fn task_url(&self, task_id: &str) -> Result<Url> {
        ensure!(
            !task_id.is_empty()
                && task_id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
            "Runway returned an invalid task ID"
        );
        let mut url = self.url("v1/tasks")?;
        url.path_segments_mut()
            .map_err(|()| anyhow::anyhow!("invalid Runway task URL"))?
            .pop_if_empty()
            .push(task_id);
        Ok(url)
    }

    fn request(&self, method: Method, url: Url) -> RequestBuilder {
        self.client
            .request(method, url)
            .bearer_auth(self.api_key.expose_secret())
            .header("X-Runway-Version", API_VERSION)
    }

    async fn fetch_output(&self, output_url: &str) -> Result<Media> {
        if output_url.starts_with("data:") {
            return fetch(&self.client, output_url).await;
        }
        let parsed = Url::parse(output_url).map_err(|_| anyhow::anyhow!("invalid download URL"))?;
        ensure!(
            parsed.scheme() == "https" || parsed.origin() == self.base_url.origin(),
            "Runway download URL must use HTTPS"
        );
        // Ephemeral outputs live on signed CDN URLs; do not forward the Runway API secret.
        download(&self.client.get(parsed), DOWNLOAD_RETRY).await
    }

    fn run_task(
        self,
        endpoint: &'static str,
        model: String,
        default_media_type: &'static str,
        body: Result<Value>,
    ) -> CompletionStream {
        Box::pin(try_stream! {
            let body = body?;
            let submit_url = self.url(endpoint)?;
            let submitted: SubmittedTask = serde_json::from_value(
                json_reply(self.request(Method::POST, submit_url).json(&body), "task submit").await?,
            )
            .context("invalid Runway task submit response")?;
            let poll_url = self.task_url(&submitted.id)?;
            yield StreamEvent::ContentDelta(format!("Runway task submitted: {}\n", submitted.id));

            let deadline = Instant::now() + JOB_TIMEOUT;
            let mut progress = JobProgress::new();
            let mut poller = Poller::default();
            let finished = loop {
                sleep(self.poll_interval).await;
                if Instant::now() > deadline {
                    Err(anyhow::anyhow!(
                        "Stopped waiting for Runway task {} after {} minutes. It can still finish and be charged",
                        submitted.id,
                        JOB_TIMEOUT.as_secs() / 60
                    ))?;
                }
                let poll = self.request(Method::GET, poll_url.clone());
                let Some(task) = poller.poll::<TaskDetail>(poll, &submitted.id).await? else {
                    continue;
                };
                match task.status.as_str() {
                    "SUCCEEDED" => break task,
                    "FAILED" => {
                        let detail = match (task.failure_code.as_deref(), task.failure.as_deref()) {
                            (Some(code), Some(reason)) => format!(" ({code}): {reason}"),
                            (None, Some(reason)) => format!(": {reason}"),
                            (Some(code), None) => format!(" ({code})"),
                            (None, None) => String::new(),
                        };
                        Err(anyhow::anyhow!("Runway task {} failed{detail}", submitted.id))?;
                    }
                    "CANCELLED" => {
                        Err(anyhow::anyhow!("Runway task {} was cancelled", submitted.id))?;
                    }
                    "PENDING" | "THROTTLED" | "RUNNING" => {
                        if let Some(line) = progress.line(&task.status) {
                            yield StreamEvent::ContentDelta(format!("{line}\n"));
                        }
                    }
                    other => {
                        Err(anyhow::anyhow!(
                            "Runway task {} reported unknown status {other}",
                            submitted.id
                        ))?;
                    }
                }
            };

            // Yield billed cost before downloading outputs so charges are recorded even if download fails.
            if let Some(cost) = finished.cost {
                yield StreamEvent::Usage(TokenUsage {
                    billed_usd: Some(Decimal::from(cost.credits) * USD_PER_CREDIT),
                    response_model: Some(model),
                    provider: Some("runway".into()),
                    ..Default::default()
                });
            }

            let outputs = finished.output.unwrap_or_default();
            if outputs.is_empty() {
                Err(anyhow::anyhow!(
                    "Runway task {} completed without output URLs",
                    submitted.id
                ))?;
            }
            for output_url in outputs {
                let media = self
                    .fetch_output(&output_url)
                    .await
                    .with_context(|| format!("download failed for finished Runway task {}", submitted.id))?;
                yield StreamEvent::FileAttachment {
                    filename: String::new(),
                    media_type: media.media_type.unwrap_or_else(|| default_media_type.to_owned()),
                    data: media.data,
                };
            }
            yield StreamEvent::Finished(FinishReason::Stop);
        })
    }

    async fn catalog(&self) -> Result<Vec<ModelInfo>> {
        let url = self.url("v1/model_catalog")?;
        let request = self.request(Method::GET, url).timeout(CATALOG_TIMEOUT);
        let response: CatalogResponse =
            serde_json::from_value(json_reply(request, "model catalog").await?)
                .context("invalid Runway model catalog")?;

        let mut index_by_id: BTreeMap<String, usize> = BTreeMap::new();
        let mut models: Vec<(String, Option<String>, Vec<ModelCategory>)> = Vec::new();
        let mut record = |request_name: String, display_name: Option<String>, path: &str| {
            let Some(categories) = endpoint_categories(path, &request_name) else {
                return;
            };
            if let Some(&idx) = index_by_id.get(&request_name) {
                if models[idx].1.is_none() {
                    models[idx].1 = display_name;
                }
                for &category in categories {
                    if !models[idx].2.contains(&category) {
                        models[idx].2.push(category);
                    }
                }
            } else {
                index_by_id.insert(request_name.clone(), models.len());
                models.push((request_name, display_name, categories.to_vec()));
            }
        };

        for group in response.models {
            let display_name = (!group.name.trim().is_empty()).then_some(group.name);
            for entry in group.entries {
                if entry.state == "available" {
                    record(entry.request_name, display_name.clone(), &entry.path);
                }
            }
        }
        for entry in response.ungrouped_entries {
            if entry.state == "available" {
                record(entry.request_name, None, &entry.path);
            }
        }

        Ok(models
            .into_iter()
            .map(|(id, name, categories)| media_model(id, name, categories))
            .collect())
    }
}

#[async_trait]
impl LlmProvider for RunwayProvider {
    fn name(&self) -> &str {
        "runway"
    }

    fn provider(&self) -> Provider {
        Provider::Custom("runway".into())
    }

    async fn credit_balance(&self) -> Result<Option<CreditBalance>> {
        let url = self.url("v1/organization")?;
        let request = self.request(Method::GET, url).timeout(CATALOG_TIMEOUT);
        let org: OrganizationResponse =
            serde_json::from_value(json_reply(request, "organization").await?)
                .context("invalid Runway organization response")?;
        Ok(Some(CreditBalance {
            scope: CreditScope::Account,
            unit: CreditUnit::Credits,
            remaining: Some(Decimal::from(org.credit_balance)),
            total: None,
            used: None,
            resets: None,
        }))
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        self.catalog()
            .await
            .inspect_err(|error| tracing::warn!(%error, "Could not list Runway models"))
            .ok()
    }

    fn complete(&self, _request: CompletionRequest) -> CompletionStream {
        Box::pin(futures_util::stream::once(async {
            Err(anyhow::anyhow!(
                "Runway only supports image, video, and speech generation"
            ))
        }))
    }

    async fn list_voices(&self, model: &str) -> Option<Vec<Voice>> {
        speech::list(self, model).await
    }

    fn text_to_speech(&self, request: TtsRequest) -> CompletionStream {
        let model = request.model.trim().to_owned();
        let body = speech::build_body(request, &self.extra_args);
        let stream = self
            .clone()
            .run_task(speech::ENDPOINT, model, "audio/mpeg", body);
        Box::pin(stream.map_ok(|event| match event {
            StreamEvent::FileAttachment { data, .. } => StreamEvent::AudioDelta {
                data,
                format: "mp3".into(),
            },
            other => other,
        }))
    }

    fn generate_image(&self, request: ImageGenRequest) -> CompletionStream {
        let model = request.model.clone();
        let body = build_image_body(request, &self.extra_args);
        self.clone()
            .run_task("v1/text_to_image", model, "image/png", body)
    }

    fn edit_image(&self, mut request: ImageEditRequest) -> CompletionStream {
        if request.markup.is_some() {
            return crate::http::error_stream(anyhow::anyhow!(
                "Runway image editing does not support markup overlays"
            ));
        }
        if !request.image_edit_details.is_empty() {
            return crate::http::error_stream(anyhow::anyhow!(
                "Runway image editing does not support image_edit_details"
            ));
        }
        let edit_boxes = std::mem::take(&mut request.edit_boxes);
        let base_image = request.images.first().cloned();
        let output_format = request.output_format;
        let inner = {
            let model = request.model.trim().to_owned();
            let media_type = request
                .output_format
                .map_or("image/png", |format| format.media_type());
            let body = build_image_edit_body(request, &self.extra_args);
            self.clone()
                .run_task("v1/text_to_image", model, media_type, body)
        };
        crate::image_edit::with_edit_boxes(
            self.client.clone(),
            base_image,
            edit_boxes,
            output_format,
            inner,
        )
    }

    fn generate_video(&self, request: VideoGenRequest) -> CompletionStream {
        let model = request.model.trim().to_owned();
        if let Some(source_field) = video_source_field(&model) {
            // Keep reference-only generation available for models that accept it.
            let source_reference = !request.video_references.is_empty()
                && request.frame_images.is_empty()
                && !supports_video_references(&model, false);
            let edit_mode = matches!(
                self.extra_args.get("mode").and_then(Value::as_str),
                Some("edit" | "extend")
            );
            if model == "aleph2"
                || source_reference
                || edit_mode
                || self.extra_args.contains_key(source_field)
            {
                let body = build_video_edit_body(request, &self.extra_args, source_field);
                return self
                    .clone()
                    .run_task("v1/video_to_video", model, "video/mp4", body);
            }
        }
        let endpoint = if request.frame_images.is_empty() {
            "v1/text_to_video"
        } else {
            "v1/image_to_video"
        };
        let body = build_video_body(request, &self.extra_args);
        self.clone().run_task(endpoint, model, "video/mp4", body)
    }
}

#[derive(Deserialize)]
struct SubmittedTask {
    id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskDetail {
    status: String,
    #[serde(default)]
    output: Option<Vec<String>>,
    #[serde(default)]
    failure: Option<String>,
    #[serde(default)]
    failure_code: Option<String>,
    #[serde(default)]
    cost: Option<TaskCost>,
}

#[derive(Deserialize)]
struct TaskCost {
    credits: i64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OrganizationResponse {
    credit_balance: i64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogResponse {
    #[serde(default)]
    models: Vec<CatalogGroup>,
    #[serde(default)]
    ungrouped_entries: Vec<CatalogEntry>,
}

#[derive(Deserialize)]
struct CatalogGroup {
    #[serde(default)]
    name: String,
    #[serde(default)]
    entries: Vec<CatalogEntry>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogEntry {
    path: String,
    request_name: String,
    state: String,
}

fn endpoint_categories(path: &str, model: &str) -> Option<&'static [ModelCategory]> {
    match path {
        "/v1/text_to_image" if matches!(model, "gen4_image_turbo" | "bria_fibo_edit_1_5") => {
            Some(&[ModelCategory::ImageEditing])
        }
        "/v1/text_to_image" if image_edit_limit(model).is_some() => {
            Some(&[ModelCategory::ImageGeneration, ModelCategory::ImageEditing])
        }
        "/v1/text_to_image" => Some(&[ModelCategory::ImageGeneration]),
        "/v1/text_to_speech" if speech::supports(model) => Some(&[ModelCategory::Tts]),
        "/v1/text_to_video" => Some(&[ModelCategory::VideoGeneration]),
        "/v1/image_to_video" => {
            Some(&[ModelCategory::VideoGeneration, ModelCategory::ImageToVideo])
        }
        "/v1/video_to_video" if video_source_field(model).is_some() => {
            Some(&[ModelCategory::VideoGeneration, ModelCategory::VideoInput])
        }
        _ => None,
    }
}

async fn json_reply(request: RequestBuilder, action: &str) -> Result<Value> {
    let response = request
        .send()
        .await
        .with_context(|| format!("Runway {action} request failed"))?;
    let status = response.status();
    let text = response
        .text()
        .await
        .with_context(|| format!("cannot read Runway {action} response"))?;
    ensure!(
        status.is_success(),
        "Runway {action} failed ({status}): {text}"
    );
    serde_json::from_str(&text).with_context(|| format!("invalid Runway {action} response"))
}

fn validate_prompt(prompt: &str, required: bool) -> Result<()> {
    if required {
        ensure!(!prompt.trim().is_empty(), "Runway prompt cannot be empty");
    }
    let units = prompt.encode_utf16().count();
    ensure!(
        units <= MAX_PROMPT_UTF16_UNITS,
        "Runway promptText supports at most {MAX_PROMPT_UTF16_UNITS} UTF-16 code units (got {units})"
    );
    Ok(())
}

/// Parse `<width>x<height>` or `<width>:<height>` when both dimensions are pixel counts (>= 64),
/// so `1280x720` and `1280:720` normalize to `"1280:720"` while `16:9` stays an aspect ratio.
fn pixel_ratio(value: &str) -> Option<String> {
    let (w, h) = value.split_once(['x', 'X', ':'])?;
    let width: u32 = w.parse().ok()?;
    let height: u32 = h.parse().ok()?;
    (width >= 64 && height >= 64).then(|| format!("{width}:{height}"))
}

fn image_ratio(
    model: &str,
    size: Option<&str>,
    aspect_ratio: Option<&str>,
    extra: &Map<String, Value>,
) -> Result<Option<String>> {
    ensure!(
        size.is_none() || aspect_ratio.is_none(),
        "Runway image generation takes --size or --aspect-ratio, not both"
    );
    if let Some(size) = size {
        if let Some(pixels) = pixel_ratio(size) {
            return Ok(Some(pixels));
        }
        let mapped = match size.to_ascii_lowercase().as_str() {
            "1k" => "1024:1024",
            "2k" => "2048:2048",
            "4k" => "4096:4096",
            "auto" => "auto",
            "auto_1k" => "auto_1k",
            "auto_2k" => "auto_2k",
            _ => bail!(
                "Runway image size '{size}' must be WIDTHxHEIGHT (for example 1280x720) or a tier such as 1K"
            ),
        };
        return Ok(Some(mapped.to_owned()));
    }
    if let Some(ratio) = aspect_ratio {
        if let Some(pixels) = pixel_ratio(ratio) {
            return Ok(Some(pixels));
        }
        let mapped = match ratio {
            "1:1" => "1024:1024",
            "16:9" => "1280:720",
            "9:16" => "720:1280",
            "4:3" => "1440:1080",
            "3:4" => "1080:1440",
            "21:9" => "1680:720",
            other if other == "auto" || other.starts_with("auto_") => other,
            other => bail!(
                "Runway model {model} does not recognize aspect ratio '{other}'; use 16:9, 9:16, 1:1, 4:3, 3:4, 21:9, or WIDTH:HEIGHT"
            ),
        };
        return Ok(Some(mapped.to_owned()));
    }
    if extra.contains_key("ratio") || image_ratio_is_optional(model) {
        return Ok(None);
    }
    Ok(Some("1024:1024".to_owned()))
}

fn image_ratio_is_optional(model: &str) -> bool {
    matches!(
        model,
        "bria_fibo_edit_1_5"
            | "ideogram_4_0"
            | "ideogram_4_5"
            | "ideogram_4_6"
            | "ideogram_vector"
            | "recraft_v4_1_vector"
            | "seedream5_pro_layers"
            | "seedream5.5_layers"
    )
}

fn build_image_body(request: ImageGenRequest, extra: &Map<String, Value>) -> Result<Value> {
    let model = request.model.trim();
    ensure!(!model.is_empty(), "Runway image model cannot be empty");
    validate_prompt(&request.prompt, true)?;
    ensure!(
        request.style.is_none(),
        "Runway image generation does not support --style"
    );
    ensure!(
        request.n != Some(0),
        "Runway image count must be at least 1"
    );

    let single_only = matches!(
        model,
        "gen4_image" | "gen4_image_turbo" | "gemini_2.5_flash"
    );
    if single_only {
        ensure!(
            request.n.is_none_or(|n| n == 1),
            "Runway model {model} generates one image per request"
        );
        ensure!(
            request.output_format.is_none(),
            "Runway model {model} does not support --format"
        );
        ensure!(
            request.quality.is_none(),
            "Runway model {model} does not support --quality"
        );
    }
    if model == "gen4_image_turbo" {
        ensure!(
            !request.input_references.is_empty(),
            "Runway model gen4_image_turbo requires at least one reference image; use gen4_image for text-only generation"
        );
    }
    if matches!(model, "gen4_image" | "gen4_image_turbo") {
        ensure!(
            request.input_references.len() <= 3,
            "Runway model {model} accepts at most 3 reference images"
        );
    }

    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    body.insert("promptText".into(), json!(request.prompt));
    if let Some(ratio) = image_ratio(
        model,
        request.size.as_deref(),
        request.aspect_ratio.as_deref(),
        extra,
    )? {
        body.insert("ratio".into(), json!(ratio));
    }
    if let Some(quality) = request.quality {
        body.insert("quality".into(), json!(quality));
    }
    if let Some(count) = request.n.filter(|&n| n > 1) {
        body.insert("outputCount".into(), json!(count));
    }
    if let Some(format) = request.output_format {
        body.insert("outputFormat".into(), json!(format));
    }
    if !request.input_references.is_empty() {
        let refs: Vec<Value> = request
            .input_references
            .into_iter()
            .map(|uri| json!({"uri": uri}))
            .collect();
        body.insert("referenceImages".into(), Value::Array(refs));
    }
    add_extra_args(Value::Object(body), extra)
}

fn image_edit_limit(model: &str) -> Option<usize> {
    match model {
        "gen4_image" | "gen4_image_turbo" | "gemini_2.5_flash" | "grok_imagine_image_2" => Some(3),
        "bria_fibo_edit_1_5" => Some(4),
        "bria_fibo_1_5" | "ideogram_4_0" => Some(1),
        "ideogram_4_5" | "ideogram_4_6" | "ideogram_vector" => Some(5),
        "krea_image_3" => Some(7),
        "muse_image" | "muse_image_2" | "seedream5_pro" | "seedream5_flash" | "seedream5.5" => {
            Some(10)
        }
        "gemini_image3_pro"
        | "gemini_image3.1_flash"
        | "gemini_image3.1_flash_lite"
        | "nano_banana_2.1"
        | "nano_banana_3"
        | "seedream5_lite" => Some(14),
        "gpt_image_2"
        | "gpt_image_2_5_flare"
        | "gpt_image_2_5_sunburst"
        | "gpt_image_2_6_flare"
        | "gpt_image_2_6_sunburst"
        | "minimax_h3_image" => Some(16),
        _ => None,
    }
}

fn build_image_edit_body(request: ImageEditRequest, extra: &Map<String, Value>) -> Result<Value> {
    let model = request.model.trim();
    ensure!(
        !request.images.is_empty(),
        "Runway image editing requires an input image"
    );
    if let Some(limit) = image_edit_limit(model) {
        ensure!(
            request.images.len() <= limit,
            "Runway model {model} accepts at most {limit} input images"
        );
    }
    ensure!(
        request.mask.is_none(),
        "Runway image editing does not support masks"
    );
    for uri in &request.images {
        validate_media_uri(uri, "image")?;
    }
    let use_auto = request.resolution.is_none()
        && request.aspect_ratio.is_none()
        && !extra.contains_key("ratio")
        && (model.starts_with("gpt_image_2")
            || matches!(model, "muse_image" | "muse_image_2" | "krea_image_3"));
    build_image_body(
        ImageGenRequest {
            model: request.model,
            prompt: request.prompt,
            size: request.resolution,
            aspect_ratio: request
                .aspect_ratio
                .or_else(|| use_auto.then(|| "auto".into())),
            quality: request.quality,
            style: None,
            n: None,
            input_references: request.images,
            output_format: request.output_format,
        },
        extra,
    )
}

fn video_source_field(model: &str) -> Option<&'static str> {
    match model {
        "aleph2"
        | "kling_4"
        | "kling_4_flash"
        | "gemini_omni_flash"
        | "gemini_omni_flash_1.1"
        | "gemini_omni_flash_1.2" => Some("videoUri"),
        "klingO3_4k" | "klingO3_pro" | "klingO3_standard" | "hailuo3" | "hailuo3_highspeed"
        | "hailuo3_lite" | "seedance2" | "seedance2_fast" | "seedance2_mini" | "seedance2_5"
        | "seedance2_5_flash" | "seedance2_6" | "happywan" | "happywan_prime" | "pixverse_v7" => {
            Some("promptVideo")
        }
        _ => None,
    }
}

fn validate_media_uri(uri: &str, kind: &str) -> Result<()> {
    let valid = uri
        .strip_prefix("https://")
        .or_else(|| uri.strip_prefix("runway://"))
        .is_some_and(|rest| !rest.is_empty() && !rest.chars().any(char::is_whitespace))
        || uri.strip_prefix("data:").is_some_and(|rest| {
            rest.starts_with(kind)
                && rest.as_bytes().get(kind.len()) == Some(&b'/')
                && rest
                    .split_once(";base64,")
                    .is_some_and(|(_, data)| !data.is_empty())
                && uri.len() <= 5 * 1024 * 1024
        });
    ensure!(
        valid,
        "Runway needs an HTTPS URL, upload URI, or base64 {kind} data URI up to 5 MB"
    );
    Ok(())
}

fn build_video_edit_body(
    request: VideoGenRequest,
    extra: &Map<String, Value>,
    source_field: &str,
) -> Result<Value> {
    let model = request.model.trim();
    ensure!(
        request.frame_images.is_empty(),
        "Runway video-to-video takes model-specific keyframes in extra arguments"
    );
    validate_prompt(
        &request.description,
        model != "aleph2" || !extra.contains_key("keyframes"),
    )?;
    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    if !request.description.trim().is_empty() {
        body.insert("promptText".into(), json!(request.description));
    }

    let mut videos = request.video_references.into_iter();
    if let Some(source) = extra.get(source_field) {
        validate_media_uri(
            source
                .as_str()
                .context("Runway source video must be a URI string")?,
            "video",
        )?;
    } else {
        let source = videos
            .next()
            .context("Runway video-to-video requires a source video (--video-reference)")?;
        validate_media_uri(&source, "video")?;
        body.insert(source_field.into(), json!(source));
    }

    if model == "aleph2" {
        ensure!(
            videos.len() == 0,
            "Runway Aleph 2.0 accepts one source video"
        );
        ensure!(
            request.input_references.is_empty(),
            "Runway Aleph 2.0 takes timed images in the keyframes extra argument"
        );
        ensure!(
            request.resolution.is_none()
                && request.duration.is_none()
                && request.generate_audio != Some(true),
            "Runway Aleph 2.0 takes resolution and duration from the source and has no audio option"
        );
        if let Some(ratio) = request.aspect_ratio {
            ensure!(
                matches!(
                    ratio.as_str(),
                    "16:9" | "4:3" | "3:2" | "1:1" | "2:3" | "3:4" | "9:16" | "21:9"
                ),
                "Runway Aleph 2.0 requires a target aspect ratio such as 16:9"
            );
            body.insert("targetAspectRatio".into(), json!(ratio));
        }
    } else {
        if !request.input_references.is_empty() {
            let references = request
                .input_references
                .into_iter()
                .map(|uri| {
                    validate_media_uri(&uri, "image")?;
                    Ok(if model.starts_with("klingO3_") {
                        json!(uri)
                    } else {
                        json!({"uri": uri})
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            body.insert("references".into(), json!(references));
        }
        if videos.len() > 0 {
            ensure!(
                !model.starts_with("klingO3_") && !model.starts_with("gemini_omni_flash"),
                "Runway model {model} accepts one source video"
            );
            let references = videos
                .map(|uri| {
                    validate_media_uri(&uri, "video")?;
                    Ok(match model {
                        "kling_4" => json!(uri),
                        "kling_4_flash" => json!({"uri": uri}),
                        _ => json!({"type": "video", "uri": uri}),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            body.insert("referenceVideos".into(), json!(references));
        }
        // Optional fields vary by model and mode. Leave server defaults intact.
        if let Some(ratio) = request.aspect_ratio {
            body.insert("ratio".into(), json!(pixel_ratio(&ratio).unwrap_or(ratio)));
        }
        if let Some(resolution) = request.resolution {
            body.insert("resolution".into(), json!(resolution));
        }
        if let Some(duration) = request.duration {
            ensure!(
                duration > 0,
                "Runway video duration must be at least 1 second"
            );
            body.insert("duration".into(), json!(duration));
        }
        if let Some(audio) = request.generate_audio {
            ensure!(
                model.starts_with("seedance")
                    || model.starts_with("happywan")
                    || model == "pixverse_v7",
                "Runway model {model} has no audio option on video-to-video"
            );
            body.insert("audio".into(), json!(audio));
        }
    }
    add_extra_args(Value::Object(body), extra)
}

fn uses_native_video_resolution(model: &str, image_to_video: bool) -> bool {
    matches!(
        model,
        "grok_imagine_1_5" | "hailuo3" | "hailuo3_highspeed" | "hailuo3_lite" | "h3_max"
    ) || (image_to_video && model == "happyhorse_1_0")
}

fn video_ratio(
    model: &str,
    image_to_video: bool,
    aspect_ratio: Option<&str>,
    resolution: Option<&str>,
    extra: &Map<String, Value>,
) -> Result<(Option<String>, Option<String>)> {
    if uses_native_video_resolution(model, image_to_video) {
        let resolution = resolution.map(|value| value.to_ascii_lowercase());
        return Ok((aspect_ratio.map(str::to_owned), resolution));
    }

    let tier = match resolution
        .map(|value| value.to_ascii_lowercase())
        .as_deref()
    {
        None => None,
        Some("720p") => Some("720p"),
        Some("1080p") => Some("1080p"),
        Some("4k" | "2160p") => Some("4k"),
        Some(other) => bail!(
            "Runway model {model} does not recognize resolution '{other}'; use 720p, 1080p, or 4k"
        ),
    };
    if matches!(model, "gen4.5" | "gen4_turbo" | "gen3a_turbo")
        && matches!(tier, Some("1080p" | "4k"))
    {
        bail!("Runway model {model} outputs 720p ratios only");
    }

    if let Some(raw) = aspect_ratio {
        if let Some(pixels) = pixel_ratio(raw) {
            ensure!(
                tier.is_none(),
                "pass either a pixel ratio ({pixels}) or --resolution, not both"
            );
            check_model_video_ratio(model, image_to_video, &pixels)?;
            return Ok((Some(pixels), None));
        }
        if raw == "adaptive" || raw == "auto" || raw.starts_with("auto_") {
            ensure!(
                tier.is_none(),
                "pass either '{raw}' or --resolution, not both"
            );
            return Ok((Some(raw.to_owned()), None));
        }
    } else if extra.contains_key("ratio") {
        return Ok((None, None));
    } else if image_to_video
        && matches!(model, "kling_4" | "kling_4_flash" | "grok_imagine_1_5_lite")
    {
        let auto = match tier.unwrap_or("720p") {
            "720p" => "auto_720p",
            "1080p" => "auto_1080p",
            "4k" => "auto_4k",
            _ => unreachable!(),
        };
        return Ok((Some(auto.to_owned()), None));
    } else if image_to_video && model == "kling2.5_turbo_pro" {
        return Ok((None, None));
    }

    let default_tier = match model {
        "kling3.0_pro" | "klingO3_pro" => "1080p",
        "kling3.0_4k" | "klingO3_4k" => "4k",
        _ => "720p",
    };
    let effective_tier = tier.unwrap_or(default_tier);
    let shape = aspect_ratio.unwrap_or("16:9");
    let mapped = match (effective_tier, shape) {
        ("720p", "16:9") => "1280:720",
        ("720p", "9:16") => "720:1280",
        ("720p", "1:1") => "960:960",
        ("720p", "4:3") => "1104:832",
        ("720p", "3:4") => "832:1104",
        ("720p", "21:9") => "1584:672",
        ("1080p", "16:9") => "1920:1080",
        ("1080p", "9:16") => "1080:1920",
        ("1080p", "1:1") => "1440:1440",
        ("4k", "16:9") => "3840:2160",
        ("4k", "9:16") => "2160:3840",
        ("4k", "1:1") => "2880:2880",
        _ => bail!(
            "Runway model {model} does not support aspect ratio '{shape}' at {effective_tier}; pass an explicit WIDTH:HEIGHT ratio"
        ),
    };
    check_model_video_ratio(model, image_to_video, mapped)?;
    Ok((Some(mapped.to_owned()), None))
}

fn check_model_video_ratio(model: &str, image_to_video: bool, ratio: &str) -> Result<()> {
    let allowed: Option<&[&str]> = match (model, image_to_video) {
        ("gen4.5", false) => Some(&["1280:720", "720:1280"]),
        ("gen4.5" | "gen4_turbo", true) => Some(&[
            "1280:720", "720:1280", "1104:832", "960:960", "832:1104", "1584:672",
        ]),
        ("veo3.1" | "veo3.1_fast" | "veo3", _) => {
            Some(&["1280:720", "720:1280", "1080:1920", "1920:1080"])
        }
        _ => None,
    };
    if let Some(allowed) = allowed {
        ensure!(
            allowed.contains(&ratio),
            "Runway model {model} does not support ratio '{ratio}' on {}; supported ratios: {}",
            if image_to_video {
                "image_to_video"
            } else {
                "text_to_video"
            },
            allowed.join(", ")
        );
    }
    Ok(())
}

fn validate_video_duration(model: &str, duration: u32) -> Result<()> {
    ensure!(
        duration > 0,
        "Runway video duration must be at least 1 second"
    );
    match model {
        "gen4.5" | "gen4_turbo" => ensure!(
            (2..=10).contains(&duration),
            "Runway model {model} supports durations from 2 to 10 seconds (got {duration})"
        ),
        "gen3a_turbo" => ensure!(
            matches!(duration, 5 | 10),
            "Runway model gen3a_turbo supports durations of 5 or 10 seconds (got {duration})"
        ),
        "veo3.1" | "veo3.1_fast" => ensure!(
            matches!(duration, 4 | 6 | 8),
            "Runway model {model} supports durations of 4, 6, or 8 seconds (got {duration})"
        ),
        "veo3" => ensure!(
            duration == 8,
            "Runway model veo3 supports a duration of 8 seconds (got {duration})"
        ),
        _ => {}
    }
    Ok(())
}

fn supports_video_audio(model: &str) -> bool {
    !matches!(
        model,
        "gen4.5"
            | "gen4_turbo"
            | "gen3a_turbo"
            | "hailuo3"
            | "hailuo3_highspeed"
            | "hailuo3_lite"
            | "h3_max"
            | "happyhorse_1_0"
            | "kling2.5_turbo_pro"
            | "kling_4"
            | "kling_4_flash"
            | "grok_imagine_1_5"
            | "grok_imagine_1_5_lite"
            | "gemini_omni_flash"
            | "gemini_omni_flash_1.1"
            | "gemini_omni_flash_1.2"
    )
}

fn supports_style_references(model: &str, image_to_video: bool) -> bool {
    if image_to_video {
        matches!(
            model,
            "klingO3_4k"
                | "klingO3_pro"
                | "klingO3_standard"
                | "kling_4"
                | "kling_4_flash"
                | "hailuo3_highspeed"
                | "hailuo3_lite"
        )
    } else {
        matches!(
            model,
            "hailuo3"
                | "hailuo3_highspeed"
                | "hailuo3_lite"
                | "seedance2"
                | "seedance2_fast"
                | "seedance2_mini"
                | "seedance2_5"
                | "seedance2_5_flash"
                | "grok_imagine_1_5"
                | "wan3"
                | "wan3_prime"
                | "gemini_omni_flash_1.1"
                | "gemini_omni_flash_1.2"
                | "kling_4"
                | "kling_4_flash"
                | "happywan"
                | "happywan_prime"
        )
    }
}

fn supports_video_references(model: &str, image_to_video: bool) -> bool {
    if image_to_video {
        matches!(
            model,
            "wan3"
                | "wan3_prime"
                | "kling_4"
                | "kling_4_flash"
                | "hailuo3_highspeed"
                | "hailuo3_lite"
                | "happywan"
                | "happywan_prime"
        )
    } else {
        matches!(
            model,
            "hailuo3"
                | "hailuo3_highspeed"
                | "hailuo3_lite"
                | "seedance2"
                | "seedance2_fast"
                | "seedance2_mini"
                | "seedance2_5"
                | "seedance2_5_flash"
                | "wan3"
                | "wan3_prime"
                | "gemini_omni_flash_1.1"
                | "gemini_omni_flash_1.2"
                | "kling_4"
                | "kling_4_flash"
                | "happywan"
                | "happywan_prime"
        )
    }
}

fn build_video_body(request: VideoGenRequest, extra: &Map<String, Value>) -> Result<Value> {
    let model = request.model.trim();
    ensure!(!model.is_empty(), "Runway video model cannot be empty");

    let image_to_video = !request.frame_images.is_empty();
    if !image_to_video && matches!(model, "gen4_turbo" | "gen3a_turbo") {
        bail!(
            "Runway model {model} requires a first frame image (--first-frame); use gen4.5 or veo3.1_fast for text-to-video"
        );
    }

    let prompt_required = !image_to_video || model == "gen4.5";
    validate_prompt(&request.description, prompt_required)?;

    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    if !request.description.trim().is_empty() {
        body.insert("promptText".into(), json!(request.description));
    }

    if image_to_video {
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
                "only one {} is allowed",
                frame.frame_type
            );
        }
        if last.is_some() && matches!(model, "gen4.5" | "gen4_turbo") {
            bail!("Runway model {model} supports only a first frame, not a last frame");
        }
        let prompt_image = match (first, last) {
            (Some(first_uri), None) => json!(first_uri),
            (first, last) => {
                let mut keyframes = Vec::new();
                if let Some(uri) = first {
                    keyframes.push(json!({"uri": uri, "position": "first"}));
                }
                if let Some(uri) = last {
                    keyframes.push(json!({"uri": uri, "position": "last"}));
                }
                Value::Array(keyframes)
            }
        };
        body.insert("promptImage".into(), prompt_image);
    }

    let (ratio, resolution) = video_ratio(
        model,
        image_to_video,
        request.aspect_ratio.as_deref(),
        request.resolution.as_deref(),
        extra,
    )?;
    if let Some(ratio) = ratio {
        body.insert("ratio".into(), json!(ratio));
    }
    if let Some(resolution) = resolution {
        body.insert("resolution".into(), json!(resolution));
    }

    let duration = match request.duration {
        Some(seconds) => {
            validate_video_duration(model, seconds)?;
            Some(seconds)
        }
        None if model == "gen4.5" && !extra.contains_key("duration") => Some(5),
        None => None,
    };
    if let Some(seconds) = duration {
        body.insert("duration".into(), json!(seconds));
    }

    if let Some(audio) = request.generate_audio {
        if supports_video_audio(model) {
            body.insert("audio".into(), json!(audio));
        } else if audio {
            bail!(
                "Runway model {model} does not support audio generation; omit --audio or use veo3.1_fast"
            );
        }
    }

    if !request.input_references.is_empty() {
        ensure!(
            supports_style_references(model, image_to_video),
            "Runway model {model} does not support style reference images on this endpoint"
        );
        let refs: Vec<Value> = request
            .input_references
            .into_iter()
            .map(|uri| json!({"uri": uri}))
            .collect();
        body.insert("references".into(), Value::Array(refs));
    }

    if !request.video_references.is_empty() {
        ensure!(
            supports_video_references(model, image_to_video),
            "Runway model {model} does not support reference videos on this endpoint"
        );
        let untyped = matches!(
            model,
            "gemini_omni_flash_1.1" | "gemini_omni_flash_1.2" | "kling_4" | "kling_4_flash"
        );
        let refs: Vec<Value> = request
            .video_references
            .into_iter()
            .map(|uri| {
                if untyped {
                    json!({"uri": uri})
                } else {
                    json!({"type": "video", "uri": uri})
                }
            })
            .collect();
        body.insert("referenceVideos".into(), Value::Array(refs));
    }

    add_extra_args(Value::Object(body), extra)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{files, last_error, run, serve};
    use flashmind_types::{AudioFormat, FrameImage};

    fn provider(base: Url) -> RunwayProvider {
        RunwayProvider {
            poll_interval: Duration::from_millis(1),
            ..RunwayProvider::new("example-runway-secret")
                .unwrap()
                .with_base_url(base)
        }
    }

    fn image_request(model: &str) -> ImageGenRequest {
        ImageGenRequest {
            model: model.into(),
            prompt: "a lighthouse in fog".into(),
            size: None,
            aspect_ratio: None,
            quality: None,
            style: None,
            n: None,
            input_references: vec![],
            output_format: None,
        }
    }

    fn image_edit_request() -> ImageEditRequest {
        ImageEditRequest {
            edit_boxes: Vec::new(),
            model: "gen4_image_turbo".into(),
            prompt: "Change the sky to sunset".into(),
            images: vec![
                "https://example.com/input.png".into(),
                "data:image/png;base64,cG5n".into(),
            ],
            resolution: None,
            aspect_ratio: Some("16:9".into()),
            quality: None,
            mask: None,
            output_format: None,
            ..Default::default()
        }
    }

    fn video_request(model: &str) -> VideoGenRequest {
        VideoGenRequest {
            model: model.into(),
            description: "ocean waves at dusk".into(),
            resolution: None,
            aspect_ratio: None,
            duration: None,
            generate_audio: None,
            frame_images: vec![],
            input_references: vec![],
            video_references: vec![],
        }
    }

    fn assert_runway_headers(headers: &str) {
        assert!(
            headers.contains("authorization: bearer example-runway-secret\r\n"),
            "{headers}"
        );
        assert!(
            headers.contains("x-runway-version: 2024-11-06\r\n"),
            "{headers}"
        );
    }

    #[test]
    fn endpoint_urls_accept_host_root_and_versioned_gateways() {
        for (base, expected) in [
            ("https://api.dev.runwayml.com", "/v1/text_to_image"),
            ("https://api.dev.runwayml.com/", "/v1/text_to_image"),
            ("https://api.dev.runwayml.com/v1", "/v1/text_to_image"),
            ("https://api.dev.runwayml.com/v1/", "/v1/text_to_image"),
            (
                "https://proxy.example/gateway/v1",
                "/gateway/v1/text_to_image",
            ),
        ] {
            let p = RunwayProvider::new("secret")
                .unwrap()
                .with_base_url(Url::parse(base).unwrap());
            assert_eq!(p.url("v1/text_to_image").unwrap().path(), expected);
        }
    }

    #[tokio::test]
    async fn text_to_image_polls_task_reports_cost_and_downloads_without_leaking_auth() {
        let mut request = image_request("gen4_image");
        request.aspect_ratio = Some("16:9".into());
        request.input_references = vec!["https://example.com/reference.png".into()];

        let (events, requests) = run(
            |base| {
                provider(base)
                    .with_extra_args(serde_json::from_value(json!({"seed": 42})).unwrap())
                    .generate_image(request)
            },
            vec![
                (
                    200,
                    "application/json",
                    json!({"id": "task-img-1", "estimatedCost": {"credits": 8}}).to_string(),
                ),
                (
                    200,
                    "application/json",
                    json!({
                        "id": "task-img-1",
                        "status": "RUNNING",
                        "progress": 0.5,
                        "estimatedCost": {"credits": 8}
                    })
                    .to_string(),
                ),
                (
                    200,
                    "application/json",
                    json!({
                        "id": "task-img-1",
                        "status": "SUCCEEDED",
                        "output": ["{base}/cdn/generated.png"],
                        "cost": {"credits": 8}
                    })
                    .to_string(),
                ),
                (200, "image/png", "png-bytes".into()),
            ],
        )
        .await;

        assert_eq!(files(&events), [("image/png", b"png-bytes".as_slice())]);
        let billed = events.iter().find_map(|event| match event {
            Ok(StreamEvent::Usage(usage)) => usage.billed_usd,
            _ => None,
        });
        assert_eq!(billed, Some("0.08".parse().unwrap()));
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        assert!(requests[0].headers.starts_with("post /v1/text_to_image "));
        assert_runway_headers(&requests[0].headers);
        assert_eq!(
            requests[0].body,
            json!({
                "model": "gen4_image",
                "promptText": "a lighthouse in fog",
                "ratio": "1280:720",
                "referenceImages": [{"uri": "https://example.com/reference.png"}],
                "seed": 42,
            })
        );
        assert!(requests[1].headers.starts_with("get /v1/tasks/task-img-1 "));
        assert_runway_headers(&requests[1].headers);
        assert!(requests[3].headers.starts_with("get /cdn/generated.png "));
        assert!(
            !requests[3].headers.contains("authorization"),
            "{}",
            requests[3].headers
        );
    }

    #[tokio::test]
    async fn speech_polls_and_emits_mp3_without_forwarding_credentials() {
        for (voice, voice_body) in [
            ("Maya", json!({"type": "runway-preset", "presetId": "Maya"})),
            (
                "550e8400-e29b-41d4-a716-446655440000",
                json!({"type": "custom", "id": "550e8400-e29b-41d4-a716-446655440000"}),
            ),
        ] {
            let (events, requests) = run(
                |base| {
                    provider(base).text_to_speech(TtsRequest {
                        model: "eleven_v4".into(),
                        input: "Hello.".into(),
                        voice: voice.into(),
                        response_format: AudioFormat::Mp3,
                    })
                },
                vec![
                    (
                        200,
                        "application/json",
                        json!({"id": "speech-task"}).to_string(),
                    ),
                    (
                        200,
                        "application/json",
                        json!({"status": "RUNNING"}).to_string(),
                    ),
                    (
                        200,
                        "application/json",
                        json!({
                            "status": "SUCCEEDED",
                            "output": ["{base}/cdn/speech.mp3?signature=example"],
                            "cost": {"credits": 1}
                        })
                        .to_string(),
                    ),
                    (200, "audio/mpeg", "mp3-bytes".into()),
                ],
            )
            .await;

            assert!(requests[0].line.starts_with("POST /v1/text_to_speech "));
            assert_eq!(
                requests[0].body,
                json!({
                    "model": "eleven_v4",
                    "promptText": "Hello.",
                    "voice": voice_body,
                })
            );
            assert_runway_headers(&requests[0].headers);
            for poll in &requests[1..3] {
                assert!(poll.line.starts_with("GET /v1/tasks/speech-task "));
                assert_runway_headers(&poll.headers);
            }
            assert!(
                requests[3]
                    .line
                    .starts_with("GET /cdn/speech.mp3?signature=example ")
            );
            assert!(!requests[3].headers.contains("authorization:"));
            assert!(!requests[3].headers.contains("x-runway-version:"));
            assert!(matches!(
                events.as_slice(),
                [.., Ok(StreamEvent::Usage(usage)), Ok(StreamEvent::AudioDelta { data, format }), Ok(StreamEvent::Finished(FinishReason::Stop))]
                    if usage.response_model.as_deref() == Some("eleven_v4")
                        && data == b"mp3-bytes" && format == "mp3"
            ));
        }
    }

    #[tokio::test]
    async fn speech_rejects_non_mp3_before_submission() {
        let (events, requests) = run(
            |base| {
                provider(base).text_to_speech(TtsRequest {
                    model: "eleven_v4".into(),
                    input: "Hello.".into(),
                    voice: "Maya".into(),
                    response_format: AudioFormat::Wav,
                })
            },
            Vec::<(u16, String)>::new(),
        )
        .await;
        assert!(requests.is_empty());
        assert!(last_error(&events).contains("only supports MP3"));
    }

    #[tokio::test]
    async fn speech_voices_include_presets_and_paginate_ready_custom_voices() {
        let server = serve(vec![
            (
                200,
                "application/json",
                json!({
                    "data": [
                        {"id": "example-first", "name": "First", "status": "READY"},
                        {"id": "example-pending", "name": "Pending", "status": "PROCESSING"},
                    ],
                    "nextCursor": "page+2"
                })
                .to_string(),
            ),
            (
                200,
                "application/json",
                json!({
                    "data": [{"id": "example-second", "name": "Second", "status": "READY"}],
                    "nextCursor": null
                })
                .to_string(),
            ),
        ])
        .await;
        let client = provider(Url::parse(&server.url).unwrap());
        // The CLI lists voices without selecting a speech model.
        let voices = client.list_voices("").await.unwrap();
        assert_eq!(voices.len(), 51);
        assert!(
            voices
                .iter()
                .any(|voice| voice.id == "Maya" && voice.name == "Maya")
        );
        let custom: Vec<_> = voices
            .iter()
            .filter(|voice| voice.id.starts_with("example-"))
            .map(|voice| (voice.id.as_str(), voice.name.as_str()))
            .collect();
        assert_eq!(
            custom,
            [("example-first", "First"), ("example-second", "Second")]
        );

        let requests = server.requests().await;
        assert!(requests[0].line.starts_with("GET /v1/voices "));
        assert!(
            requests[1]
                .line
                .starts_with("GET /v1/voices?cursor=page%2B2 ")
        );
        for request in requests {
            assert_runway_headers(&request.headers);
        }
    }

    #[tokio::test]
    async fn image_edit_submits_source_and_guidance_images() {
        let (events, requests) = run(
            |base| provider(base).edit_image(image_edit_request()),
            vec![
                (200, json!({"id": "edit-image"}).to_string()),
                (
                    200,
                    json!({"status": "SUCCEEDED", "output": ["data:image/png;base64,cG5n"]})
                        .to_string(),
                ),
            ],
        )
        .await;

        assert_eq!(files(&events), [("image/png", b"png".as_slice())]);
        assert!(requests[0].headers.starts_with("post /v1/text_to_image "));
        assert_runway_headers(&requests[0].headers);
        assert_eq!(
            requests[0].body,
            json!({
                "model": "gen4_image_turbo",
                "promptText": "Change the sky to sunset",
                "ratio": "1280:720",
                "referenceImages": [
                    {"uri": "https://example.com/input.png"},
                    {"uri": "data:image/png;base64,cG5n"}
                ]
            })
        );
    }

    #[tokio::test]
    async fn video_to_video_submits_model_specific_source_fields() {
        let source = "https://example.com/input.mp4";
        for (endpoint, request, extra, expected) in [
            (
                "post /v1/video_to_video ",
                VideoGenRequest {
                    video_references: vec![source.into()],
                    aspect_ratio: Some("9:16".into()),
                    ..video_request("aleph2")
                },
                json!({"keyframes": [{"uri": "https://example.com/guide.png", "at": 0}]}),
                json!({
                    "model": "aleph2", "promptText": "ocean waves at dusk",
                    "videoUri": source, "targetAspectRatio": "9:16",
                    "keyframes": [{"uri": "https://example.com/guide.png", "at": 0}]
                }),
            ),
            (
                "post /v1/video_to_video ",
                VideoGenRequest {
                    video_references: vec![source.into()],
                    ..video_request("seedance2_5")
                },
                json!({"mode": "edit"}),
                json!({
                    "model": "seedance2_5", "promptText": "ocean waves at dusk",
                    "promptVideo": source, "mode": "edit"
                }),
            ),
            (
                "post /v1/text_to_video ",
                VideoGenRequest {
                    video_references: vec![source.into()],
                    ..video_request("seedance2_5")
                },
                json!({}),
                json!({
                    "model": "seedance2_5", "promptText": "ocean waves at dusk",
                    "ratio": "1280:720", "referenceVideos": [{"type": "video", "uri": source}]
                }),
            ),
        ] {
            let (events, requests) = run(
                |base| provider(base).with_extra_args(extra.as_object().unwrap().clone()).generate_video(request),
                vec![
                    (200, json!({"id": "edit-video"}).to_string()),
                    (200, json!({"status": "SUCCEEDED", "output": ["data:video/mp4;base64,dmlkZW8="]}).to_string()),
                ],
            )
            .await;

            assert_eq!(files(&events), [("video/mp4", b"video".as_slice())]);
            assert!(requests[0].headers.starts_with(endpoint));
            assert_runway_headers(&requests[0].headers);
            assert_eq!(requests[0].body, expected);
        }
    }

    #[tokio::test]
    async fn text_to_video_submits_default_duration_and_ratio_for_gen45() {
        let (events, requests) = run(
            |base| provider(base).generate_video(video_request("gen4.5")),
            vec![
                (
                    200,
                    "application/json",
                    json!({"id": "task-vid-1"}).to_string(),
                ),
                (
                    200,
                    "application/json",
                    json!({
                        "id": "task-vid-1",
                        "status": "SUCCEEDED",
                        "output": ["data:video/mp4;base64,dmlkZW8="],
                        "cost": {"credits": 60}
                    })
                    .to_string(),
                ),
            ],
        )
        .await;

        assert_eq!(files(&events), [("video/mp4", b"video".as_slice())]);
        assert!(requests[0].headers.starts_with("post /v1/text_to_video "));
        assert_runway_headers(&requests[0].headers);
        assert_eq!(
            requests[0].body,
            json!({
                "model": "gen4.5",
                "promptText": "ocean waves at dusk",
                "ratio": "1280:720",
                "duration": 5,
            })
        );
    }

    #[tokio::test]
    async fn image_to_video_routes_single_first_frame_and_dual_keyframes() {
        let single = VideoGenRequest {
            duration: Some(5),
            aspect_ratio: Some("9:16".into()),
            frame_images: vec![FrameImage {
                url: "https://example.com/first.jpg".into(),
                frame_type: "first_frame".into(),
            }],
            ..video_request("gen4_turbo")
        };
        let (events, requests) = run(
            |base| provider(base).generate_video(single),
            vec![
                (
                    200,
                    "application/json",
                    json!({"id": "task-i2v-1"}).to_string(),
                ),
                (
                    200,
                    "application/json",
                    json!({
                        "id": "task-i2v-1",
                        "status": "SUCCEEDED",
                        "output": ["data:video/mp4;base64,aTJ2"],
                        "cost": {"credits": 25}
                    })
                    .to_string(),
                ),
            ],
        )
        .await;
        assert_eq!(files(&events), [("video/mp4", b"i2v".as_slice())]);
        assert!(requests[0].headers.starts_with("post /v1/image_to_video "));
        assert_eq!(
            requests[0].body,
            json!({
                "model": "gen4_turbo",
                "promptText": "ocean waves at dusk",
                "promptImage": "https://example.com/first.jpg",
                "ratio": "720:1280",
                "duration": 5,
            })
        );

        let dual = VideoGenRequest {
            resolution: Some("1080p".into()),
            aspect_ratio: Some("16:9".into()),
            duration: Some(6),
            generate_audio: Some(true),
            frame_images: vec![
                FrameImage {
                    url: "https://example.com/start.png".into(),
                    frame_type: "first_frame".into(),
                },
                FrameImage {
                    url: "https://example.com/end.png".into(),
                    frame_type: "last_frame".into(),
                },
            ],
            ..video_request("veo3.1_fast")
        };
        let (events, requests) = run(
            |base| provider(base).generate_video(dual),
            vec![
                (
                    200,
                    "application/json",
                    json!({"id": "task-i2v-2"}).to_string(),
                ),
                (
                    200,
                    "application/json",
                    json!({
                        "id": "task-i2v-2",
                        "status": "SUCCEEDED",
                        "output": ["data:video/mp4;base64,dmVv"],
                        "cost": {"credits": 90}
                    })
                    .to_string(),
                ),
            ],
        )
        .await;
        assert_eq!(files(&events), [("video/mp4", b"veo".as_slice())]);
        assert!(requests[0].headers.starts_with("post /v1/image_to_video "));
        assert_eq!(
            requests[0].body,
            json!({
                "model": "veo3.1_fast",
                "promptText": "ocean waves at dusk",
                "promptImage": [
                    {"uri": "https://example.com/start.png", "position": "first"},
                    {"uri": "https://example.com/end.png", "position": "last"},
                ],
                "ratio": "1920:1080",
                "duration": 6,
                "audio": true,
            })
        );
    }

    #[tokio::test]
    async fn invalid_inputs_fail_before_making_network_requests() {
        // Zero scripted replies: any network call would fail the test.
        let invalid_images = [
            ImageGenRequest {
                ..image_request("gen4_image_turbo")
            },
            ImageGenRequest {
                size: Some("1280x720".into()),
                aspect_ratio: Some("16:9".into()),
                ..image_request("gen4_image")
            },
            ImageGenRequest {
                n: Some(2),
                ..image_request("gen4_image")
            },
        ];
        for bad in invalid_images {
            let (events, requests) = run(
                |base| provider(base).generate_image(bad),
                Vec::<(u16, String)>::new(),
            )
            .await;
            assert!(requests.is_empty());
            assert!(!last_error(&events).is_empty());
        }

        let invalid_edits = [
            ImageEditRequest {
                edit_boxes: Vec::new(),
                images: vec![],
                ..image_edit_request()
            },
            ImageEditRequest {
                edit_boxes: Vec::new(),
                mask: Some("https://example.com/mask.png".into()),
                ..image_edit_request()
            },
        ];
        for bad in invalid_edits {
            let (events, requests) = run(
                |base| provider(base).edit_image(bad),
                Vec::<(u16, String)>::new(),
            )
            .await;
            assert!(requests.is_empty());
            assert!(!last_error(&events).is_empty());
        }

        let invalid_videos = [
            video_request("aleph2"),
            VideoGenRequest {
                video_references: vec!["https://example.com/input.mp4".into()],
                duration: Some(5),
                ..video_request("aleph2")
            },
            // gen4_turbo is image-to-video only.
            video_request("gen4_turbo"),
            // gen4_turbo does not support last_frame.
            VideoGenRequest {
                frame_images: vec![
                    FrameImage {
                        url: "https://example.com/a.png".into(),
                        frame_type: "first_frame".into(),
                    },
                    FrameImage {
                        url: "https://example.com/b.png".into(),
                        frame_type: "last_frame".into(),
                    },
                ],
                ..video_request("gen4_turbo")
            },
            // gen4.5 does not generate audio.
            VideoGenRequest {
                generate_audio: Some(true),
                ..video_request("gen4.5")
            },
            // veo3.1 accepts only 4, 6, or 8 seconds.
            VideoGenRequest {
                duration: Some(5),
                ..video_request("veo3.1")
            },
        ];
        for bad in invalid_videos {
            let (events, requests) = run(
                |base| provider(base).generate_video(bad),
                Vec::<(u16, String)>::new(),
            )
            .await;
            assert!(requests.is_empty());
            assert!(!last_error(&events).is_empty());
        }
    }

    #[tokio::test]
    async fn failed_cancelled_and_insecure_output_tasks_report_clear_errors() {
        let (events, _) = run(
            |base| provider(base).generate_video(video_request("gen4.5")),
            vec![
                (
                    200,
                    "application/json",
                    json!({"id": "task-fail"}).to_string(),
                ),
                (
                    200,
                    "application/json",
                    json!({
                        "id": "task-fail",
                        "status": "FAILED",
                        "failure": "Safety check triggered",
                        "failureCode": "SAFETY.INPUT.TEXT"
                    })
                    .to_string(),
                ),
            ],
        )
        .await;
        let err = last_error(&events);
        assert!(
            err.contains("SAFETY.INPUT.TEXT") && err.contains("Safety check triggered"),
            "{err}"
        );

        let (events, _) = run(
            |base| provider(base).generate_image(image_request("gen4_image")),
            vec![
                (
                    200,
                    "application/json",
                    json!({"id": "task-insecure"}).to_string(),
                ),
                (
                    200,
                    "application/json",
                    json!({
                        "id": "task-insecure",
                        "status": "SUCCEEDED",
                        "output": ["http://insecure.example.com/out.png"],
                        "cost": {"credits": 5}
                    })
                    .to_string(),
                ),
            ],
        )
        .await;
        assert!(last_error(&events).contains("HTTPS"));
    }

    #[tokio::test]
    async fn model_catalog_and_credit_balance_parse_official_responses() {
        let catalog = json!({
            "schemaVersion": 1,
            "models": [
                {
                    "id": "gen4.5",
                    "name": "Gen-4.5",
                    "medium": "video",
                    "entries": [
                        {"path": "/v1/text_to_video", "requestName": "gen4.5", "state": "available"},
                        {"path": "/v1/image_to_video", "requestName": "gen4.5", "state": "available"}
                    ]
                },
                {
                    "id": "gen4-turbo",
                    "name": "Gen-4 Turbo",
                    "medium": "video",
                    "entries": [
                        {"path": "/v1/image_to_video", "requestName": "gen4_turbo", "state": "available"}
                    ]
                },
                {
                    "id": "gen4-image",
                    "name": "Gen-4 Image",
                    "medium": "image",
                    "entries": [
                        {"path": "/v1/text_to_image", "requestName": "gen4_image", "state": "available"},
                        {"path": "/v1/text_to_image", "requestName": "retired_image", "state": "gated"}
                    ]
                },
                {
                    "id": "aleph2",
                    "name": "Aleph 2.0",
                    "medium": "video",
                    "entries": [
                        {"path": "/v1/video_to_video", "requestName": "aleph2", "state": "available"}
                    ]
                },
                {
                    "id": "eleven-tts",
                    "name": "Eleven TTS",
                    "medium": "audio",
                    "entries": [
                        {"path": "/v1/text_to_speech", "requestName": "eleven_v3", "state": "available"}
                    ]
                }
            ],
            "ungroupedEntries": []
        });
        let org = json!({
            "tier": {"maxMonthlyCreditSpend": 100000},
            "creditBalance": 4250,
            "usage": {"models": {}}
        });
        let server = serve(vec![
            (200, "application/json", catalog.to_string()),
            (200, "application/json", org.to_string()),
        ])
        .await;
        let client = provider(Url::parse(&server.url).unwrap());

        let models = client.list_models().await.unwrap();
        let summary: Vec<(&str, Vec<ModelCategory>)> = models
            .iter()
            .map(|m| (m.id.as_str(), m.categories.clone()))
            .collect();
        assert_eq!(
            summary,
            vec![
                (
                    "gen4.5",
                    vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo]
                ),
                (
                    "gen4_turbo",
                    vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo]
                ),
                (
                    "gen4_image",
                    vec![ModelCategory::ImageGeneration, ModelCategory::ImageEditing]
                ),
                (
                    "aleph2",
                    vec![ModelCategory::VideoGeneration, ModelCategory::VideoInput]
                ),
                ("eleven_v3", vec![ModelCategory::Tts]),
            ]
        );

        let balance = client.credit_balance().await.unwrap().unwrap();
        assert_eq!(balance.scope, CreditScope::Account);
        assert_eq!(balance.unit, CreditUnit::Credits);
        assert_eq!(balance.remaining, Some(Decimal::from(4250)));

        let requests = server.requests().await;
        assert!(requests[0].headers.starts_with("get /v1/model_catalog "));
        assert_runway_headers(&requests[0].headers);
        assert!(requests[1].headers.starts_with("get /v1/organization "));
        assert_runway_headers(&requests[1].headers);
    }
}
