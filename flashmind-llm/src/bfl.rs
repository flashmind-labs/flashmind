//! Direct Black Forest Labs FLUX image and video generation.
//!
//! BFL media endpoints are asynchronous: `POST /v1/<model>` returns an `id` and
//! a cluster-specific `polling_url`, which is polled with `x-key` until
//! `status` reaches `Ready`, then the signed `result.sample` URL is downloaded.

mod video;

use std::future::Future;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use async_stream::try_stream;
use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD};
use flashmind_types::{
    CompletionRequest, CompletionStream, CreditBalance, CreditScope, CreditUnit, FinishReason,
    ImageEditRequest, ImageGenRequest, ImageOutputFormat, LlmProvider, ModelCategory, ModelInfo,
    Provider, StreamEvent, TokenUsage, VideoGenRequest,
};
use futures_util::StreamExt;
use reqwest::{Client, Method, RequestBuilder};
use rust_decimal::Decimal;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep};
use url::Url;

use crate::fal_media::media_model;
use crate::http::{add_extra_args, http_client_builder};
use crate::media_download::{Media, data_image, download, fetch, load_image};
use crate::video_progress::Poller;

const DEFAULT_BASE_URL: &str = "https://api.bfl.ai/";
const POLL_INTERVAL: Duration = Duration::from_secs(1);
const JOB_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const CREDITS_TIMEOUT: Duration = Duration::from_secs(6);
const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Initial `"Task not found"` polls tolerated while cluster state propagates.
const MAX_NOT_FOUND_POLLS: u32 = 10;

/// Direct Black Forest Labs FLUX provider for image generation, editing, and video.
#[derive(Clone)]
pub struct BflProvider {
    api_key: SecretString,
    base_url: Url,
    client: Client,
    poll_interval: Duration,
    extra_args: Map<String, Value>,
}

impl BflProvider {
    /// Create a Black Forest Labs FLUX provider using the global BFL endpoint.
    pub fn new(api_key: impl Into<SecretString>) -> Result<Self> {
        Ok(Self {
            api_key: api_key.into(),
            base_url: Url::parse(DEFAULT_BASE_URL).context("invalid BFL base URL")?,
            client: http_client_builder()
                .timeout(Duration::from_secs(120))
                .read_timeout(Duration::from_secs(120))
                .build()
                .context("building BFL HTTP client")?,
            poll_interval: POLL_INTERVAL,
            extra_args: Map::new(),
        })
    }

    /// Override the BFL API base URL (for example `https://api.eu.bfl.ai` or
    /// `https://api.us.bfl.ai`).
    pub fn with_base_url(mut self, url: Url) -> Self {
        self.base_url = url;
        self
    }

    /// Merge extra JSON fields into submitted task payloads.
    pub fn with_extra_args(mut self, extra: Map<String, Value>) -> Self {
        self.extra_args = extra;
        self
    }

    fn authorized(&self, method: Method, url: Url) -> RequestBuilder {
        self.client
            .request(method, url)
            .header("x-key", self.api_key.expose_secret())
            .header(reqwest::header::ACCEPT, "application/json")
    }

    fn run_task(
        self,
        model: String,
        fallback_media_type: &'static str,
        build_body: impl Future<Output = Result<Value>> + Send + 'static,
    ) -> CompletionStream {
        Box::pin(try_stream! {
            let segments = model_segments(&model)?;
            let submit_url = v1_endpoint(&self.base_url, &segments)?;
            let body = build_body.await?;

            let response = self
                .authorized(Method::POST, submit_url)
                .json(&body)
                .send()
                .await
                .context("BFL task submission failed")?;
            let submitted: Submitted = serde_json::from_value(
                read_json_response(response, "submit").await?,
            )
            .context("invalid BFL submit response")?;
            validate_polling_url(&self.base_url, &submitted.polling_url)?;
            yield StreamEvent::ContentDelta(format!("bfl job submitted: {}\n", submitted.id));

            let deadline = Instant::now() + JOB_TIMEOUT;
            let mut poller = Poller::default();
            let mut seen_active = false;
            let mut not_found_polls = 0u32;
            let (samples, settled_cost) = loop {
                sleep(self.poll_interval).await;
                if Instant::now() > deadline {
                    Err(anyhow::anyhow!(
                        "Stopped waiting for BFL job {} after {} minutes. It can still finish and be charged",
                        submitted.id,
                        JOB_TIMEOUT.as_secs() / 60
                    ))?;
                }
                let poll = self.authorized(Method::GET, submitted.polling_url.clone());
                let Some(state) = poller.poll::<PollResponse>(poll, &submitted.id).await? else {
                    continue;
                };
                match state.status.as_str() {
                    "Ready" => {
                        let urls = extract_samples(&state.result)
                            .with_context(|| format!("BFL job {} returned no media URL", submitted.id))?;
                        break (urls, state.cost);
                    }
                    "Pending" | "Reasoning" | "Generating" => {
                        seen_active = true;
                        not_found_polls = 0;
                    }
                    "Task not found" if !seen_active && not_found_polls < MAX_NOT_FOUND_POLLS => {
                        not_found_polls += 1;
                    }
                    "Task not found" => {
                        Err(anyhow::anyhow!("BFL job {} was not found", submitted.id))?;
                    }
                    "Request Moderated" | "Content Moderated" => {
                        let detail = format_details(state.details.as_ref());
                        Err(anyhow::anyhow!(
                            "BFL job {} blocked by moderation ({}){detail}",
                            submitted.id,
                            state.status
                        ))?;
                    }
                    other => {
                        let detail = format_details(state.details.as_ref());
                        Err(anyhow::anyhow!(
                            "BFL job {} failed ({other}){detail}",
                            submitted.id
                        ))?;
                    }
                }
            };

            // BFL credits are priced at $0.01 USD per credit.
            if let Some(credits) = settled_cost.or(submitted.cost) {
                yield StreamEvent::Usage(TokenUsage {
                    billed_usd: Some(credits * Decimal::new(1, 2)),
                    response_model: Some(model.clone()),
                    provider: Some("bfl".into()),
                    ..Default::default()
                });
            }

            for sample in samples {
                let media = fetch_sample(&self.client, &self.base_url, &sample, self.poll_interval)
                    .await
                    .with_context(|| format!("download failed for finished BFL job {}", submitted.id))?;
                let media_type = resolve_media_type(media.media_type, &sample, fallback_media_type);
                yield StreamEvent::FileAttachment {
                    filename: String::new(),
                    media_type,
                    data: media.data,
                };
            }
            yield StreamEvent::Finished(FinishReason::Stop);
        })
    }
}

#[async_trait]
impl LlmProvider for BflProvider {
    fn name(&self) -> &str {
        "bfl"
    }

    fn provider(&self) -> Provider {
        Provider::Custom("bfl".into())
    }

    async fn credit_balance(&self) -> Result<Option<CreditBalance>> {
        #[derive(Deserialize)]
        struct CreditsResponse {
            credits: Decimal,
        }
        let url = v1_endpoint(&self.base_url, &["credits"])?;
        let response = self
            .authorized(Method::GET, url)
            .timeout(CREDITS_TIMEOUT)
            .send()
            .await
            .context("BFL credit balance request failed")?;
        let parsed: CreditsResponse =
            serde_json::from_value(read_json_response(response, "credits").await?)
                .context("invalid BFL credits response")?;
        Ok(Some(CreditBalance {
            scope: CreditScope::Account,
            unit: CreditUnit::Credits,
            remaining: Some(parsed.credits),
            total: None,
            used: None,
            resets: None,
        }))
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        Some(catalog_models())
    }

    fn complete(&self, _request: CompletionRequest) -> CompletionStream {
        Box::pin(futures_util::stream::once(async {
            Err(anyhow::anyhow!(
                "Black Forest Labs only supports image generation, editing, and video generation"
            ))
        }))
    }

    fn generate_image(&self, request: ImageGenRequest) -> CompletionStream {
        let kind = EndpointKind::classify(&request.model);
        let fallback = request
            .output_format
            .map_or_else(|| kind.default_media_type(), ImageOutputFormat::media_type);
        let model = request.model.clone();
        let client = self.client.clone();
        let base_url = self.base_url.clone();
        let extra = self.extra_args.clone();
        self.clone().run_task(model, fallback, async move {
            build_generation_body(&client, &base_url, kind, request, &extra).await
        })
    }

    fn generate_video(&self, request: VideoGenRequest) -> CompletionStream {
        let model = request.model.clone();
        let base_url = self.base_url.clone();
        let extra = self.extra_args.clone();
        self.clone().run_task(model, "video/mp4", async move {
            video::build_body(&base_url, request, &extra)
        })
    }

    fn edit_image(&self, mut request: ImageEditRequest) -> CompletionStream {
        if request.markup.is_some() {
            return crate::http::error_stream(anyhow::anyhow!(
                "BFL image editing does not support markup overlays"
            ));
        }
        if !request.image_edit_details.is_empty() {
            return crate::http::error_stream(anyhow::anyhow!(
                "BFL image editing does not support image_edit_details"
            ));
        }
        let edit_boxes = std::mem::take(&mut request.edit_boxes);
        let base_image = request.images.first().cloned();
        let output_format = request.output_format;
        let inner = {
            let kind = EndpointKind::classify(&request.model);
            let fallback = request
                .output_format
                .map_or_else(|| kind.default_media_type(), ImageOutputFormat::media_type);
            let model = request.model.clone();
            let client = self.client.clone();
            let base_url = self.base_url.clone();
            let extra = self.extra_args.clone();
            self.clone().run_task(model, fallback, async move {
                build_edit_body(&client, &base_url, kind, request, &extra).await
            })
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndpointKind {
    Flux31Image,
    Flux3Image,
    Flux3ImageKlein,
    Flux2 { max_images: usize },
    FluxKontext,
    Flux1Standard,
    Flux1Ultra,
    Flux1Fill,
    Flux1Expand,
    FluxOutpaint,
    FluxErase,
    FluxDeblur,
    FluxVto,
    Video,
}

impl EndpointKind {
    fn classify(model: &str) -> Self {
        if model.starts_with("flux-3-video")
            || model.starts_with("flux-3.1-video")
            || model.starts_with("flux-tools/video-")
        {
            Self::Video
        } else if model == "flux-3.1-image" || model.starts_with("flux-3.1-image-") {
            Self::Flux31Image
        } else if model == "flux-3-image-klein" || model.starts_with("flux-3-image-klein-") {
            Self::Flux3ImageKlein
        } else if model == "flux-3-image" || model.starts_with("flux-3-image-") {
            Self::Flux3Image
        } else if model.starts_with("flux-2-klein") {
            Self::Flux2 { max_images: 4 }
        } else if model.starts_with("flux-2-") {
            Self::Flux2 { max_images: 8 }
        } else if model.starts_with("flux-kontext-") {
            Self::FluxKontext
        } else if model == "flux-pro-1.1-ultra" || model.starts_with("flux-pro-1.1-ultra-") {
            Self::Flux1Ultra
        } else if matches!(model, "flux-pro-1.1" | "flux-pro" | "flux-dev") {
            Self::Flux1Standard
        } else if model == "flux-pro-1.0-fill" {
            Self::Flux1Fill
        } else if model == "flux-pro-1.0-expand" {
            Self::Flux1Expand
        } else if model == "flux-tools/outpainting-v1" {
            Self::FluxOutpaint
        } else if model == "flux-tools/erase-v1" {
            Self::FluxErase
        } else if model == "flux-tools/deblur-v1" {
            Self::FluxDeblur
        } else if matches!(model, "flux-tools/vto-v1" | "flux-tools/vto-v2") {
            Self::FluxVto
        } else {
            // Unlisted or newly published snapshot endpoints follow FLUX.2 inputs.
            Self::Flux2 { max_images: 8 }
        }
    }

    const fn default_media_type(self) -> &'static str {
        match self {
            Self::FluxKontext | Self::FluxOutpaint | Self::FluxErase | Self::FluxDeblur => {
                "image/png"
            }
            _ => "image/jpeg",
        }
    }
}

#[derive(Deserialize)]
struct Submitted {
    id: String,
    polling_url: Url,
    #[serde(default)]
    cost: Option<Decimal>,
}

#[derive(Deserialize)]
struct PollResponse {
    status: String,
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    details: Option<Value>,
    #[serde(default)]
    cost: Option<Decimal>,
}

fn catalog_models() -> Vec<ModelInfo> {
    use ModelCategory::{ImageEditing, ImageGeneration, StyleReference};

    let entry = |id: &str,
                 name: &str,
                 categories: Vec<ModelCategory>,
                 max_edit_images: Option<u32>,
                 style_references: Option<bool>| {
        let mut info = media_model(id.into(), Some(name.into()), categories);
        info.image.max_edit_images = max_edit_images;
        info.image.style_references = style_references;
        info
    };
    let gen_and_edit = || vec![ImageGeneration, ImageEditing, StyleReference];
    let mut models = vec![
        entry(
            "flux-3.1-image",
            "FLUX 3.1 Image",
            gen_and_edit(),
            Some(10),
            Some(true),
        ),
        entry(
            "flux-3-image",
            "FLUX 3 Image",
            gen_and_edit(),
            Some(10),
            Some(true),
        ),
        entry(
            "flux-3-image-klein",
            "FLUX 3 Image Klein",
            gen_and_edit(),
            Some(10),
            Some(true),
        ),
        entry(
            "flux-2-max",
            "FLUX.2 [max]",
            gen_and_edit(),
            Some(8),
            Some(true),
        ),
        entry(
            "flux-2-pro-preview",
            "FLUX.2 [pro] (preview)",
            gen_and_edit(),
            Some(8),
            Some(true),
        ),
        entry(
            "flux-2-pro",
            "FLUX.2 [pro]",
            gen_and_edit(),
            Some(8),
            Some(true),
        ),
        entry(
            "flux-2-flex",
            "FLUX.2 [flex]",
            gen_and_edit(),
            Some(8),
            Some(true),
        ),
        entry(
            "flux-2-klein-9b-preview",
            "FLUX.2 [klein] 9B (preview)",
            gen_and_edit(),
            Some(4),
            Some(true),
        ),
        entry(
            "flux-2-klein-9b",
            "FLUX.2 [klein] 9B",
            gen_and_edit(),
            Some(4),
            Some(true),
        ),
        entry(
            "flux-2-klein-4b",
            "FLUX.2 [klein] 4B",
            gen_and_edit(),
            Some(4),
            Some(true),
        ),
        entry(
            "flux-kontext-max",
            "FLUX.1 Kontext [max]",
            gen_and_edit(),
            Some(4),
            Some(true),
        ),
        entry(
            "flux-kontext-pro",
            "FLUX.1 Kontext [pro]",
            gen_and_edit(),
            Some(4),
            Some(true),
        ),
        entry(
            "flux-pro-1.1-ultra",
            "FLUX1.1 [pro] Ultra",
            vec![ImageGeneration, StyleReference],
            None,
            Some(true),
        ),
        entry(
            "flux-pro-1.1",
            "FLUX1.1 [pro]",
            vec![ImageGeneration, StyleReference],
            None,
            Some(true),
        ),
        entry(
            "flux-dev",
            "FLUX.1 [dev]",
            vec![ImageGeneration, StyleReference],
            None,
            Some(true),
        ),
        entry(
            "flux-pro-1.0-fill",
            "FLUX.1 Fill [pro]",
            vec![ImageEditing],
            Some(1),
            Some(false),
        ),
        entry(
            "flux-pro-1.0-expand",
            "FLUX.1 Expand [pro]",
            vec![ImageEditing],
            Some(1),
            Some(false),
        ),
        entry(
            "flux-tools/outpainting-v1",
            "FLUX Outpainting",
            vec![ImageEditing],
            Some(1),
            Some(false),
        ),
        entry(
            "flux-tools/erase-v1",
            "FLUX Erase",
            vec![ImageEditing],
            Some(1),
            Some(false),
        ),
        entry(
            "flux-tools/deblur-v1",
            "FLUX Deblur",
            vec![ImageEditing],
            Some(1),
            Some(false),
        ),
        entry(
            "flux-tools/vto-v2",
            "FLUX Virtual Try-On v2",
            vec![ImageEditing],
            Some(2),
            Some(false),
        ),
        entry(
            "flux-tools/vto-v1",
            "FLUX Virtual Try-On",
            vec![ImageEditing],
            Some(2),
            Some(false),
        ),
    ];
    models.extend(video::catalog_models());
    models
}

fn model_segments(model: &str) -> Result<Vec<&str>> {
    let segments: Vec<&str> = model.split('/').collect();
    ensure!(
        matches!(segments.len(), 1 | 2)
            && segments.iter().all(|segment| {
                !segment.is_empty()
                    && !segment.chars().all(|c| c == '.')
                    && segment
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
            }),
        "invalid BFL model ID '{model}'"
    );
    Ok(segments)
}

fn v1_endpoint(base: &Url, segments: &[&str]) -> Result<Url> {
    let mut url = base.clone();
    let has_v1 = base.path().trim_end_matches('/').rsplit('/').next() == Some("v1");
    let mut path = url
        .path_segments_mut()
        .map_err(|_| anyhow::anyhow!("invalid BFL base URL"))?;
    path.pop_if_empty();
    if !has_v1 {
        path.push("v1");
    }
    for segment in segments {
        path.push(segment);
    }
    drop(path);
    Ok(url)
}

fn is_bfl_api_host(host: Option<&str>) -> bool {
    let Some(host) = host else { return false };
    let host = host.to_ascii_lowercase();
    matches!(host.as_str(), "api.bfl.ai" | "api.bfl.ml")
        || (host.starts_with("api.") && (host.ends_with(".bfl.ai") || host.ends_with(".bfl.ml")))
}

/// Polling sends `x-key`, so the URL must stay on the configured origin or an
/// official BFL cluster host over HTTPS.
fn validate_polling_url(base_url: &Url, polling_url: &Url) -> Result<()> {
    if polling_url.origin() == base_url.origin() {
        return Ok(());
    }
    if is_bfl_api_host(base_url.host_str())
        && polling_url.scheme() == "https"
        && polling_url.port().is_none()
        && is_bfl_api_host(polling_url.host_str())
    {
        return Ok(());
    }
    bail!("BFL returned a polling URL on an untrusted host")
}

fn check_extra_args(extra: &Map<String, Value>) -> Result<()> {
    for key in ["webhook_url", "webhook_secret"] {
        ensure!(
            !extra.contains_key(key),
            "{key} is not supported with synchronous BFL polling"
        );
    }
    Ok(())
}

fn parse_pixels(value: &str) -> Option<Result<(u32, u32)>> {
    let (w, h) = value.split_once(['x', 'X'])?;
    let parse = || -> Result<(u32, u32)> {
        let width: u32 = w.parse().context("invalid image width")?;
        let height: u32 = h.parse().context("invalid image height")?;
        Ok((width, height))
    };
    Some(parse())
}

/// Encode an image input for endpoints that accept HTTPS URLs or raw base64.
fn encode_url_or_base64(base_url: &Url, value: &str) -> Result<String> {
    if value.starts_with("data:") {
        let _ = data_image(value)?;
        let (_, encoded) = value.split_once(";base64,").context("invalid data URL")?;
        return Ok(encoded.to_owned());
    }
    let url = Url::parse(value).context("invalid image URL")?;
    ensure!(
        url.scheme() == "https" || url.origin() == base_url.origin(),
        "image URL must use HTTPS"
    );
    Ok(value.to_owned())
}

/// Encode an image input for legacy FLUX.1 endpoints that require raw base64.
async fn encode_base64_only(client: &Client, base_url: &Url, value: &str) -> Result<String> {
    if value.starts_with("data:") {
        return encode_url_or_base64(base_url, value);
    }
    let url = Url::parse(value).context("invalid image URL")?;
    if url.origin() == base_url.origin() && url.scheme() == "http" {
        let media = download(&client.get(url), Duration::from_millis(50))
            .await
            .context("image download failed")?;
        return Ok(STANDARD.encode(media.data));
    }
    let image = load_image(client, value).await?;
    Ok(STANDARD.encode(image.data))
}

fn encode_image_list(
    base_url: &Url,
    values: &[String],
    max: usize,
    model: &str,
) -> Result<Vec<String>> {
    ensure!(
        values.len() <= max,
        "BFL model {model} accepts at most {max} input images"
    );
    values
        .iter()
        .map(|value| encode_url_or_base64(base_url, value))
        .collect()
}

fn insert_numbered_inputs(body: &mut Map<String, Value>, images: Vec<String>) {
    for (index, image) in images.into_iter().enumerate() {
        let key = if index == 0 {
            "input_image".to_owned()
        } else {
            format!("input_image_{}", index + 1)
        };
        body.insert(key, json!(image));
    }
}

fn insert_jpeg_or_png(
    body: &mut Map<String, Value>,
    format: Option<ImageOutputFormat>,
    model: &str,
) -> Result<()> {
    let Some(format) = format else {
        return Ok(());
    };
    ensure!(
        format != ImageOutputFormat::Webp,
        "BFL model {model} supports jpeg or png output, not webp"
    );
    body.insert("output_format".into(), json!(format));
    Ok(())
}

fn apply_flux31_sizing(
    body: &mut Map<String, Value>,
    size: Option<&str>,
    aspect_ratio: Option<&str>,
) -> Result<()> {
    if let Some(size) = size {
        if let Some(pixels) = parse_pixels(size) {
            let (width, height) = pixels?;
            ensure!(
                width >= 177 && height >= 177,
                "FLUX 3.1 Image width and height must be at least 177 pixels"
            );
            ensure!(
                aspect_ratio.is_none(),
                "BFL pixel dimensions cannot be combined with --aspect-ratio"
            );
            body.insert("width".into(), json!(width));
            body.insert("height".into(), json!(height));
            return Ok(());
        }
        let lower = size.to_ascii_lowercase();
        let normalized = if lower.ends_with("mp") {
            size.to_ascii_uppercase()
        } else {
            lower
        };
        const ALLOWED: &[&str] = &[
            "1MP",
            "2MP",
            "4MP",
            "8MP",
            "12MP",
            "16MP",
            "1k",
            "2k",
            "4k",
            "hd",
            "fhd",
            "qhd",
            "uhd",
            "match_first_image",
            "auto",
        ];
        ensure!(
            ALLOWED.contains(&normalized.as_str()),
            "FLUX 3.1 Image does not support resolution '{size}'"
        );
        body.insert("resolution".into(), json!(normalized));
    }
    if let Some(ratio) = aspect_ratio {
        body.insert("aspect_ratio".into(), json!(ratio.to_ascii_lowercase()));
    }
    Ok(())
}

fn apply_flux3_sizing(
    body: &mut Map<String, Value>,
    size: Option<&str>,
    aspect_ratio: Option<&str>,
    allow_match_input: bool,
    min_side: u32,
    model: &str,
) -> Result<()> {
    if let Some(size) = size {
        if let Some(pixels) = parse_pixels(size) {
            let (width, height) = pixels?;
            ensure!(
                width >= min_side && height >= min_side && width <= 6256 && height <= 6256,
                "BFL model {model} pixel dimensions must be between {min_side} and 6256"
            );
            ensure!(
                aspect_ratio.is_none(),
                "BFL pixel dimensions cannot be combined with --aspect-ratio"
            );
            body.insert("width".into(), json!(width));
            body.insert("height".into(), json!(height));
            return Ok(());
        }
        let normalized = size.to_ascii_lowercase();
        let valid = matches!(normalized.as_str(), "768sq" | "1k" | "1.5k" | "2k" | "4k")
            || (allow_match_input && normalized == "match_input");
        ensure!(
            valid,
            "BFL model {model} does not support resolution '{size}'"
        );
        body.insert("resolution".into(), json!(normalized));
    }
    if let Some(ratio) = aspect_ratio {
        body.insert("aspect_ratio".into(), json!(ratio.to_ascii_lowercase()));
    }
    Ok(())
}

fn apply_flux2_sizing(
    body: &mut Map<String, Value>,
    size: Option<&str>,
    aspect_ratio: Option<&str>,
    model: &str,
) -> Result<()> {
    ensure!(
        aspect_ratio.is_none(),
        "BFL model {model} uses pixel dimensions (--size WIDTHxHEIGHT) rather than --aspect-ratio"
    );
    if let Some(size) = size {
        let (width, height) = parse_pixels(size).with_context(|| {
            format!("BFL model {model} requires pixel dimensions such as 1024x1024")
        })??;
        ensure!(
            width >= 64 && height >= 64,
            "BFL model {model} width and height must be at least 64 pixels"
        );
        body.insert("width".into(), json!(width));
        body.insert("height".into(), json!(height));
    }
    Ok(())
}

async fn build_generation_body(
    client: &Client,
    base_url: &Url,
    kind: EndpointKind,
    request: ImageGenRequest,
    extra: &Map<String, Value>,
) -> Result<Value> {
    check_extra_args(extra)?;
    ensure!(
        request.n.is_none_or(|n| n == 1),
        "Black Forest Labs generates one image per request"
    );
    let allow_raw_style = matches!(kind, EndpointKind::Flux1Ultra)
        && request
            .style
            .as_deref()
            .is_some_and(|style| style.eq_ignore_ascii_case("raw"));
    ensure!(
        request.style.is_none() || allow_raw_style,
        "Black Forest Labs image generation does not support --style"
    );

    let mut body = Map::new();
    match kind {
        EndpointKind::Video => bail!(
            "BFL model {} is a video endpoint, not an image model",
            request.model
        ),
        EndpointKind::Flux1Fill
        | EndpointKind::Flux1Expand
        | EndpointKind::FluxOutpaint
        | EndpointKind::FluxErase
        | EndpointKind::FluxDeblur
        | EndpointKind::FluxVto => {
            bail!(
                "BFL model {} requires input images; use image edit",
                request.model
            );
        }
        EndpointKind::Flux31Image => {
            body.insert("prompt".into(), json!(request.prompt));
            apply_flux31_sizing(
                &mut body,
                request.size.as_deref(),
                request.aspect_ratio.as_deref(),
            )?;
            if let Some(quality) = request.quality.as_deref() {
                let mode = quality.to_ascii_lowercase();
                ensure!(
                    matches!(mode.as_str(), "fast" | "quality"),
                    "FLUX 3.1 Image --quality accepts 'fast' or 'quality'"
                );
                body.insert("mode".into(), json!(mode));
            }
            insert_jpeg_or_png(&mut body, request.output_format, &request.model)?;
            if !request.input_references.is_empty() {
                let images =
                    encode_image_list(base_url, &request.input_references, 10, &request.model)?;
                body.insert("images".into(), json!(images));
            }
        }
        EndpointKind::Flux3Image | EndpointKind::Flux3ImageKlein => {
            ensure!(
                request.quality.is_none(),
                "BFL model {} does not support --quality",
                request.model
            );
            body.insert("prompt".into(), json!(request.prompt));
            let klein = matches!(kind, EndpointKind::Flux3ImageKlein);
            apply_flux3_sizing(
                &mut body,
                request.size.as_deref(),
                request.aspect_ratio.as_deref(),
                !klein,
                if klein { 64 } else { 256 },
                &request.model,
            )?;
            if klein {
                insert_jpeg_or_png(&mut body, request.output_format, &request.model)?;
            } else {
                ensure!(
                    request.output_format.is_none(),
                    "BFL model {} does not support --format",
                    request.model
                );
            }
            if !request.input_references.is_empty() {
                let images =
                    encode_image_list(base_url, &request.input_references, 10, &request.model)?;
                body.insert("images".into(), json!(images));
            }
        }
        EndpointKind::Flux2 { max_images } => {
            ensure!(
                request.quality.is_none(),
                "BFL model {} does not support --quality",
                request.model
            );
            body.insert("prompt".into(), json!(request.prompt));
            apply_flux2_sizing(
                &mut body,
                request.size.as_deref(),
                request.aspect_ratio.as_deref(),
                &request.model,
            )?;
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
            let images = encode_image_list(
                base_url,
                &request.input_references,
                max_images,
                &request.model,
            )?;
            insert_numbered_inputs(&mut body, images);
        }
        EndpointKind::FluxKontext => {
            ensure!(
                request.quality.is_none(),
                "BFL model {} does not support --quality",
                request.model
            );
            ensure!(
                request.size.is_none(),
                "BFL model {} uses --aspect-ratio rather than --size",
                request.model
            );
            body.insert("prompt".into(), json!(request.prompt));
            if let Some(ratio) = request.aspect_ratio {
                body.insert("aspect_ratio".into(), json!(ratio));
            }
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
            let images = encode_image_list(base_url, &request.input_references, 4, &request.model)?;
            insert_numbered_inputs(&mut body, images);
        }
        EndpointKind::Flux1Standard => {
            ensure!(
                request.quality.is_none(),
                "BFL model {} does not support --quality",
                request.model
            );
            ensure!(
                request.aspect_ratio.is_none(),
                "BFL model {} uses --size WIDTHxHEIGHT rather than --aspect-ratio",
                request.model
            );
            ensure!(
                request.input_references.len() <= 1,
                "BFL model {} accepts at most 1 reference image",
                request.model
            );
            body.insert("prompt".into(), json!(request.prompt));
            if let Some(size) = request.size.as_deref() {
                let (width, height) = parse_pixels(size).with_context(|| {
                    format!(
                        "BFL model {} requires pixel dimensions such as 1024x768",
                        request.model
                    )
                })??;
                ensure!(
                    (256..=1440).contains(&width)
                        && (256..=1440).contains(&height)
                        && width % 32 == 0
                        && height % 32 == 0,
                    "BFL model {} dimensions must be multiples of 32 between 256 and 1440",
                    request.model
                );
                body.insert("width".into(), json!(width));
                body.insert("height".into(), json!(height));
            }
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
            if let Some(reference) = request.input_references.first() {
                let encoded = encode_base64_only(client, base_url, reference).await?;
                body.insert("image_prompt".into(), json!(encoded));
            }
        }
        EndpointKind::Flux1Ultra => {
            ensure!(
                request.quality.is_none(),
                "BFL model {} does not support --quality",
                request.model
            );
            ensure!(
                request.size.is_none(),
                "BFL model {} uses --aspect-ratio rather than --size",
                request.model
            );
            ensure!(
                request.input_references.len() <= 1,
                "BFL model {} accepts at most 1 reference image",
                request.model
            );
            body.insert("prompt".into(), json!(request.prompt));
            if let Some(ratio) = request.aspect_ratio {
                body.insert("aspect_ratio".into(), json!(ratio));
            }
            if allow_raw_style {
                body.insert("raw".into(), json!(true));
            }
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
            if let Some(reference) = request.input_references.first() {
                let encoded = encode_base64_only(client, base_url, reference).await?;
                body.insert("image_prompt".into(), json!(encoded));
            }
        }
    }

    add_extra_args(Value::Object(body), extra)
}

async fn build_edit_body(
    client: &Client,
    base_url: &Url,
    kind: EndpointKind,
    request: ImageEditRequest,
    extra: &Map<String, Value>,
) -> Result<Value> {
    check_extra_args(extra)?;
    ensure!(
        !request.images.is_empty(),
        "at least one input image is required"
    );

    let mut body = Map::new();
    match kind {
        EndpointKind::Video => bail!(
            "BFL model {} is a video endpoint, not an image model",
            request.model
        ),
        EndpointKind::Flux1Standard | EndpointKind::Flux1Ultra => bail!(
            "BFL model {} does not support image editing; use flux-3.1-image, flux-2-pro, flux-kontext-pro, or flux-pro-1.0-fill",
            request.model
        ),
        EndpointKind::Flux31Image => {
            let max_images = if request.mask.is_some() { 9 } else { 10 };
            let images = encode_image_list(base_url, &request.images, max_images, &request.model)?;
            body.insert("prompt".into(), json!(request.prompt));
            body.insert("images".into(), json!(images));
            if let Some(mask) = request.mask.as_deref() {
                body.insert("mask".into(), json!(encode_url_or_base64(base_url, mask)?));
            }
            apply_flux31_sizing(
                &mut body,
                request.resolution.as_deref(),
                request.aspect_ratio.as_deref(),
            )?;
            if let Some(quality) = request.quality.as_deref() {
                let mode = quality.to_ascii_lowercase();
                ensure!(
                    matches!(mode.as_str(), "fast" | "quality"),
                    "FLUX 3.1 Image --quality accepts 'fast' or 'quality'"
                );
                body.insert("mode".into(), json!(mode));
            }
            insert_jpeg_or_png(&mut body, request.output_format, &request.model)?;
        }
        EndpointKind::Flux3Image | EndpointKind::Flux3ImageKlein => {
            ensure!(
                request.mask.is_none(),
                "BFL model {} does not support --mask; use flux-3.1-image, flux-pro-1.0-fill, or flux-tools/erase-v1",
                request.model
            );
            ensure!(
                request.quality.is_none(),
                "BFL model {} does not support --quality",
                request.model
            );
            let images = encode_image_list(base_url, &request.images, 10, &request.model)?;
            body.insert("prompt".into(), json!(request.prompt));
            body.insert("images".into(), json!(images));
            let klein = matches!(kind, EndpointKind::Flux3ImageKlein);
            apply_flux3_sizing(
                &mut body,
                request.resolution.as_deref(),
                request.aspect_ratio.as_deref(),
                !klein,
                if klein { 64 } else { 256 },
                &request.model,
            )?;
            if klein {
                insert_jpeg_or_png(&mut body, request.output_format, &request.model)?;
            } else {
                ensure!(
                    request.output_format.is_none(),
                    "BFL model {} does not support --format",
                    request.model
                );
            }
        }
        EndpointKind::Flux2 { max_images } => {
            ensure!(
                request.mask.is_none(),
                "BFL model {} does not support --mask; use flux-3.1-image, flux-pro-1.0-fill, or flux-tools/erase-v1",
                request.model
            );
            ensure!(
                request.quality.is_none(),
                "BFL model {} does not support --quality",
                request.model
            );
            body.insert("prompt".into(), json!(request.prompt));
            apply_flux2_sizing(
                &mut body,
                request.resolution.as_deref(),
                request.aspect_ratio.as_deref(),
                &request.model,
            )?;
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
            let images = encode_image_list(base_url, &request.images, max_images, &request.model)?;
            insert_numbered_inputs(&mut body, images);
        }
        EndpointKind::FluxKontext => {
            ensure!(
                request.mask.is_none(),
                "BFL model {} does not support --mask",
                request.model
            );
            ensure!(
                request.quality.is_none(),
                "BFL model {} does not support --quality",
                request.model
            );
            ensure!(
                request.resolution.is_none(),
                "BFL model {} uses --aspect-ratio rather than --resolution",
                request.model
            );
            body.insert("prompt".into(), json!(request.prompt));
            if let Some(ratio) = request.aspect_ratio {
                body.insert("aspect_ratio".into(), json!(ratio));
            }
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
            let images = encode_image_list(base_url, &request.images, 4, &request.model)?;
            insert_numbered_inputs(&mut body, images);
        }
        EndpointKind::Flux1Fill => {
            ensure!(
                request.images.len() == 1,
                "FLUX.1 Fill [pro] accepts 1 input image"
            );
            ensure!(
                request.resolution.is_none()
                    && request.aspect_ratio.is_none()
                    && request.quality.is_none(),
                "FLUX.1 Fill [pro] preserves input dimensions and does not accept --resolution, --aspect-ratio, or --quality"
            );
            body.insert("prompt".into(), json!(request.prompt));
            body.insert(
                "image".into(),
                json!(encode_base64_only(client, base_url, &request.images[0]).await?),
            );
            if let Some(mask) = request.mask.as_deref() {
                body.insert(
                    "mask".into(),
                    json!(encode_base64_only(client, base_url, mask).await?),
                );
            }
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
        }
        EndpointKind::Flux1Expand => {
            ensure!(
                request.images.len() == 1,
                "FLUX.1 Expand [pro] accepts 1 input image"
            );
            ensure!(
                request.mask.is_none()
                    && request.resolution.is_none()
                    && request.aspect_ratio.is_none()
                    && request.quality.is_none(),
                "FLUX.1 Expand [pro] uses -e top/bottom/left/right rather than --mask, --resolution, --aspect-ratio, or --quality"
            );
            body.insert("prompt".into(), json!(request.prompt));
            body.insert(
                "image".into(),
                json!(encode_base64_only(client, base_url, &request.images[0]).await?),
            );
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
        }
        EndpointKind::FluxOutpaint => {
            ensure!(
                request.images.len() == 1,
                "FLUX Outpainting accepts 1 input image"
            );
            ensure!(
                request.mask.is_none() && request.aspect_ratio.is_none(),
                "FLUX Outpainting does not accept --mask or --aspect-ratio"
            );
            body.insert(
                "input_image".into(),
                json!(encode_url_or_base64(base_url, &request.images[0])?),
            );
            if !request.prompt.trim().is_empty() {
                body.insert("prompt".into(), json!(request.prompt));
            }
            if let Some(resolution) = request.resolution.as_deref() {
                let (width, height) = parse_pixels(resolution)
                    .context("FLUX Outpainting requires --resolution WIDTHxHEIGHT")??;
                ensure!(
                    width >= 64 && height >= 64,
                    "FLUX Outpainting width and height must be at least 64 pixels"
                );
                body.insert("width".into(), json!(width));
                body.insert("height".into(), json!(height));
            } else {
                ensure!(
                    extra.contains_key("width") && extra.contains_key("height"),
                    "FLUX Outpainting requires --resolution WIDTHxHEIGHT (or -e width=... -e height=...)"
                );
            }
            if let Some(quality) = request.quality.as_deref() {
                let mode = quality.to_ascii_lowercase();
                ensure!(
                    matches!(mode.as_str(), "high" | "fast"),
                    "FLUX Outpainting --quality accepts 'high' or 'fast'"
                );
                body.insert("mode".into(), json!(mode));
            }
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
        }
        EndpointKind::FluxErase => {
            ensure!(
                request.images.len() == 1,
                "FLUX Erase accepts 1 input image"
            );
            ensure!(
                request.resolution.is_none()
                    && request.aspect_ratio.is_none()
                    && request.quality.is_none(),
                "FLUX Erase does not accept --resolution, --aspect-ratio, or --quality"
            );
            let mask = request
                .mask
                .as_deref()
                .context("FLUX Erase requires --mask")?;
            body.insert(
                "image".into(),
                json!(encode_url_or_base64(base_url, &request.images[0])?),
            );
            body.insert("mask".into(), json!(encode_url_or_base64(base_url, mask)?));
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
        }
        EndpointKind::FluxDeblur => {
            ensure!(
                request.images.len() == 1,
                "FLUX Deblur accepts 1 input image"
            );
            ensure!(
                request.mask.is_none()
                    && request.resolution.is_none()
                    && request.aspect_ratio.is_none()
                    && request.quality.is_none(),
                "FLUX Deblur does not accept --mask, --resolution, --aspect-ratio, or --quality"
            );
            body.insert(
                "image".into(),
                json!(encode_url_or_base64(base_url, &request.images[0])?),
            );
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
        }
        EndpointKind::FluxVto => {
            ensure!(
                request.images.len() == 2,
                "FLUX Virtual Try-On requires 2 input images: person first, garment second"
            );
            ensure!(
                request.mask.is_none()
                    && request.resolution.is_none()
                    && request.aspect_ratio.is_none()
                    && request.quality.is_none(),
                "FLUX Virtual Try-On does not accept --mask, --resolution, --aspect-ratio, or --quality"
            );
            body.insert("prompt".into(), json!(request.prompt));
            body.insert(
                "person".into(),
                json!(encode_url_or_base64(base_url, &request.images[0])?),
            );
            body.insert(
                "garment".into(),
                json!(encode_url_or_base64(base_url, &request.images[1])?),
            );
            if let Some(format) = request.output_format {
                body.insert("output_format".into(), json!(format));
            }
        }
    }

    add_extra_args(Value::Object(body), extra)
}

async fn read_json_response(response: reqwest::Response, action: &str) -> Result<Value> {
    let status = response.status();
    let mut data = Vec::new();
    let mut chunks = response.bytes_stream();
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk.with_context(|| format!("cannot read BFL {action} response"))?;
        ensure!(
            chunk.len() <= MAX_RESPONSE_BYTES.saturating_sub(data.len()),
            "BFL {action} response exceeds 16 MiB"
        );
        data.extend_from_slice(&chunk);
    }
    ensure!(
        status.is_success(),
        "BFL {action} failed ({status}): {}",
        String::from_utf8_lossy(&data)
    );
    serde_json::from_slice(&data).with_context(|| format!("invalid BFL {action} response"))
}

fn extract_samples(result: &Option<Value>) -> Result<Vec<String>> {
    let Some(result) = result else {
        bail!("missing result payload");
    };
    if let Some(sample) = result.get("sample").and_then(Value::as_str)
        && !sample.is_empty()
    {
        return Ok(vec![sample.to_owned()]);
    }
    if let Some(samples) = result.get("samples").and_then(Value::as_array) {
        let urls: Vec<String> = samples
            .iter()
            .filter_map(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        if !urls.is_empty() {
            return Ok(urls);
        }
    }
    bail!("missing sample URL")
}

fn format_details(details: Option<&Value>) -> String {
    match details {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) if !text.is_empty() => format!(": {text}"),
        Some(other) => format!(": {other}"),
    }
}

async fn fetch_sample(
    client: &Client,
    base_url: &Url,
    sample_url: &str,
    retry_delay: Duration,
) -> Result<Media> {
    if sample_url.starts_with("data:") {
        return fetch(client, sample_url).await;
    }
    let parsed = Url::parse(sample_url).map_err(|_| anyhow::anyhow!("invalid BFL download URL"))?;
    if parsed.origin() == base_url.origin() {
        return download(&client.get(parsed), retry_delay).await;
    }
    fetch(client, sample_url).await
}

fn resolve_media_type(
    reported: Option<String>,
    sample_url: &str,
    fallback: &'static str,
) -> String {
    if fallback == "video/mp4" {
        return fallback.to_owned();
    }
    if let Some(mime) = reported.filter(|mime| mime.starts_with("image/")) {
        return mime;
    }
    if let Ok(url) = Url::parse(sample_url) {
        let path = url.path().to_ascii_lowercase();
        if path.ends_with(".png") {
            return "image/png".into();
        }
        if path.ends_with(".webp") {
            return "image/webp".into();
        }
        if path.ends_with(".jpg") || path.ends_with(".jpeg") {
            return "image/jpeg".into();
        }
    }
    fallback.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{Reply, files, last_error, run, serve_one};

    pub(super) fn test_provider(base: Url) -> BflProvider {
        BflProvider {
            poll_interval: Duration::from_millis(1),
            ..BflProvider::new("example-key").unwrap().with_base_url(base)
        }
    }

    fn gen_request(model: &str) -> ImageGenRequest {
        ImageGenRequest {
            model: model.into(),
            prompt: "a wooden chair".into(),
            size: None,
            aspect_ratio: None,
            quality: None,
            style: None,
            n: None,
            input_references: vec![],
            output_format: None,
        }
    }

    fn edit_request(model: &str, images: Vec<&str>) -> ImageEditRequest {
        ImageEditRequest {
            edit_boxes: Vec::new(),
            model: model.into(),
            prompt: "paint the chair cobalt blue".into(),
            images: images.into_iter().map(str::to_owned).collect(),
            resolution: None,
            aspect_ratio: None,
            quality: None,
            mask: None,
            output_format: None,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn flux2_generation_submits_polls_cluster_url_reports_cost_and_downloads_without_leaking_key()
     {
        let submit = json!({
            "id": "job-123",
            "polling_url": "{base}/v1/get_result?id=job-123",
            "cost": 4.5,
        });
        let pending = json!({"id": "job-123", "status": "Pending"});
        let generating = json!({"id": "job-123", "status": "Generating"});
        let ready = json!({
            "id": "job-123",
            "status": "Ready",
            "cost": 6.0,
            "result": {"sample": "{base}/delivery/out.png"},
        });
        let replies: Vec<Reply> = vec![
            (200, "application/json", submit.to_string()).into(),
            (200, "application/json", pending.to_string()).into(),
            (200, "application/json", generating.to_string()).into(),
            (200, "application/json", ready.to_string()).into(),
            (200, "image/png", "PNGDATA".to_owned()).into(),
        ];

        let mut request = gen_request("flux-2-pro");
        request.size = Some("1024x768".into());
        request.output_format = Some(ImageOutputFormat::Png);
        request.input_references = vec!["data:image/webp;base64,YQ==".into()];

        let (events, requests) = run(
            |base| {
                test_provider(base)
                    .with_extra_args(
                        serde_json::from_value(json!({"seed": 42, "safety_tolerance": 2})).unwrap(),
                    )
                    .generate_image(request)
            },
            replies,
        )
        .await;

        assert_eq!(files(&events), [("image/png", b"PNGDATA".as_slice())]);
        let billed = events.iter().find_map(|event| match event {
            Ok(StreamEvent::Usage(usage)) => usage.billed_usd,
            _ => None,
        });
        assert_eq!(billed, Some(Decimal::new(6, 2)));
        assert!(matches!(
            events.last(),
            Some(Ok(StreamEvent::Finished(FinishReason::Stop)))
        ));

        assert_eq!(requests.len(), 5);
        assert!(requests[0].headers.starts_with("post /v1/flux-2-pro "));
        assert!(requests[0].headers.contains("x-key: example-key\r\n"));
        assert_eq!(
            requests[0].body,
            json!({
                "prompt": "a wooden chair",
                "width": 1024,
                "height": 768,
                "output_format": "png",
                "input_image": "YQ==",
                "seed": 42,
                "safety_tolerance": 2,
            })
        );

        for poll in &requests[1..=3] {
            assert!(poll.headers.starts_with("get /v1/get_result?id=job-123 "));
            assert!(poll.headers.contains("x-key: example-key\r\n"));
        }
        // Signed delivery download must never carry the BFL API key.
        assert!(requests[4].headers.starts_with("get /delivery/out.png "));
        assert!(!requests[4].headers.contains("x-key"));
    }

    #[tokio::test]
    async fn flux31_edit_normalizes_tiers_forwards_mask_and_handles_initial_task_not_found() {
        let submit = json!({
            "id": "job-31",
            "polling_url": "{base}/v1/get_result?id=job-31",
        });
        let not_found = json!({"id": "job-31", "status": "Task not found"});
        let ready = json!({
            "id": "job-31",
            "status": "Ready",
            "result": {"sample": "data:image/jpeg;base64,YQ=="},
        });

        let mut request = edit_request(
            "flux-3.1-image",
            vec![
                "https://example.com/scene.jpg",
                "data:image/png;base64,Yg==",
            ],
        );
        request.resolution = Some("2K".into());
        request.aspect_ratio = Some("16:9".into());
        request.quality = Some("fast".into());
        request.mask = Some("data:image/png;base64,Yw==".into());
        request.output_format = Some(ImageOutputFormat::Jpeg);

        let (events, requests) = run(
            |base| test_provider(base).edit_image(request),
            vec![
                (200, submit.to_string()),
                (200, not_found.to_string()),
                (200, ready.to_string()),
            ],
        )
        .await;

        assert_eq!(files(&events), [("image/jpeg", b"a".as_slice())]);
        assert!(requests[0].headers.starts_with("post /v1/flux-3.1-image "));
        assert_eq!(
            requests[0].body,
            json!({
                "prompt": "paint the chair cobalt blue",
                "images": ["https://example.com/scene.jpg", "Yg=="],
                "mask": "Yw==",
                "resolution": "2k",
                "aspect_ratio": "16:9",
                "mode": "fast",
                "output_format": "jpeg",
            })
        );
    }

    #[tokio::test]
    async fn flux2_multi_image_edit_maps_numbered_input_slots() {
        let submit = json!({
            "id": "job-edit",
            "polling_url": "{base}/v1/get_result?id=job-edit",
        });
        let ready = json!({
            "id": "job-edit",
            "status": "Ready",
            "result": {"sample": "data:image/webp;base64,YQ=="},
        });
        let mut request = edit_request(
            "flux-2-klein-9b-preview",
            vec![
                "https://example.com/first.png",
                "https://example.com/second.png",
                "data:image/png;base64,Yw==",
            ],
        );
        request.resolution = Some("1024x1024".into());
        request.output_format = Some(ImageOutputFormat::Webp);

        let (events, requests) = run(
            |base| test_provider(base.join("v1/").unwrap()).edit_image(request),
            vec![(200, submit.to_string()), (200, ready.to_string())],
        )
        .await;

        assert_eq!(files(&events), [("image/webp", b"a".as_slice())]);
        // Base URL ending in `/v1/` must not double `/v1/v1/`.
        assert!(
            requests[0]
                .headers
                .starts_with("post /v1/flux-2-klein-9b-preview ")
        );
        assert_eq!(
            requests[0].body,
            json!({
                "prompt": "paint the chair cobalt blue",
                "input_image": "https://example.com/first.png",
                "input_image_2": "https://example.com/second.png",
                "input_image_3": "Yw==",
                "width": 1024,
                "height": 1024,
                "output_format": "webp",
            })
        );
    }

    #[tokio::test]
    async fn kontext_and_fill_and_tools_use_their_documented_wire_shapes() {
        let base = Url::parse("https://api.bfl.ai/").unwrap();
        let client = http_client_builder().build().unwrap();
        let extra = Map::new();

        let mut kontext = edit_request("flux-kontext-pro", vec!["https://example.com/a.png"]);
        kontext.aspect_ratio = Some("3:4".into());
        let body = build_edit_body(&client, &base, EndpointKind::FluxKontext, kontext, &extra)
            .await
            .unwrap();
        assert_eq!(
            body,
            json!({
                "prompt": "paint the chair cobalt blue",
                "input_image": "https://example.com/a.png",
                "aspect_ratio": "3:4",
            })
        );

        let mut fill = edit_request("flux-pro-1.0-fill", vec!["data:image/png;base64,YQ=="]);
        fill.mask = Some("data:image/png;base64,Yg==".into());
        let body = build_edit_body(&client, &base, EndpointKind::Flux1Fill, fill, &extra)
            .await
            .unwrap();
        assert_eq!(
            body,
            json!({
                "prompt": "paint the chair cobalt blue",
                "image": "YQ==",
                "mask": "Yg==",
            })
        );

        let vto = edit_request(
            "flux-tools/vto-v2",
            vec![
                "https://example.com/person.jpg",
                "https://example.com/coat.jpg",
            ],
        );
        let body = build_edit_body(&client, &base, EndpointKind::FluxVto, vto, &extra)
            .await
            .unwrap();
        assert_eq!(
            body,
            json!({
                "prompt": "paint the chair cobalt blue",
                "person": "https://example.com/person.jpg",
                "garment": "https://example.com/coat.jpg",
            })
        );
    }

    #[tokio::test]
    async fn moderation_errors_and_untrusted_polling_hosts_abort_cleanly() {
        let untrusted = json!({
            "id": "job-bad",
            "polling_url": "https://example.com/v1/get_result?id=job-bad",
        });
        let (events, _) = run(
            |base| test_provider(base).generate_image(gen_request("flux-2-pro")),
            vec![(200, untrusted.to_string())],
        )
        .await;
        assert!(last_error(&events).contains("untrusted host"));

        let submit = json!({
            "id": "job-mod",
            "polling_url": "{base}/v1/get_result?id=job-mod",
        });
        let moderated = json!({
            "id": "job-mod",
            "status": "Content Moderated",
            "details": {"reason": "policy"},
        });
        let (events, _) = run(
            |base| test_provider(base).generate_image(gen_request("flux-2-pro")),
            vec![(200, submit.to_string()), (200, moderated.to_string())],
        )
        .await;
        let err = last_error(&events);
        assert!(
            err.contains("blocked by moderation") && err.contains("Content Moderated"),
            "{err}"
        );
    }

    #[test]
    fn polling_url_allows_bfl_regional_clusters_over_https_only() {
        let global = Url::parse("https://api.bfl.ai/").unwrap();
        let regional = Url::parse("https://api.eu.bfl.ai/v1").unwrap();
        for base in [&global, &regional] {
            for cluster in [
                "https://api.bfl.ai/v1/get_result?id=1",
                "https://api.us1.bfl.ai/v1/get_result?id=1",
                "https://api.eu4.bfl.ai/v1/get_result?id=1",
            ] {
                assert!(
                    validate_polling_url(base, &Url::parse(cluster).unwrap()).is_ok(),
                    "{cluster}"
                );
            }
            for rejected in [
                "http://api.us1.bfl.ai/v1/get_result?id=1",
                "https://delivery.us1.bfl.ai/sample.jpg",
                "https://api.bfl.ai:8443/v1/get_result?id=1",
                "https://example.com/v1/get_result?id=1",
            ] {
                assert!(
                    validate_polling_url(base, &Url::parse(rejected).unwrap()).is_err(),
                    "{rejected}"
                );
            }
        }
    }

    #[tokio::test]
    async fn invalid_options_fail_before_submitting_any_http_request() {
        let base = Url::parse("http://127.0.0.1:9/").unwrap();
        let provider = test_provider(base);

        let mut multiple = gen_request("flux-2-pro");
        multiple.n = Some(2);

        let mut flux2_ratio = gen_request("flux-2-pro");
        flux2_ratio.aspect_ratio = Some("16:9".into());

        let mut flux31_webp = gen_request("flux-3.1-image");
        flux31_webp.output_format = Some(ImageOutputFormat::Webp);

        let mut flux1_bad_step = gen_request("flux-pro-1.1");
        flux1_bad_step.size = Some("1000x1000".into());

        for bad in [multiple, flux2_ratio, flux31_webp, flux1_bad_step] {
            let events: Vec<_> = provider.generate_image(bad).collect().await;
            assert!(events.last().unwrap().is_err());
        }

        let too_many_klein = edit_request(
            "flux-2-klein-4b",
            vec![
                "https://example.com/1.png",
                "https://example.com/2.png",
                "https://example.com/3.png",
                "https://example.com/4.png",
                "https://example.com/5.png",
            ],
        );
        let flux1_edit = edit_request("flux-pro-1.1", vec!["https://example.com/1.png"]);
        let erase_no_mask = edit_request("flux-tools/erase-v1", vec!["https://example.com/1.png"]);
        for bad in [too_many_klein, flux1_edit, erase_no_mask] {
            let events: Vec<_> = provider.edit_image(bad).collect().await;
            assert!(events.last().unwrap().is_err());
        }
    }

    #[tokio::test]
    async fn credit_balance_queries_v1_credits_with_x_key() {
        let server = serve_one(200, "application/json", r#"{"credits": 125.5}"#.into()).await;
        let provider = test_provider(Url::parse(&server.url).unwrap());
        let balance = provider.credit_balance().await.unwrap().unwrap();
        let request = server.request().await;
        assert!(request.headers.starts_with("get /v1/credits "));
        assert!(request.headers.contains("x-key: example-key\r\n"));
        assert_eq!(balance.scope, CreditScope::Account);
        assert_eq!(balance.unit, CreditUnit::Credits);
        assert_eq!(balance.remaining, Some(Decimal::new(1255, 1)));
    }

    #[test]
    fn model_segments_reject_traversal_and_invalid_paths() {
        for valid in ["flux-2-pro", "flux-3.1-image", "flux-tools/erase-v1"] {
            assert!(model_segments(valid).is_ok(), "{valid}");
        }
        for invalid in ["", "flux/../credits", "a/b/c", "../flux-2-pro", "flux?x=1"] {
            assert!(model_segments(invalid).is_err(), "{invalid}");
        }
    }
}
