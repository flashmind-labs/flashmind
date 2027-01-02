//! Image and video generation through the fal queue.
//!
//! Every fal model has its own input names and value types, so a request is
//! fitted to the input schema that fal publishes for the model. An option that
//! the model does not have is an error before the job is paid for.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use async_stream::try_stream;
use flashmind_types::{
    CompletionStream, FinishReason, ImageGenRequest, ImagePriceUnit, ModelCapabilities,
    ModelCategory, ModelInfo, StreamEvent, VideoGenRequest, VideoModelCapabilities,
};
use futures_util::StreamExt;
use futures_util::future::join_all;
use futures_util::stream::FuturesUnordered;
use reqwest::{Client, RequestBuilder, StatusCode, header};
use rust_decimal::Decimal;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep, sleep_until, timeout_at};
use url::Url;

use crate::http::{http_client, retry_after_delay};
use crate::media_download::fetch;
use crate::video_progress::{JobProgress, Poller};

const POLL_INTERVAL: Duration = Duration::from_secs(5);
const JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const FIRST_FRAME_INPUTS: &[&str] = &["start_image_url", "first_frame_url", "image_url"];
const REFERENCE_IMAGE_INPUTS: &[&str] = &["reference_image_urls", "image_urls"];
const AUDIO_LIST_INPUTS: &[&str] = &["reference_audio_urls", "audio_urls"];
const AUDIO_INPUT: &str = "audio_url";
const CATALOG_TIMEOUT: Duration = Duration::from_secs(5);
/// Bounds the catalog, which has several pages of 100 models per category.
const CATALOG_PAGES: usize = 20;
/// fal `/v1/models/pricing` accepts 1 to 50 `endpoint_id` parameters per request.
const PRICING_BATCH_SIZE: usize = 50;
/// fal documents no rate limit. Eight requests at once got 429 replies.
const PRICING_CONCURRENCY: usize = 2;
/// Caps pricing requests, with retries and the splits of batches that fal rejects.
const PRICING_REQUESTS: usize = 300;
/// Time from the start of a model list until pricing stops, so that a caller
/// with an 8 s timeout still gets the catalog and the prices read so far.
const PRICING_DEADLINE: Duration = Duration::from_secs(7);
/// Shortest wait after a 429 reply. It doubles up to
/// eight times this.
const PRICING_RETRY_DELAY: Duration = Duration::from_millis(500);
/// Keeps a large `Retry-After` from overflowing the clock.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);
/// How long a price, or the lack of one, is used before fal is asked again.
const PRICE_TTL: Duration = Duration::from_secs(60 * 60);
/// Far above the catalog of a few accounts. A full cache starts over.
const PRICE_CACHE_ENTRIES: usize = 20_000;

/// Prices read so far, so that a model list that ran out of time is finished by
/// the next one. It is process-wide because a `FalQueue` lives for one call.
static PRICE_CACHE: LazyLock<Mutex<HashMap<PriceKey, CachedPrice>>> = LazyLock::new(Mutex::default);

#[derive(Clone)]
pub(crate) struct FalQueue {
    pub(crate) client: Client,
    pub(crate) key: SecretString,
    pub(crate) queue_url: Url,
    pub(crate) schema_url: Url,
    pub(crate) catalog_url: Url,
    pub(crate) poll_interval: Duration,
    pub(crate) pricing_retry_delay: Duration,
    pub(crate) extra: Map<String, Value>,
}

/// fal prices can differ between accounts, so each URL and API key has its own.
#[derive(Clone, PartialEq, Eq, Hash)]
struct PriceKey {
    account: u64,
    endpoint_id: String,
}

struct CachedPrice {
    /// `None` when fal has no price for the model.
    price: Option<EndpointPrice>,
    read_at: Instant,
}

impl CachedPrice {
    fn is_fresh(&self) -> bool {
        self.read_at.elapsed() < PRICE_TTL
    }
}

fn price_cache() -> MutexGuard<'static, HashMap<PriceKey, CachedPrice>> {
    // Each entry is written whole, so a poisoned cache is still valid.
    PRICE_CACHE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn cache_price(account: u64, endpoint_id: String, price: Option<EndpointPrice>) {
    let mut cache = price_cache();
    if cache.len() >= PRICE_CACHE_ENTRIES {
        cache.clear();
    }
    let read_at = Instant::now();
    cache.insert(
        PriceKey {
            account,
            endpoint_id,
        },
        CachedPrice { price, read_at },
    );
}

/// Path segments of a fal model ID.
pub(crate) fn model_segments(model: &str) -> Result<Vec<&str>> {
    let segments: Vec<_> = model.split('/').collect();
    ensure!(
        segments.len() >= 2
            && segments.iter().all(|segment| !segment.is_empty()
                && !segment.chars().all(|c| c == '.')
                && segment
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))),
        "invalid fal model ID"
    );
    Ok(segments)
}

/// The model's input schema and the request body under construction.
struct Input<'a> {
    model: &'a str,
    schema: &'a Value,
    properties: &'a Map<String, Value>,
    body: Map<String, Value>,
}

fn resolve<'a>(schema: &'a Value, mut node: &'a Value) -> &'a Value {
    // Bounded, so that a reference loop ends.
    for _ in 0..8 {
        let Some(target) = node
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| schema.pointer(reference.trim_start_matches('#')))
        else {
            break;
        };
        node = target;
    }
    node
}

/// The types an input accepts, with `anyOf` and similar lists opened.
fn accepted<'a>(schema: &'a Value, node: &'a Value) -> Vec<&'a Value> {
    let node = resolve(schema, node);
    let nested = ["anyOf", "oneOf", "allOf"]
        .iter()
        .filter_map(|key| node.get(key)?.as_array())
        .flatten();
    let mut types: Vec<_> = nested.map(|node| resolve(schema, node)).collect();
    types.push(node);
    types
}

/// Whether an enum value stands for `wanted`: `8` also matches `"8s"`.
fn same_value(value: &Value, wanted: &str) -> bool {
    let text = match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    text.eq_ignore_ascii_case(wanted)
        || wanted.bytes().all(|byte| byte.is_ascii_digit())
            && text.strip_suffix('s').is_some_and(|text| text == wanted)
}

impl<'a> Input<'a> {
    fn new(model: &'a str, schema: &'a Value, prompt: String) -> Result<Self> {
        let properties = schema
            .get("paths")
            .and_then(Value::as_object)
            .into_iter()
            .flat_map(Map::values)
            .find_map(|path| {
                path.pointer("/post/requestBody/content")?
                    .get("application/json")?
                    .get("schema")
            })
            .map(|input| resolve(schema, input))
            .and_then(|input| input.get("properties")?.as_object())
            .with_context(|| format!("fal publishes no input schema for {model}"))?;
        let mut input = Self {
            model,
            schema,
            properties,
            body: Map::new(),
        };
        input.scalar("prompt", &["prompt"], &prompt)?;
        Ok(input)
    }

    fn types(&self, name: &str) -> Vec<&'a Value> {
        self.properties
            .get(name)
            .map(|node| accepted(self.schema, node))
            .unwrap_or_default()
    }

    fn has_type(&self, name: &str, wanted: &str) -> bool {
        self.types(name)
            .iter()
            .any(|node| node.get("type").and_then(Value::as_str) == Some(wanted))
    }

    fn unsupported<T>(&self, option: &str) -> Result<T> {
        let mut names: Vec<_> = self.properties.keys().map(String::as_str).collect();
        names.sort_unstable();
        bail!(
            "fal model {} does not support {option}. Its inputs are: {}",
            self.model,
            names.join(", ")
        )
    }

    /// Set the first of `names` that the model has, as the type it asks for.
    fn scalar(&mut self, option: &str, names: &[&str], wanted: &str) -> Result<()> {
        let Some(name) = names
            .iter()
            .find(|name| self.properties.contains_key(**name))
        else {
            return self.unsupported(option);
        };
        let types = self.types(name);
        let choices: Vec<_> = types
            .iter()
            .filter_map(|node| node.get("enum")?.as_array())
            .flatten()
            .collect();
        let value = if let Some(choice) = choices.iter().find(|choice| same_value(choice, wanted)) {
            (*choice).clone()
        } else if !choices.is_empty() {
            let choices: Vec<_> = choices.iter().map(ToString::to_string).collect();
            bail!(
                "fal model {} does not support {option} {wanted}. It accepts: {}",
                self.model,
                choices.join(", ")
            );
        } else if self.has_type(name, "integer") || self.has_type(name, "number") {
            json!(
                wanted
                    .parse::<u32>()
                    .with_context(|| format!("{option} must be a whole number"))?
            )
        } else if self.has_type(name, "string") {
            json!(wanted)
        } else {
            return self.unsupported(option);
        };
        self.body.insert((*name).to_owned(), value);
        Ok(())
    }

    fn optional(&mut self, option: &str, names: &[&str], wanted: Option<&str>) -> Result<()> {
        wanted.map_or(Ok(()), |wanted| self.scalar(option, names, wanted))
    }

    fn typed(&mut self, option: &str, names: &[&str], kind: &str, value: Value) -> Result<()> {
        match names.iter().find(|name| self.has_type(name, kind)) {
            Some(name) => {
                self.body.insert((*name).to_owned(), value);
                Ok(())
            }
            None => self.unsupported(option),
        }
    }

    fn list(&mut self, option: &str, names: &[&str], values: Vec<String>) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        self.typed(option, names, "array", json!(values))
    }

    /// Models take a list of audio files, or a single one as `audio_url`.
    fn audio(&mut self, mut urls: Vec<String>) -> Result<()> {
        if urls.len() == 1
            && !AUDIO_LIST_INPUTS
                .iter()
                .any(|name| self.has_type(name, "array"))
            && self.has_type(AUDIO_INPUT, "string")
        {
            let url = urls.remove(0);
            return self.typed("audio input", &[AUDIO_INPUT], "string", json!(url));
        }
        self.list("audio input", AUDIO_LIST_INPUTS, urls)
    }

    /// fal sizes images in one of three ways: pixels or a named size in
    /// `image_size`, a tier in `resolution`, or a ratio in `aspect_ratio`.
    fn image_size(&mut self, size: Option<&str>, ratio: Option<&str>) -> Result<()> {
        if let Some(size) = size {
            let pixels = size
                .split_once(['x', 'X'])
                .and_then(|(width, height)| Some((width.parse().ok()?, height.parse().ok()?)));
            match pixels {
                Some::<(u32, u32)>((width, height)) => self.typed(
                    "a size in pixels",
                    &["image_size"],
                    "object",
                    json!({"width": width, "height": height}),
                )?,
                None => self.scalar("size", &["resolution", "image_size"], size)?,
            }
        }
        let Some(ratio) = ratio else { return Ok(()) };
        if self.properties.contains_key("aspect_ratio") {
            return self.scalar("aspect ratio", &["aspect_ratio"], ratio);
        }
        ensure!(
            !self.body.contains_key("image_size"),
            "fal model {} takes a size or an aspect ratio, not both",
            self.model
        );
        let named = match ratio {
            "1:1" => "square_hd",
            "4:3" => "landscape_4_3",
            "16:9" => "landscape_16_9",
            "3:4" => "portrait_4_3",
            "9:16" => "portrait_16_9",
            other => other,
        };
        self.scalar("aspect ratio", &["image_size"], named)
    }

    fn into_body(self, extra: &Map<String, Value>) -> Result<Value> {
        crate::http::add_extra_args(Value::Object(self.body), extra)
    }
}

fn image_body(
    request: ImageGenRequest,
    schema: &Value,
    extra: &Map<String, Value>,
) -> Result<Value> {
    let mut input = Input::new(&request.model, schema, request.prompt)?;
    input.image_size(request.size.as_deref(), request.aspect_ratio.as_deref())?;
    input.optional("quality", &["quality"], request.quality.as_deref())?;
    input.optional("style", &["style"], request.style.as_deref())?;
    let count = request.n.map(|n| n.to_string());
    input.optional("the number of images", &["num_images"], count.as_deref())?;
    let format = request.output_format.map(|format| format.to_string());
    input.optional("output format", &["output_format"], format.as_deref())?;
    input.list(
        "reference images",
        &["image_urls", "reference_image_urls"],
        request.input_references,
    )?;
    input.into_body(extra)
}

fn video_capabilities(schema: &Value) -> Result<VideoModelCapabilities> {
    let input = Input::new("", schema, String::new())?;
    let references = REFERENCE_IMAGE_INPUTS
        .iter()
        .find(|name| input.has_type(name, "array"));
    let max_reference_images = references.and_then(|name| {
        input
            .types(name)
            .iter()
            .find_map(|node| node.get("maxItems")?.as_u64())
            .and_then(|max| u32::try_from(max).ok())
    });
    Ok(VideoModelCapabilities {
        first_frame: Some(
            FIRST_FRAME_INPUTS
                .iter()
                .any(|name| input.has_type(name, "string")),
        ),
        reference_images: Some(references.is_some()),
        max_reference_images,
        audio_references: Some(
            AUDIO_LIST_INPUTS
                .iter()
                .any(|name| input.has_type(name, "array"))
                || input.has_type(AUDIO_INPUT, "string"),
        ),
    })
}

fn video_body(
    request: VideoGenRequest,
    schema: &Value,
    extra: &Map<String, Value>,
) -> Result<Value> {
    let mut input = Input::new(&request.model, schema, request.description)?;
    input.optional("resolution", &["resolution"], request.resolution.as_deref())?;
    input.optional(
        "aspect ratio",
        &["aspect_ratio"],
        request.aspect_ratio.as_deref(),
    )?;
    let duration = request.duration.map(|seconds| seconds.to_string());
    input.optional("duration", &["duration"], duration.as_deref())?;
    if let Some(audio) = request.generate_audio {
        input.typed(
            "turning sound on or off",
            &["generate_audio", "audio", "generate_audio_switch"],
            "boolean",
            json!(audio),
        )?;
    }
    for frame in request.frame_images {
        match frame.frame_type.as_str() {
            "first_frame" => input.typed(
                "a first frame",
                FIRST_FRAME_INPUTS,
                "string",
                json!(frame.url),
            )?,
            "last_frame" => input.typed(
                "a last frame",
                &["end_image_url", "last_frame_url", "tail_image_url"],
                "string",
                json!(frame.url),
            )?,
            other => bail!("unknown frame type {other}"),
        }
    }
    input.list(
        "reference images",
        REFERENCE_IMAGE_INPUTS,
        request.input_references,
    )?;
    input.list(
        "reference videos",
        &["reference_video_urls", "video_urls"],
        request.video_references,
    )?;
    input.audio(request.audio_references)?;
    input.into_body(extra)
}

#[derive(Deserialize)]
struct Submitted {
    request_id: String,
    status_url: Url,
    response_url: Url,
}

#[derive(Deserialize)]
struct QueueStatus {
    status: String,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize)]
struct Output {
    #[serde(default)]
    images: Vec<File>,
    #[serde(default)]
    video: Option<File>,
}

#[derive(Deserialize)]
struct File {
    url: String,
    #[serde(default)]
    content_type: Option<String>,
}

async fn json_reply(request: RequestBuilder, action: &str) -> Result<Value> {
    let response = request
        .send()
        .await
        .with_context(|| format!("fal {action} request failed"))?;
    let status = response.status();
    let body = response
        .text()
        .await
        .with_context(|| format!("cannot read the fal {action} response"))?;
    ensure!(
        status.is_success(),
        "fal {action} failed ({status}): {body}"
    );
    serde_json::from_str(&body).with_context(|| format!("invalid fal {action} response"))
}

impl FalQueue {
    fn authorized(&self, request: RequestBuilder) -> RequestBuilder {
        request.header("Authorization", format!("Key {}", self.key.expose_secret()))
    }

    async fn schema(&self, model: &str) -> Result<Value> {
        let request = self
            .client
            .get(self.schema_url.clone())
            .query(&[("endpoint_id", model)]);
        json_reply(request, "model schema").await
    }

    /// Results go away soon after the job ends, so a job is polled to its end
    /// and downloaded in one go.
    fn run(
        self,
        model: String,
        media_type: &'static str,
        body: impl FnOnce(&Value) -> Result<Value> + Send + 'static,
    ) -> CompletionStream {
        Box::pin(try_stream! {
            let mut submit_url = self.queue_url.clone();
            submit_url
                .path_segments_mut()
                .map_err(|_| anyhow::anyhow!("invalid fal queue URL"))?
                .pop_if_empty()
                .extend(model_segments(&model)?);
            let body = body(&self.schema(&model).await?)?;

            let submit = self.authorized(self.client.post(submit_url)).json(&body);
            let job: Submitted = serde_json::from_value(json_reply(submit, "submit").await?)
                .context("invalid fal submit response")?;
            for url in [&job.status_url, &job.response_url] {
                if url.origin() != self.queue_url.origin() {
                    Err(anyhow::anyhow!("fal returned a job URL on another host"))?;
                }
            }
            yield StreamEvent::ContentDelta(format!("fal job submitted: {}\n", job.request_id));

            let deadline = Instant::now() + JOB_TIMEOUT;
            let mut progress = JobProgress::new();
            let mut poller = Poller::default();
            loop {
                sleep(self.poll_interval).await;
                if Instant::now() > deadline {
                    Err(anyhow::anyhow!(
                        "Stopped waiting for fal job {} after {} minutes. It can still finish and be charged",
                        job.request_id,
                        JOB_TIMEOUT.as_secs() / 60
                    ))?;
                }
                let poll = self.authorized(self.client.get(job.status_url.clone()));
                match poller.poll::<QueueStatus>(poll, &job.request_id).await? {
                    // Failed and cancelled jobs are completed too, with an error.
                    Some(status) if status.status == "COMPLETED" => {
                        if let Some(error) = status.error.filter(|error| !error.is_null()) {
                            let error = error.as_str().map_or_else(|| error.to_string(), str::to_owned);
                            Err(anyhow::anyhow!("fal job {} failed: {error}", job.request_id))?;
                        }
                        break;
                    }
                    Some(status) => {
                        if let Some(line) = progress.line(&status.status) {
                            yield StreamEvent::ContentDelta(format!("{line}\n"));
                        }
                    }
                    None => {}
                }
            }

            let result = self.authorized(self.client.get(job.response_url.clone()));
            let output: Output = serde_json::from_value(json_reply(result, "result").await?)
                .context("invalid fal result")?;
            let files: Vec<_> = output.images.into_iter().chain(output.video).collect();
            if files.is_empty() {
                Err(anyhow::anyhow!("fal job {} returned no file", job.request_id))?;
            }
            for file in files {
                let media = fetch(&self.client, &file.url)
                    .await
                    .with_context(|| format!("download failed for finished fal job {}", job.request_id))?;
                yield StreamEvent::FileAttachment {
                    filename: String::new(),
                    media_type: file
                        .content_type
                        .or(media.media_type)
                        .unwrap_or_else(|| media_type.to_owned()),
                    data: media.data,
                };
            }
            yield StreamEvent::Finished(FinishReason::Stop);
        })
    }

    pub(crate) fn generate_image(self, request: ImageGenRequest) -> CompletionStream {
        let extra = self.extra.clone();
        self.run(request.model.clone(), "image/png", move |schema| {
            image_body(request, schema, &extra)
        })
    }

    pub(crate) fn generate_video(self, request: VideoGenRequest) -> CompletionStream {
        let extra = self.extra.clone();
        self.run(request.model.clone(), "video/mp4", move |schema| {
            video_body(request, schema, &extra)
        })
    }

    pub(crate) async fn video_capabilities(&self, model: &str) -> Result<VideoModelCapabilities> {
        video_capabilities(&self.schema(model).await?)
    }

    async fn category_page(&self, category: &str, cursor: Option<String>) -> Result<CatalogPage> {
        let mut request = self.client.get(self.catalog_url.clone()).query(&[
            ("category", category),
            ("status", "active"),
            ("limit", "100"),
        ]);
        if let Some(cursor) = cursor {
            request = request.query(&[("cursor", cursor)]);
        }
        let request = self.authorized(request).timeout(CATALOG_TIMEOUT);
        Ok(serde_json::from_value(
            json_reply(request, "model list").await?,
        )?)
    }

    async fn category_models(&self, category: &str) -> Result<Vec<CatalogModel>> {
        let mut models = Vec::new();
        let mut cursor = None;
        for _ in 0..CATALOG_PAGES {
            let page = match self.category_page(category, cursor.clone()).await {
                Ok(page) => page,
                Err(error) if models.is_empty() => return Err(error),
                Err(error) => {
                    tracing::warn!(%error, category, "Could not read every page of the fal catalog");
                    break;
                }
            };
            models.extend(page.models);
            cursor = page.next_cursor;
            if cursor.is_none() {
                break;
            }
        }
        if cursor.is_some() {
            tracing::warn!(category, "The fal catalog list is incomplete");
        }
        Ok(models)
    }

    fn pricing_url(&self) -> Result<Url> {
        let mut url = self.catalog_url.clone();
        url.path_segments_mut()
            .map_err(|_| anyhow::anyhow!("invalid fal catalog URL"))?
            .pop_if_empty()
            .push("pricing");
        Ok(url)
    }

    async fn pricing_page(
        &self,
        url: Url,
        request: PricingRequest,
        start: Instant,
    ) -> (PricingRequest, Result<PricingReply>) {
        sleep_until(start).await;
        let reply = self.pricing_reply(url, &request).await;
        (request, reply)
    }

    async fn pricing_reply(&self, url: Url, request: &PricingRequest) -> Result<PricingReply> {
        let query: Vec<_> = request
            .endpoint_ids
            .iter()
            .map(|id| ("endpoint_id", id.as_str()))
            .collect();
        let mut builder = self.client.get(url).query(&query);
        if let Some(cursor) = &request.cursor {
            builder = builder.query(&[("cursor", cursor)]);
        }
        let response = self
            .authorized(builder)
            .timeout(CATALOG_TIMEOUT)
            .send()
            .await
            .context("fal model pricing request failed")?;
        let status = response.status();
        match status {
            StatusCode::NOT_FOUND => return Ok(PricingReply::NotFound),
            StatusCode::TOO_MANY_REQUESTS => {
                let retry_after = response
                    .headers()
                    .get(header::RETRY_AFTER)
                    .and_then(|value| value.to_str().ok())
                    .and_then(|value| retry_after_delay(value, chrono::Utc::now()));
                return Ok(PricingReply::RateLimited(retry_after));
            }
            _ => {}
        }
        let body = response
            .text()
            .await
            .context("cannot read the fal model pricing response")?;
        ensure!(
            status.is_success(),
            "fal model pricing failed ({status}): {body}"
        );
        let page = serde_json::from_str(&body).context("invalid fal model pricing response")?;
        Ok(PricingReply::Page(page))
    }

    fn price_account(&self, url: &Url) -> u64 {
        let mut hasher = DefaultHasher::new();
        url.as_str().hash(&mut hasher);
        self.key.expose_secret().hash(&mut hasher);
        hasher.finish()
    }

    /// Reads into the cache the prices it lacks. Each reply is cached as it
    /// arrives, so that a dropped call keeps what it read. fal rejects a whole batch for one ID that it
    /// cannot price, so such a batch is split until that ID is alone.
    async fn read_prices(
        &self,
        url: Url,
        account: u64,
        endpoint_ids: &[String],
        deadline: Instant,
    ) {
        let missing: Vec<_> = {
            let cache = price_cache();
            endpoint_ids
                .iter()
                .filter(|id| {
                    let key = PriceKey {
                        account,
                        endpoint_id: (*id).clone(),
                    };
                    !cache.get(&key).is_some_and(CachedPrice::is_fresh)
                })
                .cloned()
                .collect()
        };
        // First in, first out: every whole batch is asked before any split.
        let mut pending: VecDeque<_> = missing
            .chunks(PRICING_BATCH_SIZE)
            .map(|batch| PricingRequest::new(batch.to_vec()))
            .collect();
        let mut running = FuturesUnordered::new();
        let mut requests_left = PRICING_REQUESTS;
        let mut resume_at = Instant::now();
        let mut retry_delay = self.pricing_retry_delay;
        let mut failed = false;
        loop {
            while running.len() < PRICING_CONCURRENCY && requests_left > 0 && resume_at < deadline {
                let Some(request) = pending.pop_front() else {
                    break;
                };
                requests_left -= 1;
                running.push(self.pricing_page(url.clone(), request, resume_at));
            }
            let Ok(Some((mut request, reply))) = timeout_at(deadline, running.next()).await else {
                break;
            };
            match reply {
                Ok(PricingReply::Page(page)) => {
                    retry_delay = self.pricing_retry_delay;
                    for price in page.prices {
                        cache_price(account, price.endpoint_id.clone(), Some(price));
                    }
                    request.cursor = page.next_cursor.filter(|next| !next.is_empty());
                    request.page += 1;
                    if request.cursor.is_none() {
                        // fal may leave a model without a price out of the reply.
                        for id in request.endpoint_ids {
                            let key = PriceKey {
                                account,
                                endpoint_id: id,
                            };
                            let read = price_cache().get(&key).is_some_and(CachedPrice::is_fresh);
                            if !read {
                                cache_price(account, key.endpoint_id, None);
                            }
                        }
                    } else if request.page < CATALOG_PAGES {
                        pending.push_back(request);
                    }
                }
                Ok(PricingReply::NotFound) if request.endpoint_ids.len() > 1 => {
                    let mut first = request.endpoint_ids;
                    let second = first.split_off(first.len() / 2);
                    pending.extend([first, second].map(PricingRequest::new));
                }
                Ok(PricingReply::NotFound) => {
                    for id in request.endpoint_ids {
                        tracing::debug!(model = %id, "fal has no price for the model");
                        cache_price(account, id, None);
                    }
                }
                Ok(PricingReply::RateLimited(retry_after)) => {
                    // `Retry-After: 0` or a past date must not spend the request cap at once.
                    let delay = retry_after
                        .unwrap_or_default()
                        .clamp(retry_delay, MAX_RETRY_AFTER);
                    resume_at = resume_at.max(Instant::now() + delay);
                    retry_delay = (retry_delay * 2).min(self.pricing_retry_delay * 8);
                    pending.push_front(request);
                }
                Err(error) => {
                    failed = true;
                    tracing::warn!(%error, "Could not fetch fal model pricing");
                }
            }
        }
        let unasked = pending.len() + running.len();
        if unasked > 0 || failed {
            tracing::warn!(
                unfinished_requests = unasked,
                asked_models = missing.len(),
                listed_models = endpoint_ids.len(),
                "fal model pricing is incomplete"
            );
        }
    }

    pub(crate) async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        let pricing_deadline = Instant::now() + PRICING_DEADLINE;
        let categories = [
            ("text-to-image", ModelCategory::ImageGeneration),
            ("image-to-image", ModelCategory::ImageEditing),
            ("text-to-video", ModelCategory::VideoGeneration),
            ("image-to-video", ModelCategory::ImageToVideo),
            // Holds the reference-to-video endpoints among video editors.
            ("video-to-video", ModelCategory::ImageToVideo),
        ];
        let lists = join_all(categories.map(|(name, _)| self.category_models(name))).await;
        let mut seen = HashSet::new();
        let mut result = None;
        for (list, (name, category)) in lists.into_iter().zip(categories) {
            match list {
                Ok(models) => result.get_or_insert_with(Vec::new).extend(
                    models
                        .into_iter()
                        .filter(|model| {
                            name != "video-to-video" || is_reference_to_video(&model.endpoint_id)
                        })
                        .filter(|model| seen.insert(model.endpoint_id.clone()))
                        .map(|model| model.info(category)),
                ),
                Err(error) => tracing::warn!(%category, %error, "Could not list fal models"),
            }
        }
        let mut models = result?;
        match self.pricing_url() {
            Ok(url) => {
                let ids: Vec<_> = models.iter().map(|model| model.id.clone()).collect();
                let account = self.price_account(&url);
                self.read_prices(url, account, &ids, pricing_deadline).await;
                // An expired price that could not be read again is still shown.
                let cache = price_cache();
                for model in &mut models {
                    let key = PriceKey {
                        account,
                        endpoint_id: model.id.clone(),
                    };
                    if let Some(price) = cache.get(&key).and_then(|cached| cached.price.as_ref()) {
                        apply_fal_price(model, price);
                    }
                }
            }
            Err(error) => tracing::warn!(%error, "Could not build fal model pricing URL"),
        }
        Some(models)
    }
}

/// One request for the prices of a batch, or for one more page of them.
struct PricingRequest {
    endpoint_ids: Vec<String>,
    cursor: Option<String>,
    page: usize,
}

impl PricingRequest {
    fn new(endpoint_ids: Vec<String>) -> Self {
        Self {
            endpoint_ids,
            cursor: None,
            page: 0,
        }
    }
}

enum PricingReply {
    Page(PricingPage),
    /// At least one of the IDs has no price.
    NotFound,
    RateLimited(Option<Duration>),
}

#[derive(Deserialize)]
struct PricingPage {
    #[serde(default)]
    prices: Vec<EndpointPrice>,
    #[serde(default)]
    next_cursor: Option<String>,
}

#[derive(Deserialize)]
struct EndpointPrice {
    endpoint_id: String,
    unit_price: Decimal,
    unit: String,
    currency: String,
}

fn apply_fal_price(model: &mut ModelInfo, price: &EndpointPrice) {
    if !price.currency.eq_ignore_ascii_case("USD") || price.unit_price.is_sign_negative() {
        return;
    }
    let usd = price.unit_price.normalize();
    match price.unit.trim().to_ascii_lowercase().as_str() {
        "image" | "images" => {
            model.pricing.image = Some(usd);
            model.pricing.image_unit = ImagePriceUnit::Image;
        }
        "megapixel" | "megapixels" => {
            model.pricing.image = Some(usd);
            model.pricing.image_unit = ImagePriceUnit::Megapixel;
        }
        "second" | "seconds" | "video_second" | "video_seconds"
            if model.capabilities.video_generation =>
        {
            model.pricing.video_second = Some(usd);
        }
        _ => {}
    }
}

fn is_reference_to_video(endpoint_id: &str) -> bool {
    endpoint_id
        .split('/')
        .any(|segment| segment == "reference-to-video")
}

#[derive(Deserialize)]
struct CatalogPage {
    models: Vec<CatalogModel>,
    #[serde(default)]
    next_cursor: Option<String>,
}

#[derive(Deserialize)]
struct CatalogModel {
    endpoint_id: String,
    metadata: CatalogMetadata,
}

#[derive(Deserialize)]
struct CatalogMetadata {
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    date: Option<String>,
}

impl CatalogModel {
    fn info(self, category: ModelCategory) -> ModelInfo {
        let video = matches!(
            category,
            ModelCategory::VideoGeneration | ModelCategory::ImageToVideo
        );
        let mut categories = vec![category];
        if category == ModelCategory::ImageToVideo {
            categories.push(ModelCategory::VideoGeneration);
        }
        let mut info = media_model(self.endpoint_id, self.metadata.display_name, categories);
        info.created_at = self
            .metadata
            .date
            .and_then(|date| Some(chrono::DateTime::parse_from_rfc3339(&date).ok()?.to_utc()));
        info.capabilities.video_generation = video;
        info
    }
}

/// Catalog entry for a model that only makes or edits media.
pub(crate) fn media_model(
    id: String,
    name: Option<String>,
    categories: Vec<ModelCategory>,
) -> ModelInfo {
    let editing = categories.contains(&ModelCategory::ImageEditing);
    ModelInfo {
        video: Default::default(),
        id,
        name,
        created_at: None,
        context_length: None,
        max_completion_tokens: None,
        capabilities: ModelCapabilities {
            image_generation: categories.contains(&ModelCategory::ImageGeneration),
            video_generation: categories.contains(&ModelCategory::VideoGeneration),
            ..Default::default()
        },
        categories,
        pricing: Default::default(),
        image: flashmind_types::llm::ImageModelCapabilities {
            editing,
            ..Default::default()
        },
    }
}

impl FalQueue {
    pub(crate) fn new(
        key: SecretString,
        queue_url: Option<Url>,
        extra: Map<String, Value>,
    ) -> Result<Self> {
        Ok(Self {
            client: http_client(),
            key,
            queue_url: match queue_url {
                Some(url) => url,
                None => Url::parse("https://queue.fal.run/")?,
            },
            schema_url: Url::parse("https://fal.ai/api/openapi/queue/openapi.json")?,
            catalog_url: Url::parse("https://api.fal.ai/v1/models")?,
            poll_interval: POLL_INTERVAL,
            pricing_retry_delay: PRICING_RETRY_DELAY,
            extra,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{files, last_error, run};
    use flashmind_types::FrameImage;

    fn schema(properties: Value) -> Value {
        json!({
            "paths": {
                "/example/model/requests/{request_id}/status": {"get": {}},
                "/example/model": {"post": {"requestBody": {"content": {"application/json": {
                    "schema": {"$ref": "#/components/schemas/Input"}
                }}}}},
            },
            "components": {"schemas": {
                "Input": {"properties": properties},
                "Size": {"type": "object"},
            }},
        })
    }

    fn video(duration: Option<u32>) -> VideoGenRequest {
        VideoGenRequest {
            audio_references: Vec::new(),
            model: "example/model".into(),
            description: "a chair".into(),
            resolution: None,
            aspect_ratio: None,
            duration,
            generate_audio: None,
            frame_images: vec![],
            input_references: vec![],
            video_references: vec![],
        }
    }

    #[test]
    fn audio_references_follow_the_model_schema() {
        let list = schema(json!({
            "prompt": {"type": "string"},
            "image_urls": {"type": "array", "maxItems": 9},
            "audio_urls": {"type": "array"},
        }));
        let single = schema(json!({
            "prompt": {"type": "string"},
            "audio_url": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        }));
        let none = schema(json!({"prompt": {"type": "string"}}));
        let request = VideoGenRequest {
            audio_references: vec!["https://example.com/song.mp3".into()],
            ..video(None)
        };

        let body = video_body(request.clone(), &list, &Map::new()).unwrap();
        assert_eq!(body["audio_urls"][0], "https://example.com/song.mp3");
        let body = video_body(request.clone(), &single, &Map::new()).unwrap();
        assert_eq!(body["audio_url"], "https://example.com/song.mp3");
        assert!(video_body(request, &none, &Map::new()).is_err());

        let capabilities = video_capabilities(&list).unwrap();
        assert_eq!(capabilities.reference_images, Some(true));
        assert_eq!(capabilities.max_reference_images, Some(9));
        assert_eq!(capabilities.first_frame, Some(false));
        assert_eq!(capabilities.audio_references, Some(true));
        assert_eq!(
            video_capabilities(&none).unwrap().audio_references,
            Some(false)
        );
    }

    #[test]
    fn video_editors_are_not_reference_to_video() {
        assert!(is_reference_to_video("kling/v4/flash/reference-to-video"));
        assert!(!is_reference_to_video(
            "fal-ai/example/video-to-video/reference"
        ));
        assert!(!is_reference_to_video(
            "fal-ai/example/reference-video-to-video"
        ));
    }

    fn image() -> ImageGenRequest {
        ImageGenRequest {
            model: "example/model".into(),
            prompt: "a chair".into(),
            size: None,
            aspect_ratio: None,
            quality: None,
            style: None,
            n: None,
            input_references: vec![],
            output_format: None,
        }
    }

    fn queue(base: Url) -> FalQueue {
        FalQueue {
            schema_url: base.join("schema").unwrap(),
            catalog_url: base.join("models").unwrap(),
            poll_interval: Duration::from_millis(1),
            pricing_retry_delay: Duration::from_millis(1),
            ..FalQueue::new("example-key".into(), Some(base), Map::new()).unwrap()
        }
    }

    #[test]
    fn duration_takes_the_form_each_model_asks_for() {
        for (duration, expected) in [
            (json!({"type": "integer"}), json!(8)),
            (json!({"type": "string"}), json!("8")),
            (json!({"type": "string", "enum": ["4s", "8s"]}), json!("8s")),
            (json!({"type": "string", "enum": ["auto", "8"]}), json!("8")),
            (
                json!({"anyOf": [{"type": "integer"}, {"type": "null"}]}),
                json!(8),
            ),
            (json!({"enum": ["auto", 5, 8]}), json!(8)),
        ] {
            let schema = schema(json!({"prompt": {"type": "string"}, "duration": duration}));
            let body = video_body(video(Some(8)), &schema, &Map::new()).unwrap();
            assert_eq!(body, json!({"prompt": "a chair", "duration": expected}));
        }
    }

    #[test]
    fn frames_references_and_sound_use_the_model_names() {
        let schema = schema(json!({
            "prompt": {"type": "string"},
            "image_url": {"type": "string"},
            "end_image_url": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "image_urls": {"type": "array"},
            "audio": {"type": "boolean"},
            "resolution": {"type": "string", "enum": ["720p", "4k"]},
        }));
        let frame = |frame_type: &str| FrameImage {
            url: format!("https://example.com/{frame_type}.png"),
            frame_type: frame_type.into(),
        };
        let request = VideoGenRequest {
            resolution: Some("4K".into()),
            generate_audio: Some(false),
            frame_images: vec![frame("first_frame"), frame("last_frame")],
            input_references: vec!["https://example.com/style.png".into()],
            ..video(None)
        };
        assert_eq!(
            video_body(request, &schema, &Map::new()).unwrap(),
            json!({
                "prompt": "a chair",
                "image_url": "https://example.com/first_frame.png",
                "end_image_url": "https://example.com/last_frame.png",
                "image_urls": ["https://example.com/style.png"],
                "audio": false,
                "resolution": "4k",
            })
        );
    }

    #[test]
    fn image_sizes_become_pixels_a_tier_or_a_named_size() {
        let named = schema(json!({
            "prompt": {"type": "string"},
            "num_images": {"type": "integer"},
            "image_size": {"anyOf": [
                {"$ref": "#/components/schemas/Size"},
                {"type": "string", "enum": ["square_hd", "landscape_16_9"]},
            ]},
        }));
        let tiered = schema(json!({
            "prompt": {"type": "string"},
            "resolution": {"type": "string", "enum": ["1K", "2K"]},
            "aspect_ratio": {"type": "string", "enum": ["16:9"]},
        }));
        let sized = |size: Option<&str>, ratio: Option<&str>| ImageGenRequest {
            size: size.map(str::to_owned),
            aspect_ratio: ratio.map(str::to_owned),
            ..image()
        };
        let body = |request, schema: &Value| image_body(request, schema, &Map::new());
        assert_eq!(
            body(sized(Some("1024x768"), None), &named).unwrap()["image_size"],
            json!({"width": 1024, "height": 768})
        );
        assert_eq!(
            body(sized(None, Some("16:9")), &named).unwrap()["image_size"],
            "landscape_16_9"
        );
        assert_eq!(
            body(sized(Some("2k"), Some("16:9")), &tiered).unwrap(),
            json!({"prompt": "a chair", "resolution": "2K", "aspect_ratio": "16:9"})
        );
        assert!(body(sized(Some("1024x768"), Some("16:9")), &named).is_err());
        assert!(body(sized(Some("1024x768"), None), &tiered).is_err());
    }

    #[tokio::test]
    async fn an_option_the_model_lacks_fails_before_the_job_is_submitted() {
        let schema = schema(json!({
            "prompt": {"type": "string"},
            "duration": {"type": "string", "enum": ["4s", "6s"]},
        }));
        // One reply: a submit would wait for a second one.
        let (events, _) = run(
            |base| queue(base).generate_video(video(Some(5))),
            vec![(200, schema.to_string())],
        )
        .await;
        let error = last_error(&events);
        assert!(
            error.contains("duration 5") && error.contains("4s"),
            "{error}"
        );
        let sound = VideoGenRequest {
            generate_audio: Some(true),
            ..video(None)
        };
        let error = video_body(sound, &schema, &Map::new()).unwrap_err();
        assert!(error.to_string().contains("sound"), "{error}");
    }

    fn submitted() -> (u16, String) {
        let job = json!({
            "request_id": "example-job",
            "status_url": "{base}/example/model/requests/example-job/status",
            "response_url": "{base}/example/model/requests/example-job",
        });
        (200, job.to_string())
    }

    #[tokio::test]
    async fn a_queued_job_is_polled_and_its_files_are_returned() {
        let prompt = schema(json!({"prompt": {"type": "string"}}));
        let (events, requests) = run(
            |base| queue(base).generate_video(video(None)),
            vec![
                (200, prompt.to_string()),
                submitted(),
                (202, json!({"status": "IN_QUEUE"}).to_string()),
                (200, json!({"status": "COMPLETED"}).to_string()),
                (
                    200,
                    json!({"video": {"url": "data:video/mp4;base64,YQ=="}}).to_string(),
                ),
            ],
        )
        .await;
        assert_eq!(files(&events), [("video/mp4", b"a".as_slice())]);
        assert!(matches!(events.last(), Some(Ok(StreamEvent::Finished(_)))));
        assert!(
            requests[0]
                .headers
                .starts_with("get /schema?endpoint_id=example%2fmodel ")
        );
        assert!(!requests[0].headers.contains("authorization"));
        assert!(requests[1].headers.starts_with("post /example/model "));
        for request in &requests[1..] {
            assert!(request.headers.contains("authorization: key example-key"));
        }
        assert_eq!(requests[1].body, json!({"prompt": "a chair"}));

        let (events, _) = run(
            |base| queue(base).generate_image(image()),
            vec![
                (200, prompt.to_string()),
                submitted(),
                (200, json!({"status": "COMPLETED"}).to_string()),
                (
                    200,
                    json!({"images": [
                        {"url": "data:image/webp;base64,YQ=="},
                        {"url": "data:image/webp;base64,Yg=="},
                    ]})
                    .to_string(),
                ),
            ],
        )
        .await;
        assert_eq!(
            files(&events),
            [
                ("image/webp", b"a".as_slice()),
                ("image/webp", b"b".as_slice())
            ]
        );
    }

    #[tokio::test]
    async fn a_failed_job_ends_with_its_reason() {
        let prompt = schema(json!({"prompt": {"type": "string"}}));
        let failed = json!({"status": "COMPLETED", "error": "example reason"});
        let (events, _) = run(
            |base| queue(base).generate_video(video(None)),
            vec![
                (200, prompt.to_string()),
                submitted(),
                (200, failed.to_string()),
            ],
        )
        .await;
        assert!(last_error(&events).contains("example reason"));
        let (events, _) = run(
            |base| queue(base).generate_video(video(None)),
            vec![
                (200, prompt.to_string()),
                submitted(),
                (200, json!({"status": "COMPLETED"}).to_string()),
                (422, json!({"detail": "example detail"}).to_string()),
            ],
        )
        .await;
        assert!(last_error(&events).contains("example detail"));
    }

    #[tokio::test]
    async fn the_key_stays_on_the_queue_host() {
        let prompt = schema(json!({"prompt": {"type": "string"}}));
        let job = json!({
            "request_id": "example-job",
            "status_url": "https://example.com/status",
            "response_url": "https://example.com/result",
        });
        let (events, _) = run(
            |base| queue(base).generate_video(video(None)),
            vec![(200, prompt.to_string()), (200, job.to_string())],
        )
        .await;
        assert!(last_error(&events).contains("another host"));
    }

    #[test]
    fn model_ids_cannot_leave_their_path() {
        for model in ["example", "example/", "example/../other", "example/a?b"] {
            assert!(model_segments(model).is_err(), "{model}");
        }
        assert!(model_segments("example/v1.2/model").is_ok());
    }

    #[tokio::test]
    async fn list_models_batches_and_paginates_fal_pricing_units() {
        let mut text_to_image = Vec::new();
        for index in 0..51 {
            text_to_image.push(json!({
                "endpoint_id": format!("example/image-{index}"),
                "metadata": {"display_name": format!("Image {index}")}
            }));
        }
        // 5 category requests + 2 batches (50 + 3 models), where the small batch paginates once.
        let server = crate::test_server::serve_routes(8, move |req| {
            assert!(req.headers.contains("authorization: key example-key"));
            let target = req.line.split_whitespace().nth(1).unwrap();
            let url = Url::parse(&format!("http://localhost{target}")).unwrap();
            let params: Vec<(String, String)> = url.query_pairs().into_owned().collect();
            match url.path() {
                "/models" => {
                    let cat = params
                        .iter()
                        .find(|(k, _)| k == "category")
                        .map(|(_, v)| v.as_str())
                        .unwrap();
                    let models = match cat {
                        "text-to-image" => text_to_image.clone(),
                        "image-to-image" => vec![json!({
                            "endpoint_id": "example/edit-mp",
                            "metadata": {"display_name": "Edit MP"}
                        })],
                        "text-to-video" => vec![json!({
                            "endpoint_id": "example/video-sec",
                            "metadata": {"display_name": "Video Sec"}
                        })],
                        "image-to-video" => vec![json!({
                            "endpoint_id": "example/video-clip",
                            "metadata": {"display_name": "Video Clip"}
                        })],
                        "video-to-video" => ["reference-to-video", "edit"]
                            .map(|task| {
                                json!({
                                    "endpoint_id": format!("example/clip/{task}"),
                                    "metadata": {}
                                })
                            })
                            .to_vec(),
                        other => panic!("unexpected category {other}"),
                    };
                    (200, json!({"models": models, "next_cursor": null}).to_string())
                }
                "/models/pricing" => {
                    let ids: Vec<&str> = params
                        .iter()
                        .filter(|(k, _)| k == "endpoint_id")
                        .map(|(_, v)| v.as_str())
                        .collect();
                    let cursor = params
                        .iter()
                        .find(|(k, _)| k == "cursor")
                        .map(|(_, v)| v.as_str());
                    assert!(!ids.is_empty() && ids.len() <= 50, "batch size {}", ids.len());
                    if ids.len() == 50 {
                        (
                            200,
                            json!({
                                "prices": [
                                    {"endpoint_id": "example/image-0", "unit_price": 0.025, "unit": "image", "currency": "USD"},
                                    {"endpoint_id": "example/image-1", "unit_price": 0.001, "unit": "second", "currency": "USD"},
                                    {"endpoint_id": "example/image-2", "unit_price": 0.05, "unit": "image", "currency": "EUR"}
                                ],
                                "next_cursor": null,
                                "has_more": false
                            })
                            .to_string(),
                        )
                    } else if cursor.is_none() {
                        (
                            200,
                            json!({
                                "prices": [
                                    {"endpoint_id": "example/edit-mp", "unit_price": 0.03, "unit": "megapixel", "currency": "USD"}
                                ],
                                "next_cursor": "page-2",
                                "has_more": true
                            })
                            .to_string(),
                        )
                    } else {
                        assert_eq!(cursor, Some("page-2"));
                        (
                            200,
                            json!({
                                "prices": [
                                    {"endpoint_id": "example/video-sec", "unit_price": 0.095, "unit": "second", "currency": "USD"},
                                    {"endpoint_id": "example/video-clip", "unit_price": 0.50, "unit": "video", "currency": "USD"}
                                ],
                                "next_cursor": null,
                                "has_more": false
                            })
                            .to_string(),
                        )
                    }
                }
                other => panic!("unexpected path {other}"),
            }
        })
        .await;

        let models = queue(Url::parse(&server.url).unwrap())
            .list_models()
            .await
            .unwrap();
        server.requests().await;
        assert_eq!(models.len(), 55);
        assert!(
            models
                .iter()
                .any(|m| m.id == "example/clip/reference-to-video")
        );
        assert!(!models.iter().any(|m| m.id == "example/clip/edit"));
        let by_id = |id: &str| models.iter().find(|m| m.id == id).unwrap();

        let img = by_id("example/image-0");
        assert_eq!(img.pricing.image, Some("0.025".parse().unwrap()));
        assert_eq!(img.pricing.image_unit, ImagePriceUnit::Image);
        assert_eq!(img.pricing.video_second, None);

        // GPU compute-seconds on an image model must not populate video_second.
        assert_eq!(by_id("example/image-1").pricing.video_second, None);
        assert_eq!(by_id("example/image-1").pricing.image, None);
        // Non-USD entries are skipped.
        assert_eq!(by_id("example/image-2").pricing.image, None);

        let mp = by_id("example/edit-mp");
        assert_eq!(mp.pricing.image, Some("0.03".parse().unwrap()));
        assert_eq!(mp.pricing.image_unit, ImagePriceUnit::Megapixel);

        let vid = by_id("example/video-sec");
        assert_eq!(vid.pricing.video_second, Some("0.095".parse().unwrap()));
        assert_eq!(vid.pricing.image, None);

        // Per-clip video pricing without duration leaves video_second unknown.
        assert_eq!(by_id("example/video-clip").pricing.video_second, None);
    }

    #[tokio::test]
    async fn list_models_prices_every_model_despite_rate_limits_and_unknown_ids() {
        let limited = std::sync::atomic::AtomicBool::new(true);
        // 5 category requests, then pricing: 429, 404 for all four IDs, their
        // halves (one 404), and the two IDs of that half.
        let server = crate::test_server::serve_routes(11, move |req| {
            let target = req.line.split_whitespace().nth(1).unwrap();
            let url = Url::parse(&format!("http://localhost{target}")).unwrap();
            if url.path() == "/models" {
                let models = if target.contains("category=text-to-image") {
                    ["a", "b", "unknown", "c"]
                        .map(|name| json!({"endpoint_id": format!("example/{name}"), "metadata": {}}))
                        .to_vec()
                } else {
                    vec![]
                };
                return (
                    200,
                    json!({"models": models, "next_cursor": null}).to_string(),
                );
            }
            let error = |status, kind: &str| (status, json!({"error": {"type": kind}}).to_string());
            if limited.swap(false, std::sync::atomic::Ordering::SeqCst) {
                return error(429, "rate_limited");
            }
            let ids: Vec<String> = url.query_pairs().map(|(_, id)| id.into_owned()).collect();
            if ids.iter().any(|id| id == "example/unknown") {
                return error(404, "not_found");
            }
            let prices: Vec<_> = ids
                .iter()
                .map(|id| json!({"endpoint_id": id, "unit_price": 0.5, "unit": "image", "currency": "USD"}))
                .collect();
            (200, json!({"prices": prices}).to_string())
        })
        .await;

        let models = queue(Url::parse(&server.url).unwrap())
            .list_models()
            .await
            .unwrap();
        server.requests().await;

        let priced: Vec<_> = models
            .iter()
            .filter(|model| model.pricing.image.is_some())
            .map(|model| model.id.as_str())
            .collect();
        assert_eq!(priced, ["example/a", "example/b", "example/c"]);
    }

    #[tokio::test]
    async fn list_models_asks_only_for_prices_it_has_not_read() {
        let failing = std::sync::atomic::AtomicBool::new(true);
        // 5 category requests per call. Pricing: the first call gets a 404, a
        // price and a failure, the second a 404, the third asks nothing.
        let server = crate::test_server::serve_routes(19, move |req| {
            let target = req.line.split_whitespace().nth(1).unwrap();
            let url = Url::parse(&format!("http://localhost{target}")).unwrap();
            if url.path() == "/models" {
                let models = if target.contains("category=text-to-image") {
                    ["cached", "unpriced"]
                        .map(|name| json!({"endpoint_id": format!("example/{name}"), "metadata": {}}))
                        .to_vec()
                } else {
                    vec![]
                };
                return (
                    200,
                    json!({"models": models, "next_cursor": null}).to_string(),
                );
            }
            let ids: Vec<String> = url.query_pairs().map(|(_, id)| id.into_owned()).collect();
            if ids == ["example/cached"] {
                let price = json!({"endpoint_id": "example/cached", "unit_price": 0.5, "unit": "image", "currency": "USD"});
                return (200, json!({"prices": [price]}).to_string());
            }
            if ids == ["example/unpriced"] && failing.swap(false, std::sync::atomic::Ordering::SeqCst) {
                return (500, String::new());
            }
            (404, String::new())
        })
        .await;

        let queue = queue(Url::parse(&server.url).unwrap());
        for _ in 0..3 {
            let models = queue.list_models().await.unwrap();
            assert!(models[0].pricing.image.is_some());
            assert!(models[1].pricing.image.is_none());
        }
        server.requests().await;
    }

    #[tokio::test]
    async fn list_models_keeps_catalog_when_fal_pricing_fails() {
        let server = crate::test_server::serve_routes(6, |req| {
            let target = req.line.split_whitespace().nth(1).unwrap();
            if target.starts_with("/models/pricing") {
                return (
                    500,
                    json!({"error": {"type": "server_error", "message": "pricing down"}})
                        .to_string(),
                );
            }
            let models = if target.contains("category=text-to-image") {
                json!([{"endpoint_id": "example/flux", "metadata": {"display_name": "Flux"}}])
            } else {
                json!([])
            };
            (
                200,
                json!({"models": models, "next_cursor": null}).to_string(),
            )
        })
        .await;

        let models = queue(Url::parse(&server.url).unwrap())
            .list_models()
            .await
            .unwrap();
        server.requests().await;
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "example/flux");
        assert_eq!(models[0].pricing.image, None);
        assert_eq!(models[0].pricing.video_second, None);
    }
}
