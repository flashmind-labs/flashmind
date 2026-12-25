//! Image and video generation and image editing through Google Gemini and fal.

use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD};
use flashmind_types::{
    CompletionRequest, CompletionStream, FinishReason, ImageEditRequest, ImageGenRequest,
    LlmProvider, ModelCategory, ModelInfo, Provider, StreamEvent, VideoGenRequest,
};
use futures_util::StreamExt;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::fal_media::{FalQueue, media_model, model_segments};
use crate::google_video::GoogleVideo;

const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const CATALOG_TIMEOUT: Duration = Duration::from_secs(10);

/// Image editing backend.
#[derive(Clone, Copy)]
pub enum ImageEditBackend {
    Google,
    Fal,
}

/// Native media provider for Google Gemini and fal: image editing, image
/// generation and video generation.
pub struct ImageEditProvider {
    backend: ImageEditBackend,
    key: SecretString,
    base_url: Url,
    queue_url: Option<Url>,
    client: Client,
    extra: Map<String, Value>,
}

impl ImageEditProvider {
    /// Create a media provider, optionally using a custom API base URL. For fal
    /// the custom URL replaces both the direct and the queue host.
    pub fn new(
        backend: ImageEditBackend,
        key: impl Into<SecretString>,
        base_url: Option<Url>,
        extra: Map<String, Value>,
    ) -> Result<Self> {
        let default = match backend {
            ImageEditBackend::Google => "https://generativelanguage.googleapis.com/",
            ImageEditBackend::Fal => "https://fal.run/",
        };
        Ok(Self {
            backend,
            key: key.into(),
            queue_url: base_url.clone(),
            base_url: match base_url {
                Some(url) => url,
                None => Url::parse(default)?,
            },
            client: Client::builder()
                .timeout(Duration::from_secs(180))
                .build()?,
            extra,
        })
    }

    fn fal_queue(&self) -> Result<FalQueue> {
        FalQueue::new(self.key.clone(), self.queue_url.clone(), self.extra.clone())
    }

    async fn google_models(&self) -> Result<Vec<ModelInfo>> {
        #[derive(Deserialize)]
        struct Page {
            #[serde(default)]
            models: Vec<Model>,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Model {
            name: String,
            display_name: Option<String>,
        }
        let response = self
            .client
            .get(endpoint(&self.base_url, &["v1beta", "models"])?)
            .query(&[("pageSize", "1000")])
            .header("x-goog-api-key", self.key.expose_secret())
            .timeout(CATALOG_TIMEOUT)
            .send()
            .await
            .context("Google model list request failed")?;
        let page: Page = serde_json::from_value(response_json(response).await?)?;
        Ok(page
            .models
            .into_iter()
            .filter_map(|model| {
                let id = model.name.trim_start_matches("models/").to_owned();
                let categories = google_media_categories(&id)?;
                Some(media_model(id, model.display_name, categories))
            })
            .collect())
    }
}

/// Google's catalog does not say what a model makes, so its name decides.
fn google_media_categories(id: &str) -> Option<Vec<ModelCategory>> {
    if !id.starts_with("gemini-") {
        None
    } else if id.contains("-omni") {
        Some(vec![
            ModelCategory::VideoGeneration,
            ModelCategory::ImageToVideo,
        ])
    } else if id.contains("-image") || id.contains("-nano-banana") {
        Some(vec![
            ModelCategory::ImageGeneration,
            ModelCategory::ImageEditing,
        ])
    } else {
        None
    }
}

fn failed(error: anyhow::Error) -> CompletionStream {
    Box::pin(futures_util::stream::once(async { Err(error) }))
}

#[async_trait]
impl LlmProvider for ImageEditProvider {
    fn name(&self) -> &str {
        match self.backend {
            ImageEditBackend::Google => "google",
            ImageEditBackend::Fal => "fal",
        }
    }
    fn provider(&self) -> Provider {
        Provider::Custom(self.name().into())
    }
    fn complete(&self, _request: CompletionRequest) -> CompletionStream {
        Box::pin(futures_util::stream::once(async {
            Err(anyhow::anyhow!(
                "This provider only supports images and video"
            ))
        }))
    }
    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        match self.backend {
            ImageEditBackend::Google => self
                .google_models()
                .await
                .inspect_err(|error| tracing::warn!(%error, "Could not list Google models"))
                .ok(),
            ImageEditBackend::Fal => self.fal_queue().ok()?.list_models().await,
        }
    }
    fn generate_image(&self, request: ImageGenRequest) -> CompletionStream {
        if matches!(self.backend, ImageEditBackend::Fal) {
            return match self.fal_queue() {
                Ok(queue) => queue.generate_image(request),
                Err(error) => failed(error),
            };
        }
        let key = self.key.clone();
        let base_url = self.base_url.clone();
        let client = self.client.clone();
        let extra = self.extra.clone();
        Box::pin(async_stream::try_stream! {
            let request = google_generation(request)?;
            let image = google(&client, &base_url, &key, request, extra).await?;
            yield StreamEvent::FileAttachment { filename: String::new(), media_type: image.media_type, data: image.data };
            yield StreamEvent::Finished(FinishReason::Stop);
        })
    }
    fn generate_video(&self, request: VideoGenRequest) -> CompletionStream {
        match self.backend {
            ImageEditBackend::Google => {
                GoogleVideo::new(self.base_url.clone(), self.key.clone(), self.extra.clone())
                    .generate(request)
            }
            ImageEditBackend::Fal => match self.fal_queue() {
                Ok(queue) => queue.generate_video(request),
                Err(error) => failed(error),
            },
        }
    }
    fn edit_image(&self, request: ImageEditRequest) -> CompletionStream {
        let backend = self.backend;
        let key = self.key.clone();
        let base_url = self.base_url.clone();
        let client = self.client.clone();
        let extra = self.extra.clone();
        Box::pin(async_stream::try_stream! {
            ensure_images(&request)?;
            let image = match backend {
                ImageEditBackend::Google => google(&client, &base_url, &key, request, extra).await?,
                ImageEditBackend::Fal => fal(&client, &base_url, &key, request, extra).await?,
            };
            yield StreamEvent::FileAttachment { filename: String::new(), media_type: image.media_type, data: image.data };
            yield StreamEvent::Finished(FinishReason::Stop);
        })
    }
}

struct Image {
    media_type: String,
    data: Vec<u8>,
}

fn data_image(value: &str) -> Result<Image> {
    let (metadata, encoded) = value.split_once(',').context("invalid image data URL")?;
    let mime = metadata
        .strip_prefix("data:")
        .and_then(|value| value.strip_suffix(";base64"))
        .context("expected base64 image data URL")?;
    ensure!(
        matches!(mime, "image/png" | "image/jpeg" | "image/webp"),
        "unsupported image type {mime}"
    );
    ensure!(
        encoded.len() <= (MAX_IMAGE_BYTES / 3 + 1) * 4,
        "image exceeds 20 MiB"
    );
    let data = STANDARD.decode(encoded).context("invalid image data")?;
    ensure!(data.len() <= MAX_IMAGE_BYTES, "image exceeds 20 MiB");
    Ok(Image {
        media_type: mime.into(),
        data,
    })
}

async fn load_image(client: &Client, value: &str) -> Result<Image> {
    if value.starts_with("data:") {
        return data_image(value);
    }
    let url = Url::parse(value).context("invalid image URL")?;
    ensure!(url.scheme() == "https", "image URL must use HTTPS");
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|error| error.without_url())
        .context("image download failed")?
        .error_for_status()
        .map_err(|error| error.without_url())
        .context("image download failed")?;
    let media_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .to_owned();
    ensure!(
        matches!(
            media_type.as_str(),
            "image/png" | "image/jpeg" | "image/webp"
        ),
        "unsupported image type {media_type}"
    );
    let mut data = Vec::new();
    let mut chunks = response.bytes_stream();
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk
            .map_err(|error| error.without_url())
            .context("cannot read image")?;
        ensure!(
            chunk.len() <= MAX_IMAGE_BYTES.saturating_sub(data.len()),
            "image exceeds 20 MiB"
        );
        data.extend_from_slice(&chunk);
    }
    Ok(Image { media_type, data })
}

async fn response_json(response: reqwest::Response) -> Result<Value> {
    let status = response.status();
    let mut data = Vec::new();
    let mut chunks = response.bytes_stream();
    const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk.context("cannot read image response")?;
        ensure!(
            chunk.len() <= MAX_RESPONSE_BYTES.saturating_sub(data.len()),
            "response exceeds 32 MiB"
        );
        data.extend_from_slice(&chunk);
    }
    ensure!(
        status.is_success(),
        "request failed ({status}): {}",
        String::from_utf8_lossy(&data)
    );
    serde_json::from_slice(&data).context("invalid response")
}

pub(crate) fn endpoint(base: &Url, segments: &[&str]) -> Result<Url> {
    let mut url = base.clone();
    let mut path = url
        .path_segments_mut()
        .map_err(|_| anyhow::anyhow!("invalid API base URL"))?;
    path.pop_if_empty();
    for segment in segments {
        path.push(segment);
    }
    drop(path);
    Ok(url)
}

fn ensure_images(request: &ImageEditRequest) -> Result<()> {
    ensure!(
        !request.images.is_empty(),
        "at least one input image is required"
    );
    Ok(())
}

/// Gemini makes and edits images with the same call.
fn google_generation(request: ImageGenRequest) -> Result<ImageEditRequest> {
    ensure!(
        request.n.is_none_or(|n| n == 1),
        "Google makes one image per request"
    );
    ensure!(
        request.style.is_none(),
        "Google image generation does not support --style"
    );
    ensure!(
        !request
            .size
            .as_deref()
            .is_some_and(|size| size.contains(['x', 'X'])),
        "Google image sizes are tiers such as 1K or 2K; use --aspect-ratio for the shape"
    );
    Ok(ImageEditRequest {
        model: request.model,
        prompt: request.prompt,
        images: request.input_references,
        resolution: request.size.map(|size| size.to_uppercase()),
        aspect_ratio: request.aspect_ratio,
        quality: request.quality,
        mask: None,
        output_format: request.output_format,
    })
}

/// Load an image as its MIME type and base64 data.
pub(crate) async fn load_data_uri(client: &Client, value: &str) -> Result<(String, String)> {
    let image = load_image(client, value).await?;
    Ok((image.media_type, STANDARD.encode(image.data)))
}

fn check_options(extra: &Map<String, Value>, protected: &[&str]) -> Result<()> {
    for key in protected {
        ensure!(
            !extra.contains_key(*key),
            "{key} is controlled by the image command"
        );
    }
    Ok(())
}

async fn google(
    client: &Client,
    base: &Url,
    key: &SecretString,
    request: ImageEditRequest,
    mut extra: Map<String, Value>,
) -> Result<Image> {
    check_options(&extra, &["contents", "generationConfig"])?;
    ensure!(
        request.mask.is_none(),
        "Google images do not support --mask"
    );
    ensure!(
        request.output_format.is_none(),
        "Google images do not support --format"
    );
    ensure!(
        request.quality.is_none(),
        "Google images do not support --quality"
    );
    ensure!(
        !request.model.contains('/'),
        "Google model must be a model ID"
    );
    let mut parts = vec![json!({"text":request.prompt})];
    for image in &request.images {
        let image = load_image(client, image).await?;
        parts.push(
            json!({"inlineData":{"mimeType":image.media_type,"data":STANDARD.encode(image.data)}}),
        );
    }
    let mut image_config = Map::new();
    if let Some(size) = request.resolution {
        image_config.insert("imageSize".into(), json!(size));
    }
    if let Some(ratio) = request.aspect_ratio {
        image_config.insert("aspectRatio".into(), json!(ratio));
    }
    let mut config = json!({"responseModalities":["IMAGE"]});
    if !image_config.is_empty() {
        config["imageConfig"] = Value::Object(image_config);
    }
    extra.insert("contents".into(), json!([{"parts":parts}]));
    extra.insert("generationConfig".into(), config);
    let url = endpoint(
        base,
        &[
            "v1beta",
            "models",
            &format!("{}:generateContent", request.model),
        ],
    )?;
    let response = client
        .post(url)
        .header("x-goog-api-key", key.expose_secret())
        .json(&extra)
        .send()
        .await
        .context("Google image request failed")?;
    let body = response_json(response).await?;
    let parts = body
        .pointer("/candidates/0/content/parts")
        .and_then(Value::as_array)
        .context("Google returned no image")?;
    for part in parts {
        if let Some(data) = part.get("inlineData").or_else(|| part.get("inline_data")) {
            let mime = data
                .get("mimeType")
                .or_else(|| data.get("mime_type"))
                .and_then(Value::as_str)
                .context("Google image has no MIME type")?;
            let encoded = data
                .get("data")
                .and_then(Value::as_str)
                .context("Google image has no data")?;
            return data_image(&format!("data:{mime};base64,{encoded}"));
        }
    }
    bail!("Google returned no image")
}

async fn fal(
    client: &Client,
    base: &Url,
    key: &SecretString,
    request: ImageEditRequest,
    mut extra: Map<String, Value>,
) -> Result<Image> {
    check_options(
        &extra,
        &["prompt", "image_urls", "sync_mode", "output_format"],
    )?;
    ensure!(
        request.mask.is_none(),
        "fal FLUX.2 image editing does not support --mask"
    );
    ensure!(
        request.images.len() <= 4,
        "fal FLUX.2 edit supports at most 4 images"
    );
    ensure!(
        request.aspect_ratio.is_none() && request.quality.is_none() && request.resolution.is_none(),
        "fal uses -e 'image_size=...' for sizing; --resolution, --aspect-ratio and --quality are not supported"
    );
    let segments = model_segments(&request.model)?;
    extra.insert("prompt".into(), json!(request.prompt));
    extra.insert("image_urls".into(), json!(request.images));
    extra.insert("sync_mode".into(), json!(true));
    if let Some(format) = request.output_format {
        extra.insert("output_format".into(), json!(format));
    }
    let url = endpoint(base, &segments)?;
    let response = client
        .post(url)
        .header("Authorization", format!("Key {}", key.expose_secret()))
        .json(&extra)
        .send()
        .await
        .context("fal image edit request failed")?;
    let body = response_json(response).await?;
    let url = body
        .pointer("/images/0/url")
        .and_then(Value::as_str)
        .context("fal returned no image")?;
    load_image(client, url).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn google_and_fal_edit_use_native_requests() {
        for backend in [ImageEditBackend::Google, ImageEditBackend::Fal] {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
            let base = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
            let provider =
                ImageEditProvider::new(backend, "example-key", Some(base), Map::new()).unwrap();
            let request = ImageEditRequest {
                mask: None,
                output_format: None,
                model: match backend {
                    ImageEditBackend::Google => "example-model",
                    ImageEditBackend::Fal => "fal-ai/flux-2/edit",
                }
                .into(),
                prompt: "change the sky".into(),
                images: vec!["data:image/webp;base64,YQ==".into()],
                resolution: matches!(backend, ImageEditBackend::Google).then(|| "2K".into()),
                aspect_ratio: matches!(backend, ImageEditBackend::Google).then(|| "16:9".into()),
                quality: None,
            };
            let serve = async {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut headers = Vec::new();
                while !headers.ends_with(b"\r\n\r\n") {
                    headers.push(socket.read_u8().await.unwrap());
                }
                let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
                let length: usize = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .unwrap()
                    .parse()
                    .unwrap();
                let mut body = vec![0; length];
                socket.read_exact(&mut body).await.unwrap();
                let body: Value = serde_json::from_slice(&body).unwrap();
                let response = match backend {
                    ImageEditBackend::Google => {
                        assert!(headers.starts_with("post /v1beta/models/example-model:generatecontent "));
                        assert!(headers.contains("x-goog-api-key: example-key"));
                        assert_eq!(body["contents"][0]["parts"][0]["text"], "change the sky");
                        assert_eq!(body["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/webp");
                        assert_eq!(body["contents"][0]["parts"][1]["inlineData"]["data"], "YQ==");
                        assert_eq!(body["generationConfig"]["imageConfig"]["imageSize"], "2K");
                        assert_eq!(body["generationConfig"]["imageConfig"]["aspectRatio"], "16:9");
                        json!({"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"YQ=="}}]}}]})
                    }
                    ImageEditBackend::Fal => {
                        assert!(headers.starts_with("post /fal-ai/flux-2/edit "));
                        assert!(headers.contains("authorization: key example-key"));
                        assert_eq!(body["prompt"], "change the sky");
                        assert_eq!(body["image_urls"][0], "data:image/webp;base64,YQ==");
                        assert_eq!(body["sync_mode"], true);
                        json!({"images":[{"url":"data:image/png;base64,YQ=="}]})
                    }
                }.to_string();
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).as_bytes()).await.unwrap();
            };
            let (events, ()) =
                tokio::join!(provider.edit_image(request).collect::<Vec<_>>(), serve);
            let events = events.into_iter().collect::<Result<Vec<_>>>().unwrap();
            assert!(
                matches!(&events[0], StreamEvent::FileAttachment { media_type, data, .. } if media_type == "image/png" && data == b"a")
            );
        }
    }

    fn google_image(base: Url) -> ImageEditProvider {
        ImageEditProvider::new(
            ImageEditBackend::Google,
            "example-key",
            Some(base),
            Map::new(),
        )
        .unwrap()
    }

    fn generation() -> ImageGenRequest {
        ImageGenRequest {
            model: "example-model".into(),
            prompt: "a chair".into(),
            size: Some("2k".into()),
            aspect_ratio: Some("16:9".into()),
            quality: None,
            style: None,
            n: None,
            input_references: vec![],
            output_format: None,
        }
    }

    #[tokio::test]
    async fn google_generates_an_image_without_an_input_image() {
        let reply = json!({"candidates":[{"content":{"parts":[
            {"inlineData":{"mimeType":"image/jpeg","data":"YQ=="}}
        ]}}]});
        let (events, requests) = crate::test_server::run(
            |base| google_image(base).generate_image(generation()),
            vec![(200, reply.to_string())],
        )
        .await;
        assert_eq!(
            crate::test_server::files(&events),
            [("image/jpeg", b"a".as_slice())]
        );
        assert!(
            requests[0]
                .headers
                .starts_with("post /v1beta/models/example-model:generatecontent ")
        );
        assert_eq!(
            requests[0].body,
            json!({
                "contents": [{"parts": [{"text": "a chair"}]}],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {"imageSize": "2K", "aspectRatio": "16:9"},
                },
            })
        );
    }

    #[test]
    fn google_generation_refuses_what_it_cannot_follow() {
        for request in [
            ImageGenRequest {
                n: Some(2),
                ..generation()
            },
            ImageGenRequest {
                size: Some("1024x1024".into()),
                ..generation()
            },
        ] {
            assert!(google_generation(request).is_err());
        }
    }

    #[test]
    fn google_model_names_give_their_category() {
        for (id, expected) in [
            (
                "gemini-omni-1.2-flash",
                Some(ModelCategory::VideoGeneration),
            ),
            ("gemini-nano-banana-3", Some(ModelCategory::ImageGeneration)),
            ("gemini-3-pro-image", Some(ModelCategory::ImageGeneration)),
            ("gemini-3.8-flash", None),
        ] {
            let first = google_media_categories(id).map(|categories| categories[0]);
            assert_eq!(first, expected, "{id}");
        }
    }

    #[tokio::test]
    async fn google_lists_only_media_models() {
        let list = json!({"models": [
            {"name": "models/gemini-omni-1.2-flash", "displayName": "Omni"},
            {"name": "models/gemini-3.8-flash", "displayName": "Flash"},
        ]});
        let (events, requests) = crate::test_server::run(
            |base| {
                let provider = google_image(base);
                Box::pin(async_stream::try_stream! {
                    for model in provider.list_models().await.unwrap() {
                        yield StreamEvent::ContentDelta(model.id);
                    }
                })
            },
            vec![(200, list.to_string())],
        )
        .await;
        assert!(matches!(
            events.as_slice(),
            [Ok(StreamEvent::ContentDelta(id))] if id == "gemini-omni-1.2-flash"
        ));
        assert!(
            requests[0]
                .headers
                .starts_with("get /v1beta/models?pagesize=1000 ")
        );
    }
}
