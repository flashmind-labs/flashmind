//! Download of generated media, which the user has already paid for, and loading of images.

use std::time::Duration;

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::StreamExt;
use reqwest::{Client, RequestBuilder, Response, StatusCode, header};
use tokio::time::sleep;
use url::Url;

pub(crate) const DOWNLOAD_RETRY: Duration = Duration::from_secs(5);
const DOWNLOAD_ATTEMPTS: u32 = 5;
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

/// A generated file and its MIME type.
pub(crate) struct Media {
    pub(crate) media_type: Option<String>,
    pub(crate) data: Vec<u8>,
}

/// Download with more attempts after a passing failure. Errors leave out the
/// URL, because it can carry a signature.
pub(crate) async fn download(request: &RequestBuilder, retry: Duration) -> anyhow::Result<Media> {
    let mut attempt = 1;
    loop {
        let error = match request
            .try_clone()
            .context("cannot clone the download request")?
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => match read(response).await {
                Ok(media) => return Ok(media),
                Err(error) => anyhow::Error::new(error.without_url()),
            },
            Ok(response) => {
                let status = response.status();
                let error = anyhow::anyhow!("{status}");
                // A conflict means that the file is not ready to serve.
                if !(status.is_server_error()
                    || status == StatusCode::CONFLICT
                    || status == StatusCode::TOO_MANY_REQUESTS)
                {
                    return Err(error);
                }
                error
            }
            Err(error) => anyhow::Error::new(error.without_url()),
        };
        if attempt == DOWNLOAD_ATTEMPTS {
            return Err(error);
        }
        tracing::warn!(%error, attempt, "Media download failed, trying again");
        attempt += 1;
        sleep(retry).await;
    }
}

async fn read(response: Response) -> reqwest::Result<Media> {
    let media_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(|value| value.trim().to_owned());
    Ok(Media {
        media_type,
        data: response.bytes().await?.to_vec(),
    })
}

/// Read a public HTTPS URL or a base64 data URL.
pub(crate) async fn fetch(client: &Client, url: &str) -> anyhow::Result<Media> {
    if let Some(data) = url.strip_prefix("data:") {
        let (metadata, encoded) = data.split_once(',').context("invalid data URL")?;
        let mime = metadata
            .strip_suffix(";base64")
            .context("expected a base64 data URL")?;
        return Ok(Media {
            media_type: Some(mime.to_owned()),
            data: STANDARD.decode(encoded).context("invalid data URL")?,
        });
    }
    let url = Url::parse(url).map_err(|_| anyhow::anyhow!("invalid download URL"))?;
    ensure!(url.scheme() == "https", "download URL must use HTTPS");
    download(&client.get(url), DOWNLOAD_RETRY).await
}

/// An input or generated image of at most 20 MiB.
pub(crate) struct Image {
    pub(crate) media_type: String,
    pub(crate) data: Vec<u8>,
}

pub(crate) fn data_image(value: &str) -> Result<Image> {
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

pub(crate) async fn load_image(client: &Client, value: &str) -> Result<Image> {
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

/// Load an image as its MIME type and base64 data.
pub(crate) async fn load_data_uri(client: &Client, value: &str) -> Result<(String, String)> {
    let image = load_image(client, value).await?;
    Ok((image.media_type, STANDARD.encode(image.data)))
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
