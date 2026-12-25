//! Download of generated media, which the user has already paid for.

use std::time::Duration;

use anyhow::{Context, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{Client, RequestBuilder, Response, StatusCode, header};
use tokio::time::sleep;
use url::Url;

pub(crate) const DOWNLOAD_RETRY: Duration = Duration::from_secs(5);
const DOWNLOAD_ATTEMPTS: u32 = 5;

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
