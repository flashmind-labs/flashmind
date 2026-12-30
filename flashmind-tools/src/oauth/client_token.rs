//! The token of one API client: it is sent, renewed and saved here.

use std::path::PathBuf;

use anyhow::{Context, Result};
use reqwest::{RequestBuilder, Response, StatusCode};
use tokio::sync::Mutex as AsyncMutex;
use tracing::{debug, warn};

use super::{CachedToken, TokenResponse, load_token, save_token};

/// Sends a request to a token endpoint. A refused one gives the error `failure`.
pub(crate) async fn request_token(
    request: RequestBuilder,
    failure: &'static str,
) -> Result<TokenResponse> {
    let response = request.send().await?.error_for_status().context(failure)?;
    Ok(response.json().await?)
}

pub(crate) struct ClientToken {
    token: AsyncMutex<Option<CachedToken>>,
    /// Where the token is kept between runs. `None` keeps it in memory only.
    path: Option<PathBuf>,
}

impl ClientToken {
    /// Starts with the token saved at `path`, if there is one.
    pub(crate) fn load(path: Option<PathBuf>) -> Result<Self> {
        let saved = match &path {
            Some(path) => load_token(path)?,
            None => None,
        };
        Ok(Self {
            token: AsyncMutex::new(saved),
            path,
        })
    }

    /// Sends a request with the token, and once more with a new one after a 401.
    ///
    /// `renew` makes a new token from the last one. When it fails, the last
    /// token stays, so the next request can try again.
    pub(crate) async fn send<F: Future<Output = Result<CachedToken>>>(
        &self,
        build_request: impl Fn() -> RequestBuilder,
        renew: impl Fn(Option<CachedToken>) -> F,
    ) -> Result<Response> {
        let token = self.access_token(None, &renew).await?;
        let response = build_request().bearer_auth(&token).send().await?;
        if response.status() != StatusCode::UNAUTHORIZED {
            return Ok(response);
        }
        debug!("got 401, renewing the token and retrying");
        let token = self.access_token(Some(&token), &renew).await?;
        Ok(build_request().bearer_auth(token).send().await?)
    }

    /// The current token, or a new one if it has expired or is `refused`.
    #[allow(
        clippy::await_holding_invalid_type,
        reason = "callers share one renewal"
    )]
    async fn access_token<F: Future<Output = Result<CachedToken>>>(
        &self,
        refused: Option<&str>,
        renew: impl Fn(Option<CachedToken>) -> F,
    ) -> Result<String> {
        let mut current = self.token.lock().await;
        if let Some(token) = current.as_ref()
            && !token.is_expired()
            && refused != Some(token.access_token.as_str())
        {
            return Ok(token.access_token.clone());
        }

        let renewed = renew(current.clone()).await?;
        if let Some(path) = &self.path {
            save_token(path, &renewed).unwrap_or_else(|e| warn!("failed to persist token: {e}"));
        }
        let access_token = renewed.access_token.clone();
        *current = Some(renewed);
        Ok(access_token)
    }
}
