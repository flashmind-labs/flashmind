//! Native GitHub tools via GitHub REST API.
//!
//! Provides tools for repositories, issues, pull requests, and notifications
//! using OAuth2 Authorization Code flow.

pub mod auth;
pub mod auth_tool;
pub mod tools;
pub mod types;

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use reqwest::{Client, Response};
use serde::{Serialize, de::DeserializeOwned};

use crate::oauth::CachedToken;
use crate::oauth::client_token::ClientToken;
use crate::utils::http_client;

const BASE_URL: &str = "https://api.github.com";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for authenticating with the GitHub REST API.
///
/// Holds OAuth credentials inline — the app developer passes client_id/secret
/// directly rather than pointing to a file on disk.
#[derive(Debug, Clone)]
pub struct GitHubConfig {
    /// OAuth credentials for GitHub.
    pub credentials: auth::GitHubCredentials,
    /// Path where the cached OAuth token is persisted between runs.
    pub token_path: PathBuf,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Authenticated HTTP client for the GitHub REST API.
///
/// Handles token acquisition, caching, and automatic retry on 401.
pub struct GitHubClient {
    http: Client,
    base_url: &'static str,
    credentials: auth::GitHubCredentials,
    token: ClientToken,
}

impl GitHubClient {
    /// Create a new client with the given config and cached token (if any).
    pub fn new(config: GitHubConfig) -> Result<Self> {
        Ok(Self {
            http: http_client(),
            base_url: BASE_URL,
            credentials: config.credentials,
            token: ClientToken::load(Some(config.token_path)).context("loading cached token")?,
        })
    }

    async fn new_token(&self, last: Option<CachedToken>) -> Result<CachedToken> {
        let Some(last) = last else {
            bail!(
                "No cached GitHub token found. Run the authorization flow first:\n\
                 1. Visit: {}\n\
                 2. Authorize and copy the code\n\
                 3. Use the github_auth tool to exchange the code for a token",
                auth::auth_url(&self.credentials)
            );
        };
        // GitHub tokens typically don't expire, and then have no refresh token.
        let Some(refresh) = last.refresh_token else {
            bail!(
                "GitHub token expired and no refresh token available. \
                 Sign in again with the github_auth tool."
            );
        };
        auth::refresh_token(&self.credentials, &refresh)
            .await
            .context(
                "could not renew the GitHub sign-in; if this happens again, \
                 sign in again with the github_auth tool",
            )
    }

    /// Send an authenticated GET request and deserialize the JSON response.
    pub async fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        self.request(reqwest::Method::GET, path, None::<&()>).await
    }

    /// Send an authenticated POST request with a JSON body.
    pub async fn post<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T> {
        self.request(reqwest::Method::POST, path, Some(body)).await
    }

    /// Send an authenticated PUT request with a JSON body.
    pub async fn put<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T> {
        self.request(reqwest::Method::PUT, path, Some(body)).await
    }

    /// Send an authenticated DELETE request (expects 204 No Content on success).
    pub async fn delete(&self, path: &str) -> Result<()> {
        let resp = self
            .send(reqwest::Method::DELETE, path, None::<&()>)
            .await?;
        Self::check(resp).await?;
        Ok(())
    }

    /// Send an authenticated request, retrying once with a new token after a 401.
    async fn send<B: Serialize>(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&B>,
    ) -> Result<Response> {
        let url = format!("{}/{path}", self.base_url);
        let build_request = || {
            let req = self
                .http
                .request(method.clone(), &url)
                .header("Accept", "application/vnd.github+json");
            match body {
                Some(body) => req.json(body),
                None => req,
            }
        };
        self.token
            .send(build_request, |last| self.new_token(last))
            .await
    }

    /// Return `resp` on success, or an error with its status and body.
    async fn check(resp: Response) -> Result<Response> {
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await?;
            bail!("GitHub API error ({}): {}", status, text);
        }
        Ok(resp)
    }

    async fn request<B: Serialize, T: DeserializeOwned>(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&B>,
    ) -> Result<T> {
        let resp = self.send(method, path, body).await?;
        let text = Self::check(resp).await?.text().await?;
        serde_json::from_str(&text).context("parsing GitHub API response")
    }
}

#[cfg(test)]
impl GitHubClient {
    pub fn new_for_test() -> Self {
        let credentials = auth::GitHubCredentials {
            client_id: "test-client-id".into(),
            client_secret: "test-client-secret".into(),
            redirect_uri: "http://localhost".into(),
        };
        Self {
            http: http_client(),
            base_url: BASE_URL,
            credentials,
            token: ClientToken::load(None).unwrap(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oauth::test_support::{
        EXCHANGE_REPLIES, MockService, NEW_TOKEN, check_code_exchange, check_refused_token,
        check_saved_token, save_test_token,
    };
    use std::path::Path;

    fn credentials() -> auth::GitHubCredentials {
        auth::GitHubCredentials {
            client_id: "id".into(),
            client_secret: "secret".into(),
            redirect_uri: "http://localhost".into(),
        }
    }

    fn connect(path: &Path, service: &MockService) -> impl AsyncFn() -> Result<()> + use<> {
        service.replace_token_url();
        let config = GitHubConfig {
            credentials: credentials(),
            token_path: path.into(),
        };
        let mut client = GitHubClient::new(config).unwrap();
        client.base_url = service.url.clone().leak();
        async move || {
            let reply: serde_json::Value = client.post("path", &"payload").await?;
            assert_eq!(reply, serde_json::json!({}));
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_saved_token_is_sent_and_renewed() {
        let refresh_body =
            "client_id=id&client_secret=secret&grant_type=refresh_token&refresh_token=refresh";
        check_saved_token(connect, refresh_body).await;
    }

    #[tokio::test]
    async fn a_code_is_exchanged_for_a_token() {
        let service = MockService::start("new", EXCHANGE_REPLIES).await;
        service.replace_token_url();
        check_code_exchange(
            &service,
            async || auth::exchange_code(&credentials(), "code").await,
            "client_id=id&client_secret=secret&code=code&redirect_uri=http%3A%2F%2Flocalhost",
            "GitHub token exchange failed",
        )
        .await;
    }

    #[tokio::test]
    async fn a_refused_token_does_not_stop_the_client() {
        check_refused_token(connect).await;
    }

    #[tokio::test]
    async fn a_token_without_a_lifetime_is_kept_for_years() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token.json");
        save_test_token(&path, Some("refresh"), 0);
        let service = MockService::start("new", [NEW_TOKEN]).await;
        connect(&path, &service)().await.unwrap();

        let token = crate::oauth::load_token(&path).unwrap().unwrap();
        let nine_years_secs = 9 * 365 * 24 * 3600;
        assert!(token.expires_at > chrono::Utc::now().timestamp() + nine_years_secs);
        for request in service.take_requests() {
            let accepts_json = [
                "accept: application/json",
                "accept: application/vnd.github+json",
            ];
            let head = request.head.to_ascii_lowercase();
            assert!(
                accepts_json.iter().any(|header| head.contains(header)),
                "{head}"
            );
        }
    }
}
