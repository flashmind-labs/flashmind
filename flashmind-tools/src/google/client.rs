//! Generic authenticated Google API HTTP client.
//!
//! Parameterized by `base_url` and `scope`, shared across Gmail, Calendar,
//! and Contacts services.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use reqwest::{Client, Response};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio::sync::Mutex as AsyncMutex;
use tracing::{debug, warn};

use crate::oauth::{self, CachedToken};
use crate::utils::http_client;

#[cfg(test)]
use super::auth::ServiceAccountKey;
use super::auth::{self, Credentials};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for authenticating with Google APIs (Gmail, Calendar, Contacts).
///
/// Holds OAuth credentials inline — the app developer embeds client_id/secret
/// directly rather than pointing to a file on disk.
#[derive(Debug, Clone)]
pub struct GoogleConfig {
    /// OAuth credentials for authentication.
    pub credentials: Credentials,
    /// Path where the token of a user sign-in is persisted between runs.
    /// Not used for a service account.
    pub token_path: PathBuf,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Authenticated HTTP client for a single Google API service.
///
/// Handles token acquisition, caching, refresh, and automatic retry on 401.
/// Parameterized by `base_url` and `scope` — each Google service (Gmail,
/// Calendar, Contacts) creates its own instance via [`GoogleClient::new`].
pub struct GoogleClient {
    http: Client,
    base_url: &'static str,
    scope: &'static str,
    config: GoogleConfig,
    token: AsyncMutex<Option<CachedToken>>,
}

impl GoogleClient {
    /// Create a new client with the given credentials and cached token (if any).
    pub fn new(config: GoogleConfig, base_url: &'static str, scope: &'static str) -> Result<Self> {
        // Only a user token is kept on disk. The clients of a service account
        // have different scopes, and each can request a new token at any time.
        let cached = match &config.credentials {
            Credentials::UserOAuth(_) => {
                oauth::load_token(&config.token_path).context("loading cached token")?
            }
            Credentials::ServiceAccount { .. } => None,
        };

        Ok(Self {
            http: http_client(),
            base_url,
            scope,
            config,
            token: AsyncMutex::new(cached),
        })
    }

    #[allow(
        clippy::await_holding_invalid_type,
        reason = "callers share one refresh"
    )]
    pub(super) async fn access_token(&self) -> Result<String> {
        let mut guard = self.token.lock().await;
        if let Some(tok) = guard.as_ref()
            && !tok.is_expired()
        {
            return Ok(tok.access_token.clone());
        }

        let new_token = match &self.config.credentials {
            Credentials::ServiceAccount { key, impersonate } => {
                auth::service_account_token(key, impersonate.as_deref(), self.scope).await?
            }
            Credentials::UserOAuth(creds) => {
                if let Some(existing) = guard.as_ref() {
                    if let Some(refresh) = &existing.refresh_token {
                        debug!("refreshing OAuth token");
                        auth::refresh_token(creds, refresh).await.context(
                            "could not renew the Google sign-in; if this happens again, \
                             sign in again with the google_auth tool",
                        )?
                    } else {
                        bail!(
                            "OAuth token expired and no refresh token available. \
                             Sign in again with the google_auth tool."
                        );
                    }
                } else {
                    bail!(
                        "No cached Google token found. Run the authorization flow first \
                         using the google_auth tool."
                    );
                }
            }
        };

        if matches!(self.config.credentials, Credentials::UserOAuth(_)) {
            oauth::save_token(&self.config.token_path, &new_token)
                .unwrap_or_else(|e| warn!("failed to persist token: {e}"));
        }

        let access = new_token.access_token.clone();
        *guard = Some(new_token);
        Ok(access)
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

    /// Send an authenticated PATCH request with a JSON body.
    pub async fn patch<B: Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T> {
        self.request(reqwest::Method::PATCH, path, Some(body)).await
    }

    /// Send an authenticated POST request that returns no content (204).
    pub async fn post_no_content<B: Serialize + Sync>(&self, path: &str, body: &B) -> Result<()> {
        let resp = self.send(reqwest::Method::POST, path, Some(body)).await?;
        Self::check(resp).await?;
        Ok(())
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
        let build = |token: String| {
            let req = self.http.request(method.clone(), &url).bearer_auth(token);
            match body {
                Some(body) => req.json(body),
                None => req,
            }
        };

        let resp = build(self.access_token().await?).send().await?;
        if resp.status() != reqwest::StatusCode::UNAUTHORIZED {
            return Ok(resp);
        }
        debug!("got 401, forcing token refresh and retrying");
        *self.token.lock().await = None;
        Ok(build(self.access_token().await?).send().await?)
    }

    /// Return `resp` on success, or an error with its status and body.
    async fn check(resp: Response) -> Result<Response> {
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await?;
            bail!("Google API error ({}): {}", status, text);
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
        serde_json::from_str(&text).context("parsing Google API response")
    }
}

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

#[cfg(test)]
impl GoogleClient {
    pub fn new_for_test(base_url: &'static str, scope: &'static str) -> Self {
        Self {
            http: http_client(),
            base_url,
            scope,
            config: GoogleConfig {
                credentials: Credentials::ServiceAccount {
                    key: ServiceAccountKey {
                        client_email: "test@test.iam.gserviceaccount.com".into(),
                        private_key: String::new(),
                        token_uri: None,
                    },
                    impersonate: None,
                },
                token_path: "/dev/null".into(),
            },
            token: AsyncMutex::new(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oauth::test_support::token_endpoint;
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    use rsa::{Generate, PrivateKey};

    #[tokio::test]
    async fn a_service_account_does_not_share_its_token_through_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let token_path = dir.path().join("token.json");
        let other = CachedToken {
            access_token: "token of another scope".into(),
            refresh_token: None,
            expires_at: i64::MAX,
        };
        oauth::save_token(&token_path, &other).unwrap();
        let (url, _request) = token_endpoint("200 OK").await;
        let config = GoogleConfig {
            credentials: Credentials::ServiceAccount {
                key: ServiceAccountKey {
                    client_email: "service-account@example.com".into(),
                    private_key: PrivateKey::generate()
                        .to_pkcs8_pem(LineEnding::LF)
                        .unwrap()
                        .to_string(),
                    token_uri: Some(url),
                },
                impersonate: None,
            },
            token_path: token_path.clone(),
        };

        let client = GoogleClient::new(config, "http://unused", "scope").unwrap();
        assert_eq!(client.access_token().await.unwrap(), "new");
        let saved = oauth::load_token(&token_path).unwrap().unwrap();
        assert_eq!(saved.access_token, other.access_token);
    }
}
