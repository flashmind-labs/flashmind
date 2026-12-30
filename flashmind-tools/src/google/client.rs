//! Generic authenticated Google API HTTP client.
//!
//! Parameterized by `base_url` and `scope`, shared across Gmail, Calendar,
//! and Contacts services.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use reqwest::{Client, Response};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::oauth::CachedToken;
use crate::oauth::client_token::ClientToken;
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
    credentials: Credentials,
    token: ClientToken,
}

impl GoogleClient {
    /// Create a new client with the given credentials and cached token (if any).
    pub fn new(config: GoogleConfig, base_url: &'static str, scope: &'static str) -> Result<Self> {
        // Only a user token is kept on disk. The clients of a service account
        // have different scopes, and each can request a new token at any time.
        let token_path = match &config.credentials {
            Credentials::UserOAuth(_) => Some(config.token_path),
            Credentials::ServiceAccount { .. } => None,
        };

        Ok(Self {
            http: http_client(),
            base_url,
            scope,
            credentials: config.credentials,
            token: ClientToken::load(token_path).context("loading cached token")?,
        })
    }

    async fn new_token(&self, last: Option<CachedToken>) -> Result<CachedToken> {
        let credentials = match &self.credentials {
            Credentials::ServiceAccount { key, impersonate } => {
                return auth::service_account_token(key, impersonate.as_deref(), self.scope).await;
            }
            Credentials::UserOAuth(credentials) => credentials,
        };
        let Some(last) = last else {
            bail!(
                "No cached Google token found. Run the authorization flow first \
                 using the google_auth tool."
            );
        };
        let Some(refresh) = last.refresh_token else {
            bail!(
                "OAuth token expired and no refresh token available. \
                 Sign in again with the google_auth tool."
            );
        };
        auth::refresh_token(credentials, &refresh).await.context(
            "could not renew the Google sign-in; if this happens again, \
             sign in again with the google_auth tool",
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
        let build_request = || {
            let req = self.http.request(method.clone(), &url);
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
            credentials: Credentials::ServiceAccount {
                key: ServiceAccountKey {
                    client_email: "test@test.iam.gserviceaccount.com".into(),
                    private_key: String::new(),
                    token_uri: None,
                },
                impersonate: None,
            },
            token: ClientToken::load(None).unwrap(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::google::auth::OAuthClientCredentials;
    use crate::oauth::test_support::{
        EXCHANGE_REPLIES, MockService, NEW_TOKEN, check_code_exchange, check_refused_token,
        check_saved_token, save_test_token,
    };
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    use rsa::{Generate, PrivateKey};
    use std::path::Path;

    fn credentials(service: &MockService) -> OAuthClientCredentials {
        OAuthClientCredentials {
            client_id: "id".into(),
            client_secret: "secret".into(),
            auth_uri: None,
            token_uri: Some(service.token_url()),
            redirect_uris: vec!["http://localhost".into()],
        }
    }

    fn connect(path: &Path, service: &MockService) -> impl AsyncFn() -> Result<()> + use<> {
        let config = GoogleConfig {
            credentials: Credentials::UserOAuth(credentials(service)),
            token_path: path.into(),
        };
        let client = GoogleClient::new(config, service.url.clone().leak(), "scope").unwrap();
        async move || client.post_no_content("path", &"payload").await
    }

    #[tokio::test]
    async fn a_saved_token_is_sent_and_renewed() {
        let refresh_body =
            "client_id=id&client_secret=secret&refresh_token=refresh&grant_type=refresh_token";
        check_saved_token(connect, refresh_body).await;
    }

    #[tokio::test]
    async fn a_code_is_exchanged_for_a_token() {
        let service = MockService::start("new", EXCHANGE_REPLIES).await;
        let credentials = credentials(&service);
        check_code_exchange(
            &service,
            || auth::exchange_code(&credentials, "code"),
            "code=code&client_id=id&client_secret=secret\
             &redirect_uri=http%3A%2F%2Flocalhost&grant_type=authorization_code",
            "token exchange failed",
        )
        .await;
    }

    #[tokio::test]
    async fn a_refused_token_does_not_stop_the_client() {
        check_refused_token(connect).await;
    }

    #[tokio::test]
    async fn a_service_account_does_not_share_its_token_through_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let token_path = dir.path().join("token.json");
        save_test_token(&token_path, None, 3600);
        let service = MockService::start(
            "new",
            [("200 OK", r#"{"access_token":"first"}"#), NEW_TOKEN],
        )
        .await;
        let config = GoogleConfig {
            credentials: Credentials::ServiceAccount {
                key: ServiceAccountKey {
                    client_email: "service-account@example.com".into(),
                    private_key: PrivateKey::generate()
                        .to_pkcs8_pem(LineEnding::LF)
                        .unwrap()
                        .to_string(),
                    token_uri: Some(service.token_url()),
                },
                impersonate: None,
            },
            token_path: token_path.clone(),
        };

        // The service refuses the first token, so the client asks for another.
        let client = GoogleClient::new(config, service.url.clone().leak(), "scope").unwrap();
        client.delete("path").await.unwrap();
        let requests = service.take_requests();
        assert_eq!(requests.len(), 4);
        for index in [0, 2] {
            assert!(requests[index].body.starts_with(
                "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion="
            ));
        }
        let saved = crate::oauth::load_token(&token_path).unwrap().unwrap();
        assert_eq!(saved.access_token, "old");
    }
}
