//! Generic CalDAV integration for any CalDAV-compliant server.
//!
//! Supports Fastmail, Nextcloud, iCloud, and any other CalDAV provider.
//! Provides both Basic auth and OAuth2 authentication modes.

pub mod auth;
pub mod auth_tool;
pub mod tools;
pub mod types;
pub mod xml;

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use reqwest::{Client, Method, RequestBuilder, Response, StatusCode};

use crate::oauth::CachedToken;
use crate::oauth::client_token::ClientToken;
use crate::utils::http_client;

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

/// Authentication mode for connecting to a CalDAV server.
#[derive(Debug, Clone)]
pub enum CalDavAuth {
    /// HTTP Basic authentication (username + password or app-specific password).
    Basic {
        /// CalDAV username.
        username: String,
        /// CalDAV password or app-specific password.
        password: String,
    },
    /// OAuth2 Authorization Code flow.
    OAuth {
        /// Provider-specific OAuth2 credentials.
        credentials: auth::CalDavOAuthCredentials,
    },
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for connecting to a CalDAV server.
#[derive(Debug, Clone)]
pub struct CalDavConfig {
    /// Base URL of the CalDAV server (e.g. `https://caldav.fastmail.com/dav`).
    pub server_url: String,
    /// Authentication mode.
    pub auth: CalDavAuth,
    /// Path where the cached OAuth token is persisted (only used for OAuth mode).
    pub token_path: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Authenticated HTTP client for CalDAV servers.
///
/// Handles token acquisition, caching, refresh, and automatic retry on 401.
/// Supports both Basic and OAuth authentication.
pub struct CalDavClient {
    http: Client,
    server_url: String,
    auth: CalDavAuth,
    token: ClientToken,
}

impl CalDavClient {
    /// Create a new client from the given configuration.
    ///
    /// For Basic auth, no token is loaded. For OAuth, attempts to load a
    /// cached token from `token_path`.
    pub fn new(config: &CalDavConfig) -> Result<Self> {
        let token_path = match &config.auth {
            CalDavAuth::OAuth { .. } => config.token_path.clone(),
            CalDavAuth::Basic { .. } => None,
        };

        Ok(Self {
            http: http_client(),
            server_url: config.server_url.clone(),
            auth: config.auth.clone(),
            token: ClientToken::load(token_path).context("loading cached CalDAV token")?,
        })
    }

    /// Build the full URL for a CalDAV resource path.
    fn url(&self, path: &str) -> String {
        format!("{}{}", self.server_url.trim_end_matches('/'), path)
    }

    /// Send an authenticated request, retrying once after a 401.
    async fn send(&self, build_request: impl Fn() -> RequestBuilder) -> Result<Response> {
        match &self.auth {
            CalDavAuth::Basic { username, password } => {
                let send = || {
                    let request = build_request().basic_auth(username, Some(password));
                    request.send()
                };
                let resp = send().await?;
                if resp.status() != StatusCode::UNAUTHORIZED {
                    return Ok(resp);
                }
                Ok(send().await?)
            }
            CalDavAuth::OAuth { credentials } => {
                self.token
                    .send(build_request, |last| new_token(credentials, last))
                    .await
            }
        }
    }

    /// Return the response body, or an error if the status is not a success.
    async fn text_or_error(resp: Response) -> Result<String> {
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            bail!("CalDAV error ({status}): {text}");
        }
        Ok(text)
    }

    /// Return an error carrying the response body if the status is not a success.
    async fn ok_or_error(resp: Response) -> Result<()> {
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await?;
            bail!("CalDAV error ({status}): {text}");
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // CalDAV HTTP methods
    // -----------------------------------------------------------------------

    /// Send a PROPFIND request to discover resources and their properties.
    pub async fn propfind(&self, path: &str, depth: u8, body: &str) -> Result<String> {
        let url = self.url(path);
        let method = Method::from_bytes(b"PROPFIND").unwrap();

        let resp = self
            .send(|| {
                self.http
                    .request(method.clone(), &url)
                    .header("Content-Type", "application/xml")
                    .header("Depth", depth.to_string())
                    .body(body.to_string())
            })
            .await?;
        Self::text_or_error(resp).await
    }

    /// Send a REPORT request (calendar-query or calendar-multiget).
    pub async fn report(&self, path: &str, body: &str) -> Result<String> {
        let url = self.url(path);
        let method = Method::from_bytes(b"REPORT").unwrap();

        let resp = self
            .send(|| {
                self.http
                    .request(method.clone(), &url)
                    .header("Content-Type", "application/xml")
                    .header("Depth", "1")
                    .body(body.to_string())
            })
            .await?;
        Self::text_or_error(resp).await
    }

    /// Fetch raw iCalendar data for a single resource.
    pub async fn get_raw(&self, path: &str) -> Result<String> {
        let url = self.url(path);
        let resp = self.send(|| self.http.get(&url)).await?;
        Self::text_or_error(resp).await
    }

    /// Upload iCalendar data to a resource path.
    pub async fn put_ical(&self, path: &str, ical: &str) -> Result<()> {
        let url = self.url(path);

        let resp = self
            .send(|| {
                self.http
                    .put(&url)
                    .header("Content-Type", "text/calendar; charset=utf-8")
                    .body(ical.to_string())
            })
            .await?;
        Self::ok_or_error(resp).await
    }

    /// Delete a CalDAV resource.
    pub async fn delete(&self, path: &str) -> Result<()> {
        let url = self.url(path);
        let resp = self.send(|| self.http.delete(&url)).await?;
        Self::ok_or_error(resp).await
    }

    /// Create a new calendar collection via MKCALENDAR.
    pub async fn mkcalendar(&self, path: &str, body: &str) -> Result<()> {
        let url = self.url(path);
        let method = Method::from_bytes(b"MKCALENDAR").unwrap();

        let resp = self
            .send(|| {
                self.http
                    .request(method.clone(), &url)
                    .header("Content-Type", "application/xml")
                    .body(body.to_string())
            })
            .await?;
        Self::ok_or_error(resp).await
    }

    /// Modify properties on a CalDAV resource via PROPPATCH.
    pub async fn proppatch(&self, path: &str, body: &str) -> Result<()> {
        let url = self.url(path);
        let method = Method::from_bytes(b"PROPPATCH").unwrap();

        let resp = self
            .send(|| {
                self.http
                    .request(method.clone(), &url)
                    .header("Content-Type", "application/xml")
                    .body(body.to_string())
            })
            .await?;
        Self::ok_or_error(resp).await
    }
}

async fn new_token(
    credentials: &auth::CalDavOAuthCredentials,
    last: Option<CachedToken>,
) -> Result<CachedToken> {
    let Some(last) = last else {
        bail!(
            "No cached CalDAV token found. Run the authorization flow first \
             using the caldav_auth tool."
        );
    };
    let Some(refresh) = last.refresh_token else {
        bail!(
            "CalDAV OAuth token expired and no refresh token available. \
             Re-authenticate using the caldav_auth tool."
        );
    };
    auth::refresh_token(credentials, &refresh).await.context(
        "could not renew the CalDAV sign-in; if this happens again, \
         sign in again with the caldav_auth tool",
    )
}

#[cfg(test)]
impl CalDavClient {
    /// Create a client for unit tests (no real server connection).
    pub fn new_for_test() -> Self {
        Self {
            http: http_client(),
            server_url: "https://caldav.example.com/dav".into(),
            auth: CalDavAuth::Basic {
                username: "test".into(),
                password: "test".into(),
            },
            token: ClientToken::load(None).unwrap(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oauth::test_support::{
        EXCHANGE_REPLIES, MockService, check_code_exchange, check_refused_token, check_saved_token,
    };
    use std::path::Path;

    fn credentials(service: &MockService) -> auth::CalDavOAuthCredentials {
        auth::CalDavOAuthCredentials {
            client_id: "id".into(),
            client_secret: Some("secret".into()),
            authorize_url: "http://unused".into(),
            token_url: service.token_url(),
            redirect_uri: "http://localhost".into(),
            scopes: vec!["one".into(), "two".into()],
        }
    }

    fn connect(path: &Path, service: &MockService) -> impl AsyncFn() -> Result<()> + use<> {
        let config = CalDavConfig {
            server_url: service.url.clone(),
            auth: CalDavAuth::OAuth {
                credentials: credentials(service),
            },
            token_path: Some(path.into()),
        };
        let client = CalDavClient::new(&config).unwrap();
        async move || client.put_ical("/path", "payload").await
    }

    #[tokio::test]
    async fn a_saved_token_is_sent_and_renewed() {
        let refresh_body = "client_id=id&refresh_token=refresh&grant_type=refresh_token\
                            &scope=one+two&client_secret=secret";
        check_saved_token(connect, refresh_body).await;
    }

    #[tokio::test]
    async fn a_code_is_exchanged_for_a_token() {
        let service = MockService::start("new", EXCHANGE_REPLIES).await;
        let credentials = credentials(&service);
        check_code_exchange(
            &service,
            || auth::exchange_code(&credentials, "code"),
            "client_id=id&code=code&redirect_uri=http%3A%2F%2Flocalhost\
             &grant_type=authorization_code&scope=one+two&client_secret=secret",
            "CalDAV token exchange failed",
        )
        .await;
    }

    #[tokio::test]
    async fn a_refused_token_does_not_stop_the_client() {
        check_refused_token(connect).await;
    }

    #[tokio::test]
    async fn a_password_is_sent_without_a_token() {
        let service = MockService::start("new", []).await;
        let config = CalDavConfig {
            server_url: service.url.clone(),
            auth: CalDavAuth::Basic {
                username: "user".into(),
                password: "pass".into(),
            },
            token_path: None,
        };
        let client = CalDavClient::new(&config).unwrap();
        let error = client.get_raw("/path").await.unwrap_err().to_string();
        assert_eq!(error, "CalDAV error (401 Unauthorized): refused");
        let requests = service.take_requests();
        assert_eq!(requests.len(), 2);
        for request in requests {
            let head = request.head.to_ascii_lowercase();
            assert!(
                head.contains("authorization: basic dxnlcjpwyxnz\r\n"),
                "{head}"
            );
        }
    }
}
