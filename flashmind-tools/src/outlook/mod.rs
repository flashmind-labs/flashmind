//! Native Microsoft Outlook tools via Microsoft Graph API.
//!
//! Provides tools for Mail, Calendar, and Contacts using OAuth2
//! Authorization Code flow with PKCE.

pub mod auth;
pub mod auth_tool;
pub mod calendar;
pub mod contacts;
pub mod mail;
pub(crate) mod tools;

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use reqwest::{Client, Response};
use serde::{Serialize, de::DeserializeOwned};

use serde::Deserialize;

use crate::oauth::CachedToken;
use crate::oauth::client_token::ClientToken;
use crate::utils::http_client;

// ---------------------------------------------------------------------------
// Batch types
// ---------------------------------------------------------------------------

/// A single request in a JSON batch.
#[derive(Debug, Clone, Serialize)]
pub struct BatchRequest {
    pub id: String,
    pub method: String,
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headers: Option<serde_json::Map<String, serde_json::Value>>,
}

/// Response from a JSON batch request.
#[derive(Debug, Deserialize)]
pub struct BatchResponse {
    pub responses: Vec<BatchResponseItem>,
}

/// Individual response within a batch.
#[derive(Debug, Deserialize)]
pub struct BatchResponseItem {
    pub id: String,
    pub status: u16,
    pub body: Option<serde_json::Value>,
}

const BASE_URL: &str = "https://graph.microsoft.com/v1.0/me";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for authenticating with Microsoft Graph API (Outlook Mail,
/// Calendar, Contacts).
///
/// Holds OAuth credentials inline — the app developer passes client_id/secret
/// directly rather than pointing to a file on disk.
#[derive(Debug, Clone)]
pub struct OutlookConfig {
    /// OAuth credentials for Microsoft Entra ID (Azure AD).
    pub credentials: auth::OutlookCredentials,
    /// Path where the cached OAuth token is persisted between runs.
    pub token_path: PathBuf,
}

/// Scopes the registered tools ask for when the config names none.
pub(crate) fn scopes(readonly: bool) -> &'static [&'static str] {
    if readonly {
        &[
            "offline_access",
            "Mail.Read",
            "Calendars.Read",
            "Contacts.Read",
        ]
    } else {
        &[
            "offline_access",
            "Mail.Read",
            "Mail.Send",
            "Calendars.ReadWrite",
            "Contacts.Read",
            "Contacts.ReadWrite",
        ]
    }
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Authenticated HTTP client for Microsoft Graph API.
///
/// Handles token acquisition, caching, refresh, and automatic retry on 401.
pub struct OutlookClient {
    http: Client,
    base_url: &'static str,
    credentials: auth::OutlookCredentials,
    token: ClientToken,
}

impl OutlookClient {
    /// Create a new client with the given credentials and cached token (if any).
    pub fn new(config: OutlookConfig, scopes: &[&str]) -> Result<Self> {
        // Store the scopes needed for token refresh
        let credentials = config.credentials.with_default_scopes(scopes);

        Ok(Self {
            http: http_client(),
            base_url: BASE_URL,
            credentials,
            token: ClientToken::load(Some(config.token_path)).context("loading cached token")?,
        })
    }

    async fn new_token(&self, last: Option<CachedToken>) -> Result<CachedToken> {
        let Some(last) = last else {
            bail!(
                "No cached Outlook token found. Run the authorization flow first \
                 using the outlook_auth tool."
            );
        };
        let Some(refresh) = last.refresh_token else {
            bail!(
                "OAuth token expired and no refresh token available. \
                 Sign in again with the outlook_auth tool."
            );
        };
        auth::refresh_token(&self.credentials, &refresh)
            .await
            .context(
                "could not renew the Outlook sign-in; if this happens again, \
                 sign in again with the outlook_auth tool",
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

    /// Send an authenticated PATCH request with a JSON body.
    pub async fn patch<B: Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T> {
        self.request(reqwest::Method::PATCH, path, Some(body)).await
    }

    /// Send a JSON batch request (`POST /$batch`) and return individual responses.
    ///
    /// Microsoft Graph limits each batch to 20 requests. This method
    /// automatically chunks larger batches and concatenates results.
    pub async fn batch(&self, requests: Vec<BatchRequest>) -> Result<Vec<BatchResponseItem>> {
        let mut all_responses = Vec::with_capacity(requests.len());

        for chunk in requests.chunks(20) {
            let body = serde_json::json!({ "requests": chunk });
            let resp: BatchResponse = self.batch_post(&body).await?;
            all_responses.extend(resp.responses);
        }

        Ok(all_responses)
    }

    async fn batch_post<B: Serialize, T: DeserializeOwned>(&self, body: &B) -> Result<T> {
        const BATCH_URL: &str = "https://graph.microsoft.com/v1.0/$batch";
        let resp = self
            .send(reqwest::Method::POST, BATCH_URL, Some(body))
            .await?;
        let text = Self::check(resp).await?.text().await?;
        serde_json::from_str(&text).context("parsing Graph API batch response")
    }

    /// Send an authenticated DELETE request (expects 204 No Content on success).
    pub async fn delete(&self, path: &str) -> Result<()> {
        let resp = self
            .send(
                reqwest::Method::DELETE,
                &format!("{}/{path}", self.base_url),
                None::<&()>,
            )
            .await?;
        Self::check(resp).await?;
        Ok(())
    }

    /// Send an authenticated request, retrying once with a new token after a 401.
    async fn send<B: Serialize>(
        &self,
        method: reqwest::Method,
        url: &str,
        body: Option<&B>,
    ) -> Result<Response> {
        let build_request = || {
            let req = self.http.request(method.clone(), url);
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
            bail!("Microsoft Graph API error ({}): {}", status, text);
        }
        Ok(resp)
    }

    async fn request<B: Serialize, T: DeserializeOwned>(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&B>,
    ) -> Result<T> {
        let resp = self
            .send(method, &format!("{}/{path}", self.base_url), body)
            .await?;
        let text = Self::check(resp).await?.text().await?;
        serde_json::from_str(&text).context("parsing Graph API response")
    }
}

#[cfg(test)]
impl OutlookClient {
    pub fn new_for_test() -> Self {
        let credentials = auth::OutlookCredentials {
            client_id: "test-client-id".into(),
            client_secret: None,
            tenant: "common".into(),
            redirect_uri: "http://localhost".into(),
            scopes: vec!["Mail.Read".into()],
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
        EXCHANGE_REPLIES, MockService, check_code_exchange, check_refused_token, check_saved_token,
    };
    use std::path::Path;

    fn credentials() -> auth::OutlookCredentials {
        serde_json::from_value(serde_json::json!({"client_id": "id"})).unwrap()
    }

    fn connect(path: &Path, service: &MockService) -> impl AsyncFn() -> Result<()> + use<> {
        service.replace_token_url();
        let config = OutlookConfig {
            credentials: credentials(),
            token_path: path.into(),
        };
        let mut client = OutlookClient::new(config, scopes(false)).unwrap();
        client.base_url = service.url.clone().leak();
        async move || {
            let reply: serde_json::Value = client.post("path", &"payload").await?;
            assert_eq!(reply, serde_json::json!({}));
            Ok(())
        }
    }

    /// The refresh names no scope: the new token keeps those of the sign-in.
    #[tokio::test]
    async fn a_saved_token_is_sent_and_renewed() {
        let refresh_body = "client_id=id&refresh_token=refresh&grant_type=refresh_token";
        check_saved_token(connect, refresh_body).await;
    }

    #[tokio::test]
    async fn a_code_is_exchanged_for_a_token() {
        let service = MockService::start("new", EXCHANGE_REPLIES).await;
        service.replace_token_url();
        let credentials = credentials().with_default_scopes(&["offline_access"]);
        check_code_exchange(
            &service,
            || auth::exchange_code(&credentials, "code", "verifier"),
            "client_id=id&code=code&code_verifier=verifier\
             &redirect_uri=http%3A%2F%2Flocalhost&grant_type=authorization_code\
             &scope=offline_access",
            "Outlook token exchange failed",
        )
        .await;
    }

    #[tokio::test]
    async fn a_refused_token_does_not_stop_the_client() {
        check_refused_token(connect).await;
    }
}
