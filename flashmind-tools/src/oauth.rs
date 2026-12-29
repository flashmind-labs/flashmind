//! Shared OAuth2 token persistence utilities.
//!
//! Provides [`CachedToken`] and file-based load/save used by both Google and
//! Microsoft auth implementations.

use std::path::Path;

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tracing::debug;

/// Arguments and interrupt shared by the authorization code auth tools.
#[cfg(any(
    feature = "gmail",
    feature = "google-calendar",
    feature = "google-contacts",
    feature = "outlook",
    feature = "caldav",
    feature = "github",
    feature = "slack"
))]
pub(crate) mod code_flow {
    use flashmind_types::tool::InterruptPayload;
    use serde::Deserialize;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(crate) struct AuthArgs {
        pub(crate) code: Option<String>,
    }

    impl AuthArgs {
        pub(crate) fn parameters() -> serde_json::Value {
            serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Authorization code from the OAuth redirect (omit to get the auth URL)"
                    }
                }
            })
        }
    }

    #[derive(Debug)]
    pub(crate) struct OAuthInterrupt {
        pub(crate) message: String,
    }

    impl InterruptPayload for OAuthInterrupt {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn display_output(&self) -> String {
            self.message.clone()
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn auth_args_reject_unknown_parameters() {
            crate::tests::assert_rejects_unknown::<super::AuthArgs>(serde_json::json!({}));
        }
    }
}

// ---------------------------------------------------------------------------
// CachedToken
// ---------------------------------------------------------------------------

/// An OAuth2 access token persisted to disk for reuse across runs.
///
/// Shared by both Google and Microsoft auth flows.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedToken {
    /// The bearer token sent in `Authorization` headers.
    pub access_token: String,
    /// Long-lived token used to obtain a new access token after expiry.
    /// `None` for service account credentials (which mint fresh JWTs).
    pub refresh_token: Option<String>,
    /// Unix timestamp (seconds) when `access_token` expires.
    pub expires_at: i64,
}

impl CachedToken {
    /// Returns `true` if the token expires within the next 60 seconds.
    pub fn is_expired(&self) -> bool {
        Utc::now().timestamp() >= self.expires_at - 60
    }
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

/// Load a cached OAuth token from disk, returning `None` if the file does not exist.
pub fn load_token(path: &Path) -> Result<Option<CachedToken>> {
    if !path.exists() {
        return Ok(None);
    }
    let data = std::fs::read_to_string(path).context("reading cached token")?;
    let token: CachedToken = serde_json::from_str(&data).context("parsing cached token")?;
    Ok(Some(token))
}

/// Check whether a usable cached token exists at `path`: one that has not
/// expired, or that has a refresh token to renew it on first use.
pub fn has_valid_cached_token(path: &Path) -> bool {
    load_token(path)
        .ok()
        .flatten()
        .is_some_and(|t| !t.is_expired() || t.refresh_token.is_some())
}

/// Persist an OAuth token to disk, creating parent directories as needed.
pub fn save_token(path: &Path, token: &CachedToken) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).context("creating token directory")?;
    }
    let data = serde_json::to_string_pretty(token)?;
    std::fs::write(path, data).context("writing cached token")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .context("restricting token file permissions")?;
    }
    debug!("persisted token to {}", path.display());
    Ok(())
}

/// Deserialized OAuth2 token response from any provider.
///
/// Used by both Google and Microsoft auth flows to parse the JSON body
/// returned by the token endpoint.
#[derive(Debug, Deserialize)]
pub struct TokenResponse {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_in: Option<i64>,
}

impl From<TokenResponse> for CachedToken {
    fn from(resp: TokenResponse) -> Self {
        Self {
            access_token: resp.access_token,
            refresh_token: resp.refresh_token,
            expires_at: Utc::now().timestamp() + resp.expires_in.unwrap_or(3600),
        }
    }
}

/// Helpers for the tests of the OAuth integrations.
#[cfg(all(test, feature = "http"))]
#[allow(dead_code, reason = "each integration uses some of them")]
pub(crate) mod test_support {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Saves a token that has expired and returns its path.
    pub(crate) fn save_expired(dir: &Path, refresh_token: Option<&str>) -> std::path::PathBuf {
        let path = dir.join("token.json");
        let token = CachedToken {
            access_token: "old".into(),
            refresh_token: refresh_token.map(str::to_owned),
            expires_at: 0,
        };
        save_token(&path, &token).unwrap();
        path
    }

    /// The query parameters of the authorization URL the auth tool `name` gives.
    pub(crate) async fn auth_url_of(
        tools: &flashmind_types::tool::ToolRegistry,
        name: &str,
    ) -> std::collections::HashMap<String, String> {
        let tool = tools.get(name).unwrap().as_ref();
        let result = crate::tests::execute_tool(tool, "call", serde_json::json!({}))
            .await
            .unwrap();
        let output = result.output();
        let url = output
            .split_whitespace()
            .find(|word| word.starts_with("https://"))
            .unwrap();
        let url = url::Url::parse(url).unwrap();
        url.query_pairs().into_owned().collect()
    }

    /// Answers one request with `status` and a token named "new". Returns its
    /// URL and a task that gives the request.
    pub(crate) async fn token_endpoint(
        status: &'static str,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/token", listener.local_addr().unwrap());
        let request = tokio::spawn(async move {
            // Other tests probe free ports, so skip what is not a token request.
            let (mut socket, request) = loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = String::new();
                let mut part = [0; 4096];
                // Every form these tests send holds its grant type.
                while !request.contains("grant_type=") {
                    match socket.read(&mut part).await {
                        Ok(n) if n > 0 => {
                            request.push_str(&String::from_utf8_lossy(&part[..n]));
                        }
                        _ => break,
                    }
                    if !request.starts_with("POST /token") {
                        break;
                    }
                }
                if request.contains("grant_type=") {
                    break (socket, request);
                }
            };
            let body = r#"{"access_token":"new","expires_in":3600}"#;
            let reply = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(reply.as_bytes()).await.unwrap();
            request
        });
        (url, request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_expiry() {
        let fresh = CachedToken {
            access_token: "tok".into(),
            refresh_token: None,
            expires_at: Utc::now().timestamp() + 3600,
        };
        assert!(!fresh.is_expired());

        let stale = CachedToken {
            access_token: "tok".into(),
            refresh_token: None,
            expires_at: Utc::now().timestamp() - 10,
        };
        assert!(stale.is_expired());
    }
}
