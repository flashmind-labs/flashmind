//! GitHub OAuth2 implementation.
//!
//! Supports the Authorization Code flow for user authentication
//! via GitHub's OAuth Apps.

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::oauth::client_token::request_token;
use crate::oauth::{CachedToken, TokenResponse};
use crate::utils::http_client;

// ---------------------------------------------------------------------------
// Credentials
// ---------------------------------------------------------------------------

/// OAuth2 credentials for a GitHub OAuth App.
///
/// Create an app at <https://github.com/settings/developers> -> OAuth Apps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitHubCredentials {
    /// Client ID from the GitHub OAuth App registration.
    pub client_id: String,
    /// Client secret from the GitHub OAuth App registration.
    pub client_secret: String,
    /// Redirect URI registered in the app.
    pub redirect_uri: String,
}

// ---------------------------------------------------------------------------
// Token acquisition
// ---------------------------------------------------------------------------

/// Build the GitHub OAuth2 authorization URL for the interactive consent flow.
///
/// The read-only tools ask for the same scopes: an OAuth App has no scope
/// that only reads private repositories, so `repo` also allows writes. For a
/// token that cannot write, use the client ID of a GitHub App with read-only
/// permissions: those apply instead of the scopes. GitHub does not list App
/// tokens as supported for notifications.
pub fn auth_url(creds: &GitHubCredentials) -> String {
    format!(
        "https://github.com/login/oauth/authorize?\
         client_id={}&redirect_uri={}&scope=repo,notifications",
        urlencoding::encode(&creds.client_id),
        urlencoding::encode(&creds.redirect_uri),
    )
}

/// Endpoint that gives and renews tokens.
fn token_url() -> String {
    #[cfg(test)]
    if let Some(url) = crate::oauth::test_support::token_url() {
        return url;
    }
    "https://github.com/login/oauth/access_token".into()
}

/// Exchange an authorization code for an access token.
///
/// GitHub classic OAuth tokens typically do not expire, so we set a
/// far-future expiry (10 years) when no `expires_in` is returned.
pub async fn exchange_code(creds: &GitHubCredentials, code: &str) -> Result<CachedToken> {
    let request = http_client()
        .post(token_url())
        .header("Accept", "application/json")
        .form(&[
            ("client_id", creds.client_id.as_str()),
            ("client_secret", creds.client_secret.as_str()),
            ("code", code),
            ("redirect_uri", creds.redirect_uri.as_str()),
        ]);
    let resp = request_token(request, "GitHub token exchange failed").await?;

    Ok(to_cached(resp))
}

/// Refresh an expired access token using a refresh token.
///
/// Only applicable to GitHub Apps (not classic OAuth Apps). Classic tokens
/// do not expire and have no refresh flow.
pub async fn refresh_token(creds: &GitHubCredentials, refresh: &str) -> Result<CachedToken> {
    let request = http_client()
        .post(token_url())
        .header("Accept", "application/json")
        .form(&[
            ("client_id", creds.client_id.as_str()),
            ("client_secret", creds.client_secret.as_str()),
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh),
        ]);
    let resp = request_token(request, "GitHub token refresh failed").await?;

    let mut token = to_cached(resp);
    token
        .refresh_token
        .get_or_insert_with(|| refresh.to_string());
    Ok(token)
}

/// Convert a token response, using a far-future expiry (~10 years) when
/// GitHub returns no `expires_in`, since classic tokens do not expire.
fn to_cached(resp: TokenResponse) -> CachedToken {
    let expires_in = resp.expires_in.unwrap_or(315_360_000);
    CachedToken {
        access_token: resp.access_token,
        refresh_token: resp.refresh_token,
        expires_at: Utc::now().timestamp() + expires_in,
    }
}
