//! Microsoft identity platform OAuth2 implementation.
//!
//! Supports the Authorization Code flow with PKCE for user authentication
//! via Microsoft Graph API.

use anyhow::{Context, Result};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::oauth::{CachedToken, TokenResponse};
use crate::utils::http_client;

// ---------------------------------------------------------------------------
// Credentials
// ---------------------------------------------------------------------------

/// OAuth2 credentials for a Microsoft Entra ID (Azure AD) app registration.
///
/// Create an app at <https://entra.microsoft.com> → App registrations.
/// Only the Authorization Code flow is supported (no client credentials / daemon).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlookCredentials {
    /// Application (client) ID from the app registration.
    pub client_id: String,
    /// Client secret (optional — public clients use PKCE without a secret).
    #[serde(default)]
    pub client_secret: Option<String>,
    /// Azure AD tenant. Use `"common"` for multi-tenant, or a specific tenant ID
    /// to restrict sign-in to one organization.
    #[serde(default = "default_tenant")]
    pub tenant: String,
    /// Redirect URI registered in the app. Defaults to `http://localhost`.
    #[serde(default = "default_redirect")]
    pub redirect_uri: String,
    /// Microsoft Graph scopes (e.g. `Mail.Read`, `Calendars.ReadWrite`).
    /// Populated automatically by the builder if left empty.
    #[serde(default)]
    pub scopes: Vec<String>,
}

impl OutlookCredentials {
    /// A copy that asks for `scopes` when the config names none.
    pub(crate) fn with_default_scopes(&self, scopes: &[&str]) -> Self {
        let mut credentials = self.clone();
        if credentials.scopes.is_empty() {
            credentials.scopes = scopes.iter().map(|s| s.to_string()).collect();
        }
        credentials
    }
}

fn default_tenant() -> String {
    "common".to_string()
}

fn default_redirect() -> String {
    "http://localhost".to_string()
}

// ---------------------------------------------------------------------------
// Token acquisition
// ---------------------------------------------------------------------------

/// Space-separated scopes to request, always including `offline_access`.
fn scope_param(creds: &OutlookCredentials) -> String {
    if creds.scopes.is_empty() {
        "Mail.Read Mail.Send Calendars.ReadWrite Contacts.Read offline_access".to_string()
    } else {
        let mut s = creds.scopes.join(" ");
        if !s.contains("offline_access") {
            s.push_str(" offline_access");
        }
        s
    }
}

/// Token endpoint for the configured tenant.
fn token_url(creds: &OutlookCredentials) -> String {
    format!(
        "https://login.microsoftonline.com/{}/oauth2/v2.0/token",
        creds.tenant
    )
}

/// A new random PKCE code verifier of 64 characters.
pub(crate) fn new_code_verifier() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}

/// The S256 code challenge of a PKCE code verifier.
pub(super) fn code_challenge(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier))
}

/// Build the Microsoft OAuth2 authorization URL for the interactive consent flow.
///
/// `code_verifier` is the PKCE secret of this sign-in: 43 to 128 random
/// characters. Pass the same one to [`exchange_code`].
pub fn auth_url(creds: &OutlookCredentials, code_verifier: &str) -> String {
    let scopes = scope_param(creds);

    format!(
        "https://login.microsoftonline.com/{}/oauth2/v2.0/authorize?\
         client_id={}&response_type=code&redirect_uri={}&scope={}&response_mode=query\
         &code_challenge={}&code_challenge_method=S256",
        creds.tenant,
        urlencoding::encode(&creds.client_id),
        urlencoding::encode(&creds.redirect_uri),
        urlencoding::encode(&scopes),
        code_challenge(code_verifier),
    )
}

/// Exchange an authorization code for access + refresh tokens.
///
/// `code_verifier` is the one the authorization URL was built with.
pub async fn exchange_code(
    creds: &OutlookCredentials,
    code: &str,
    code_verifier: &str,
) -> Result<CachedToken> {
    let token_url = token_url(creds);

    let scopes = scope_param(creds);

    let mut form: Vec<(&str, &str)> = vec![
        ("client_id", &creds.client_id),
        ("code", code),
        ("code_verifier", code_verifier),
        ("redirect_uri", &creds.redirect_uri),
        ("grant_type", "authorization_code"),
        ("scope", &scopes),
    ];
    if let Some(secret) = &creds.client_secret {
        form.push(("client_secret", secret));
    }

    let resp: TokenResponse = http_client()
        .post(&token_url)
        .form(&form)
        .send()
        .await?
        .error_for_status()
        .context("Outlook token exchange failed")?
        .json()
        .await?;

    Ok(resp.into())
}

/// Refresh an expired access token using a refresh token.
pub async fn refresh_token(creds: &OutlookCredentials, refresh: &str) -> Result<CachedToken> {
    let token_url = token_url(creds);

    // Without a scope the new token keeps those of the sign-in. Asking for more
    // than the user agreed to then would fail.
    let mut form: Vec<(&str, &str)> = vec![
        ("client_id", &creds.client_id),
        ("refresh_token", refresh),
        ("grant_type", "refresh_token"),
    ];
    if let Some(secret) = &creds.client_secret {
        form.push(("client_secret", secret));
    }

    let resp: TokenResponse = http_client()
        .post(&token_url)
        .form(&form)
        .send()
        .await?
        .error_for_status()
        .context("Outlook token refresh failed")?
        .json()
        .await?;

    let mut token: CachedToken = resp.into();
    if token.refresh_token.is_none() {
        token.refresh_token = Some(refresh.to_string());
    }
    Ok(token)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_challenge_matches_the_rfc_7636_example() {
        assert_eq!(
            code_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
        assert_ne!(new_code_verifier(), new_code_verifier());
        assert_eq!(new_code_verifier().len(), 64);
    }
}
