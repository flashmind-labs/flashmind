//! xAI Grok subscription token storage, token refresh, and OAuth 2.0 sign-in.
//!
//! Enforces standards-based OAuth client registration: login uses either an
//! explicitly configured xAI `client_id` or an RFC 7591
//! `registration_endpoint` advertised by the OIDC discovery document. It never
//! borrows third-party client identifiers and never falls back to `XAI_API_KEY`.

use std::collections::HashMap;
use std::io::Write;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use clap::Args;
use flashmind_llm::responses::AccessTokenSource;
use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use toml_edit::{Item, Table};
use url::Url;
use uuid::Uuid;

use crate::ApiKey;
use crate::config::{Config, OpenAiChatAuth};
use crate::paths::config_dir;

const DEFAULT_XAI_ISSUER: &str = "https://auth.x.ai";
const DEFAULT_XAI_SCOPE: &str = "openid offline_access grok-cli:access";
pub(crate) const XAI_CREDENTIAL_FILE: &str = "xai.json";
const XAI_LOCK_FILE: &str = "xai-auth.lock";

/// Command-line flags for `flsh login xai`.
#[derive(Args, Clone, Debug, Default)]
pub(crate) struct XaiLoginArgs {
    /// Use OAuth 2.0 Device Authorization Grant instead of a local browser callback.
    #[arg(long)]
    pub device: bool,
    /// Explicit localhost callback URL for partner OAuth clients with fixed redirect URIs.
    #[arg(long)]
    pub redirect_uri: Option<Url>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct OidcDiscovery {
    pub issuer: Url,
    pub authorization_endpoint: Url,
    pub token_endpoint: Url,
    #[serde(default)]
    pub device_authorization_endpoint: Option<Url>,
    #[serde(default)]
    pub registration_endpoint: Option<Url>,
}

#[derive(Debug, Clone)]
pub(crate) struct RegisteredClient {
    pub client_id: String,
    pub client_secret: Option<String>,
}

#[derive(Serialize)]
struct DynamicRegistrationRequest<'a> {
    client_name: &'a str,
    redirect_uris: &'a [String],
    grant_types: &'a [&'a str],
    response_types: &'a [&'a str],
    token_endpoint_auth_method: &'a str,
}

#[derive(Deserialize)]
struct DynamicRegistrationResponse {
    client_id: String,
    #[serde(default)]
    client_secret: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct TokenResponse {
    pub access_token: String,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub id_token: Option<String>,
    #[serde(default)]
    pub expires_in: Option<i64>,
    #[serde(default)]
    pub scope: Option<String>,
    pub token_type: String,
}

#[derive(Deserialize)]
struct DeviceAuthorizationResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    #[serde(default)]
    verification_uri_complete: Option<String>,
    expires_in: u64,
    #[serde(default)]
    interval: Option<u64>,
}

#[derive(Deserialize)]
struct OAuthErrorBody {
    error: String,
    #[serde(default)]
    error_description: Option<String>,
}

fn random_secret() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}

fn form_body(pairs: &[(&str, &str)]) -> String {
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    for &(k, v) in pairs {
        serializer.append_pair(k, v);
    }
    serializer.finish()
}

fn oauth_http_client() -> Result<reqwest::Client> {
    flashmind_llm::http::http_client_builder()
        .timeout(Duration::from_secs(30))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(Into::into)
}

pub(crate) fn credential_path(config_path: &Path, auth: &OpenAiChatAuth) -> Result<PathBuf> {
    let directory = config_path.parent().context("invalid config path")?;
    Ok(match &auth.file {
        Some(path) if path.is_absolute() => path.clone(),
        Some(path) => directory.join(path),
        None => directory.join(XAI_CREDENTIAL_FILE),
    })
}

fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    let parent = path.parent().context("invalid credential path")?;
    std::fs::create_dir_all(parent)?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temporary
            .as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    temporary.write_all(data)?;
    temporary.as_file().sync_all()?;
    temporary
        .persist(path)
        .context("could not save xAI subscription credentials")?;
    Ok(())
}

fn ensure_table<'a>(parent: &'a mut Table, name: &str) -> Result<&'a mut Table> {
    if !parent.contains_key(name) {
        parent.insert(name, Item::Table(Table::new()));
    }
    let (mut key, item) = parent
        .get_key_value_mut(name)
        .context("missing configuration table")?;
    crate::config::expand_inline_table(&mut key, item);
    item.as_table_mut()
        .with_context(|| format!("{name} must be a table"))
}

pub(crate) fn strip_inline_credentials(path: &Path, contents: &str) -> Result<()> {
    let mut doc: toml_edit::DocumentMut = contents.parse().context("invalid flsh configuration")?;
    let providers = ensure_table(doc.as_table_mut(), "providers")?;
    let xai = ensure_table(providers, "xai")?;
    let auth = ensure_table(xai, "chat_auth")?;
    let configured = OpenAiChatAuth {
        file: auth.get("file").and_then(Item::as_str).map(PathBuf::from),
        ..Default::default()
    };
    let file = credential_path(path, &configured)?;
    auth["file"] = toml_edit::value(
        file.to_str()
            .context("credential path is not valid UTF-8")?,
    );
    // Keep non-secret `issuer` and `client_id` if user wrote them, or move secrets into `xai.json`.
    for key in [
        "host_id",
        "client_secret",
        "subject",
        "email",
        "access_token",
        "refresh_token",
        "id_token",
        "expires_at",
        "scope",
    ] {
        auth.remove(key);
    }
    crate::config::write_config(path, &doc.to_string())
}

pub(crate) fn load_credentials_at(
    config_path: &Path,
    auth: &OpenAiChatAuth,
) -> Result<Option<OpenAiChatAuth>> {
    let json_path = credential_path(config_path, auth)?;
    let mut credentials = match std::fs::read(&json_path) {
        Ok(data) => Some(
            serde_json::from_slice::<OpenAiChatAuth>(&data)
                .context("invalid xAI credentials file")?,
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if auth.access_token.is_some() || auth.refresh_token.is_some() {
                let mut migrated = auth.clone();
                migrated.file = None;
                atomic_write(&json_path, &serde_json::to_vec(&migrated)?)?;
                Some(migrated)
            } else {
                None
            }
        }
        Err(error) => return Err(error.into()),
    };

    if let Some(loaded) = &mut credentials {
        if loaded.issuer.is_none() {
            loaded.issuer = auth.issuer.clone();
        }
        if loaded.client_id.is_none() {
            loaded.client_id = auth.client_id.clone();
        }
        if loaded.client_secret.is_none() {
            loaded.client_secret = auth.client_secret.clone();
        }
    }

    let has_inline_secret = auth.access_token.is_some()
        || auth.refresh_token.is_some()
        || auth.client_secret.is_some()
        || auth.id_token.is_some();
    if config_path.exists()
        && credentials.is_some()
        && (has_inline_secret || auth.file.as_ref().is_none_or(|path| !path.is_absolute()))
    {
        let contents = std::fs::read_to_string(config_path)?;
        strip_inline_credentials(config_path, &contents)?;
    }
    Ok(credentials)
}

pub(crate) fn save_credentials_at(
    config_path: &Path,
    issuer: &Url,
    client: &RegisteredClient,
    token: &TokenResponse,
) -> Result<()> {
    let contents = match std::fs::read_to_string(config_path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(error.into()),
    };
    let config: Config = toml::from_str(&contents).context("invalid flsh configuration")?;
    let previous = config
        .providers
        .get("xai")
        .and_then(|entry| entry.chat_auth.clone())
        .unwrap_or_default();
    let expires_at = match token.expires_in {
        Some(seconds) => {
            ensure!(seconds > 0, "invalid xAI token expiry");
            Some(
                chrono::Utc::now()
                    .timestamp()
                    .checked_add(seconds)
                    .context("xAI token expiry overflow")?,
            )
        }
        None => None,
    };
    let credentials = OpenAiChatAuth {
        issuer: Some(issuer.clone()),
        client_id: Some(client.client_id.clone()),
        client_secret: client.client_secret.clone().map(ApiKey),
        access_token: Some(ApiKey(token.access_token.clone())),
        refresh_token: token.refresh_token.clone().map(ApiKey),
        id_token: token.id_token.clone().map(ApiKey),
        expires_at,
        scope: token.scope.clone(),
        ..Default::default()
    };
    let json_path = credential_path(config_path, &previous)?;
    atomic_write(&json_path, &serde_json::to_vec(&credentials)?)?;
    strip_inline_credentials(config_path, &contents)
}

pub(crate) async fn fetch_discovery(
    client: &reqwest::Client,
    issuer: &Url,
) -> Result<OidcDiscovery> {
    let official = Url::parse(DEFAULT_XAI_ISSUER).expect("static xAI issuer URL is valid");
    #[cfg(test)]
    let official = if issuer.scheme() == "http" && issuer.host_str() == Some("127.0.0.1") {
        issuer.clone()
    } else {
        official
    };
    ensure!(
        issuer == &official,
        "xAI OAuth issuer must be {DEFAULT_XAI_ISSUER}"
    );

    let mut discovery_url = issuer.clone();
    {
        let mut segments = discovery_url
            .path_segments_mut()
            .map_err(|_| anyhow::anyhow!("invalid xAI OAuth issuer URL"))?;
        segments.pop_if_empty();
        segments.push(".well-known");
        segments.push("openid-configuration");
    }
    let discovery = client
        .get(discovery_url.clone())
        .send()
        .await
        .with_context(|| format!("failed to contact xAI OAuth discovery at {discovery_url}"))?
        .error_for_status()
        .with_context(|| format!("xAI OAuth discovery returned an error at {discovery_url}"))?
        .json::<OidcDiscovery>()
        .await
        .context("invalid OIDC discovery document from xAI issuer")?;
    ensure!(
        &discovery.issuer == issuer,
        "xAI OAuth discovery issuer does not match"
    );
    for url in [
        Some(&discovery.authorization_endpoint),
        Some(&discovery.token_endpoint),
        discovery.device_authorization_endpoint.as_ref(),
        discovery.registration_endpoint.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        ensure!(
            url.origin() == issuer.origin()
                && url.username().is_empty()
                && url.password().is_none()
                && url.fragment().is_none(),
            "xAI OAuth discovery endpoint must use the issuer origin"
        );
    }
    Ok(discovery)
}

/// Resolve an OAuth client without ever borrowing third-party client IDs.
pub(crate) async fn resolve_client_registration(
    http: &reqwest::Client,
    issuer: &Url,
    discovery: &OidcDiscovery,
    configured_client_id: Option<&str>,
    configured_client_secret: Option<&str>,
    redirect_uris: &[String],
) -> Result<RegisteredClient> {
    if let Some(client_id) = configured_client_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Ok(RegisteredClient {
            client_id: client_id.to_owned(),
            client_secret: configured_client_secret
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        });
    }

    if let Some(reg_url) = &discovery.registration_endpoint {
        let body = DynamicRegistrationRequest {
            client_name: "flsh",
            redirect_uris,
            grant_types: &[
                "authorization_code",
                "refresh_token",
                "urn:ietf:params:oauth:grant-type:device_code",
            ],
            response_types: &["code"],
            token_endpoint_auth_method: "none",
        };
        let registered: DynamicRegistrationResponse = http
            .post(reg_url.clone())
            .json(&body)
            .send()
            .await
            .context("xAI dynamic OAuth client registration failed")?
            .error_for_status()
            .context("xAI dynamic OAuth client registration was rejected")?
            .json()
            .await
            .context("invalid xAI dynamic OAuth client registration response")?;
        ensure!(
            !registered.client_id.trim().is_empty(),
            "xAI dynamic registration returned an empty client_id"
        );
        return Ok(RegisteredClient {
            client_id: registered.client_id,
            client_secret: registered.client_secret,
        });
    }

    bail!(
        "xAI OAuth issuer {issuer} does not advertise public dynamic client registration \
         (registration_endpoint), and no registered OAuth client_id is configured. \
         Configure an xAI-registered client_id with Grok CLI access under [providers.xai.chat_auth] \
         (or XAI_OAUTH_CLIENT_ID), or provide an eligible subscription token via \
         XAI_SUBSCRIPTION_TOKEN or [providers.xai.chat_auth] access_token."
    )
}

pub(crate) async fn exchange_authorization_code(
    http: &reqwest::Client,
    token_endpoint: &Url,
    client: &RegisteredClient,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<TokenResponse> {
    let mut pairs = vec![
        ("grant_type", "authorization_code"),
        ("client_id", client.client_id.as_str()),
        ("code", code),
        ("code_verifier", verifier),
        ("redirect_uri", redirect_uri),
    ];
    if let Some(secret) = client.client_secret.as_deref() {
        pairs.push(("client_secret", secret));
    }
    let token: TokenResponse = http
        .post(token_endpoint.clone())
        .header(
            reqwest::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .body(form_body(&pairs))
        .send()
        .await
        .context("xAI OAuth token request failed")?
        .error_for_status()
        .context("xAI OAuth token exchange failed")?
        .json()
        .await
        .context("invalid xAI OAuth token response")?;
    ensure!(
        token.token_type.eq_ignore_ascii_case("bearer"),
        "unexpected xAI OAuth token_type '{}'",
        token.token_type
    );
    ensure!(
        !token.access_token.trim().is_empty(),
        "xAI OAuth token exchange returned an empty access_token"
    );
    Ok(token)
}

pub(crate) async fn request_refresh(
    http: &reqwest::Client,
    token_endpoint: &Url,
    client_id: &str,
    client_secret: Option<&str>,
    refresh_token: &str,
) -> Result<TokenResponse> {
    let mut pairs = vec![
        ("grant_type", "refresh_token"),
        ("client_id", client_id),
        ("refresh_token", refresh_token),
    ];
    if let Some(secret) = client_secret {
        pairs.push(("client_secret", secret));
    }
    let token: TokenResponse = http
        .post(token_endpoint.clone())
        .header(
            reqwest::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .body(form_body(&pairs))
        .send()
        .await
        .context("xAI OAuth token refresh request failed")?
        .error_for_status()
        .context("xAI OAuth token refresh failed; run flsh login xai")?
        .json()
        .await
        .context("invalid xAI OAuth refresh response")?;
    ensure!(
        token.token_type.eq_ignore_ascii_case("bearer") && !token.access_token.trim().is_empty(),
        "invalid xAI OAuth refresh token payload"
    );
    Ok(token)
}

async fn run_device_code_flow(
    http: &reqwest::Client,
    discovery: &OidcDiscovery,
    client: &RegisteredClient,
    scope: &str,
) -> Result<TokenResponse> {
    let device_url = discovery
        .device_authorization_endpoint
        .as_ref()
        .context("xAI OAuth issuer does not advertise a device_authorization_endpoint")?;
    let mut pairs = vec![("client_id", client.client_id.as_str()), ("scope", scope)];
    if let Some(secret) = client.client_secret.as_deref() {
        pairs.push(("client_secret", secret));
    }
    let device: DeviceAuthorizationResponse = http
        .post(device_url.clone())
        .header(
            reqwest::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .body(form_body(&pairs))
        .send()
        .await
        .context("xAI device authorization request failed")?
        .error_for_status()
        .context("xAI device authorization was rejected")?
        .json()
        .await
        .context("invalid xAI device authorization response")?;

    if let Some(complete_url) = &device.verification_uri_complete {
        println!(
            "Complete xAI sign-in in your browser:\n{complete_url}\nVerification code: {}",
            device.user_code
        );
    } else {
        println!(
            "Open {} and enter code: {}",
            device.verification_uri, device.user_code
        );
    }

    let mut poll_secs = device.interval.unwrap_or(5).max(1);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(device.expires_in.max(30));
    loop {
        tokio::time::timeout_at(deadline, tokio::time::sleep(Duration::from_secs(poll_secs)))
            .await
            .context("xAI device sign-in timed out")?;
        let mut poll_pairs = vec![
            ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
            ("client_id", client.client_id.as_str()),
            ("device_code", device.device_code.as_str()),
        ];
        if let Some(secret) = client.client_secret.as_deref() {
            poll_pairs.push(("client_secret", secret));
        }
        let response = http
            .post(discovery.token_endpoint.clone())
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/x-www-form-urlencoded",
            )
            .body(form_body(&poll_pairs))
            .send()
            .await
            .context("xAI device token poll failed")?;
        if response.status().is_success() {
            let token: TokenResponse = response
                .json()
                .await
                .context("invalid xAI device token response")?;
            ensure!(
                token.token_type.eq_ignore_ascii_case("bearer")
                    && !token.access_token.trim().is_empty(),
                "invalid xAI OAuth device token payload"
            );
            return Ok(token);
        }
        let status = response.status();
        let bytes = response.bytes().await.unwrap_or_default();
        if let Ok(oauth_err) = serde_json::from_slice::<OAuthErrorBody>(&bytes) {
            match oauth_err.error.as_str() {
                "authorization_pending" => continue,
                "slow_down" => {
                    poll_secs = poll_secs.saturating_add(5);
                    continue;
                }
                other => {
                    let detail = oauth_err.error_description.unwrap_or_default();
                    bail!("xAI device sign-in failed ({other}): {detail}");
                }
            }
        }
        bail!(
            "xAI device sign-in failed ({status}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
}

fn bind_loopback_redirect(explicit: Option<&Url>) -> Result<(std::net::SocketAddr, String)> {
    match explicit {
        Some(url) => {
            ensure!(
                url.scheme() == "http" && matches!(url.host_str(), Some("127.0.0.1" | "localhost")),
                "--redirect-uri must be an http://127.0.0.1:<port>/... or http://localhost:<port>/... URL"
            );
            let port = url
                .port()
                .context("--redirect-uri must include an explicit port")?;
            let path = if url.path().is_empty() {
                "/auth/callback"
            } else {
                url.path()
            };
            ensure!(
                path.starts_with('/'),
                "--redirect-uri must have a valid path"
            );
            Ok((
                std::net::SocketAddr::from((Ipv4Addr::LOCALHOST, port)),
                path.to_owned(),
            ))
        }
        None => Ok((
            std::net::SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            "/auth/callback".to_owned(),
        )),
    }
}

pub(crate) async fn login(args: XaiLoginArgs) -> Result<()> {
    let (config_path, configured_auth, existing) = tokio::task::spawn_blocking(|| {
        let _lock = lock_credentials()?;
        let config_path = config_dir()?.join("config.toml");
        let config = crate::config::load_config()?;
        let auth = config
            .providers
            .get("xai")
            .and_then(|provider| provider.chat_auth.clone())
            .unwrap_or_default();
        let existing = load_credentials_at(&config_path, &auth)?;
        Ok::<_, anyhow::Error>((config_path, auth, existing))
    })
    .await??;

    let issuer = existing
        .as_ref()
        .and_then(|a| a.issuer.clone())
        .or_else(|| configured_auth.issuer.clone())
        .unwrap_or_else(|| Url::parse(DEFAULT_XAI_ISSUER).expect("static xAI issuer URL is valid"));
    let env_client_id = std::env::var("XAI_OAUTH_CLIENT_ID")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let env_client_secret = std::env::var("XAI_OAUTH_CLIENT_SECRET")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let configured_client_id = env_client_id
        .as_deref()
        .or_else(|| existing.as_ref().and_then(|a| a.client_id.as_deref()))
        .or(configured_auth.client_id.as_deref());
    let configured_client_secret = env_client_secret
        .as_deref()
        .or_else(|| {
            existing
                .as_ref()
                .and_then(|a| a.client_secret.as_ref().map(|k| k.0.as_str()))
        })
        .or_else(|| configured_auth.client_secret.as_ref().map(|k| k.0.as_str()));

    let scope = existing
        .as_ref()
        .and_then(|a| a.scope.as_deref())
        .or(configured_auth.scope.as_deref())
        .unwrap_or(DEFAULT_XAI_SCOPE)
        .to_owned();

    let http = oauth_http_client()?;
    let discovery = fetch_discovery(&http, &issuer).await?;

    if args.device {
        let client = resolve_client_registration(
            &http,
            &issuer,
            &discovery,
            configured_client_id,
            configured_client_secret,
            &[],
        )
        .await?;
        let token = run_device_code_flow(&http, &discovery, &client, &scope).await?;
        tokio::task::spawn_blocking(move || {
            let _lock = lock_credentials()?;
            save_credentials_at(&config_path, &issuer, &client, &token)
        })
        .await??;
        println!("Saved xAI subscription credentials.");
        return Ok(());
    }

    let (bind_addr, callback_path) = bind_loopback_redirect(args.redirect_uri.as_ref())?;
    let listener = TcpListener::bind(bind_addr)
        .await
        .context("failed to bind local OAuth callback listener")?;
    let redirect_uri = match &args.redirect_uri {
        Some(explicit) => explicit.to_string(),
        None => format!(
            "http://{}:{}{}",
            Ipv4Addr::LOCALHOST,
            listener.local_addr()?.port(),
            callback_path
        ),
    };

    let client = resolve_client_registration(
        &http,
        &issuer,
        &discovery,
        configured_client_id,
        configured_client_secret,
        std::slice::from_ref(&redirect_uri),
    )
    .await?;

    let state = random_secret();
    let verifier = random_secret();
    let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    let mut authorize_url = discovery.authorization_endpoint.clone();
    authorize_url.query_pairs_mut().extend_pairs([
        ("client_id", client.client_id.as_str()),
        ("response_type", "code"),
        ("redirect_uri", redirect_uri.as_str()),
        ("scope", scope.as_str()),
        ("state", state.as_str()),
        ("code_challenge_method", "S256"),
        ("code_challenge", challenge.as_str()),
    ]);
    println!(
        "Continue with xAI by opening this URL in a browser on this machine:\n{authorize_url}"
    );

    let (mut socket, _) = tokio::time::timeout(Duration::from_secs(300), listener.accept())
        .await
        .context("xAI OAuth sign-in timed out")??;
    let request = tokio::time::timeout(Duration::from_secs(10), async {
        let mut buffer = Vec::new();
        while !buffer.ends_with(b"\r\n\r\n") {
            ensure!(buffer.len() < 16384, "xAI OAuth callback is too large");
            buffer.push(
                socket
                    .read_u8()
                    .await
                    .context("incomplete xAI OAuth callback")?,
            );
        }
        String::from_utf8(buffer).context("invalid UTF-8 in xAI OAuth callback")
    })
    .await
    .context("xAI OAuth callback timed out")??;

    let path = request
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("GET "))
        .and_then(|line| line.split_whitespace().next())
        .context("invalid xAI OAuth callback request")?;
    let callback = Url::parse(&format!("http://{}{path}", Ipv4Addr::LOCALHOST))?;
    ensure!(
        callback.path() == callback_path,
        "unexpected xAI OAuth callback path '{}'",
        callback.path()
    );
    let mut params = HashMap::new();
    for (key, value) in callback.query_pairs() {
        ensure!(
            params
                .insert(key.into_owned(), value.into_owned())
                .is_none(),
            "duplicate xAI OAuth callback parameter"
        );
    }
    ensure!(
        params.get("state").map(String::as_str) == Some(state.as_str()),
        "xAI OAuth state mismatch"
    );
    if let Some(error) = params.get("error") {
        let desc = params
            .get("error_description")
            .map(|d| format!(" ({d})"))
            .unwrap_or_default();
        bail!("xAI OAuth sign-in declined: {error}{desc}");
    }
    let code = params
        .get("code")
        .context("xAI OAuth callback has no authorization code")?;
    socket
        .write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nxAI sign-in received. Return to your terminal.\n",
        )
        .await?;

    let token = exchange_authorization_code(
        &http,
        &discovery.token_endpoint,
        &client,
        code,
        &verifier,
        &redirect_uri,
    )
    .await?;
    tokio::task::spawn_blocking(move || {
        let _lock = lock_credentials()?;
        save_credentials_at(&config_path, &issuer, &client, &token)
    })
    .await??;
    println!("Saved xAI subscription credentials.");
    Ok(())
}

fn lock_credentials_in(dir: &Path) -> Result<std::fs::File> {
    std::fs::create_dir_all(dir)?;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(dir.join(XAI_LOCK_FILE))?;
    file.lock()?;
    Ok(file)
}

fn lock_credentials() -> Result<std::fs::File> {
    lock_credentials_in(&config_dir()?)
}

fn token_expired(expires_at: Option<i64>, now: i64) -> bool {
    expires_at.is_some_and(|expiry| expiry <= now.saturating_add(60))
}

struct EnvSubscriptionToken(SecretString);

#[async_trait::async_trait]
impl AccessTokenSource for EnvSubscriptionToken {
    async fn access_token(&self) -> Result<SecretString> {
        Ok(self.0.clone())
    }
}

/// File-backed xAI subscription token source supporting OAuth refresh rotation
/// and direct eligible subscription tokens without API-key fallback.
pub(crate) struct XaiSubscriptionTokens {
    config_path: PathBuf,
}

impl XaiSubscriptionTokens {
    pub(crate) fn new(config_path: PathBuf) -> Self {
        Self { config_path }
    }

    pub(crate) async fn resolve_token(&self) -> Result<SecretString> {
        let config_path = self.config_path.clone();
        let dir = config_path
            .parent()
            .context("invalid xAI config path")?
            .to_path_buf();
        let _lock = tokio::task::spawn_blocking(move || lock_credentials_in(&dir)).await??;
        let path_for_load = config_path.clone();
        let auth = tokio::task::spawn_blocking(move || {
            let contents = std::fs::read_to_string(&path_for_load)
                .with_context(|| format!("cannot read {}", path_for_load.display()))?;
            let config: Config =
                toml::from_str(&contents).context("invalid flsh configuration")?;
            let section = config
                .providers
                .get("xai")
                .and_then(|provider| provider.chat_auth.as_ref())
                .context(
                    "xAI subscription auth is not configured; set XAI_SUBSCRIPTION_TOKEN or run flsh login xai",
                )?;
            load_credentials_at(&path_for_load, section)?.context(
                "xAI subscription credentials missing; set XAI_SUBSCRIPTION_TOKEN or run flsh login xai",
            )
        })
        .await??;

        let now = chrono::Utc::now().timestamp();
        if let Some(access) = &auth.access_token
            && !access.0.trim().is_empty()
            && !token_expired(auth.expires_at, now)
        {
            return Ok(access.0.clone().into());
        }

        let refresh = auth.refresh_token.as_ref().map(|k| k.0.as_str()).filter(|s| !s.trim().is_empty()).context(
            "xAI subscription token is missing or expired and no refresh_token is available; update the token or run flsh login xai",
        )?;
        let client_id = auth
            .client_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .context("xAI OAuth client_id missing for refresh; run flsh login xai")?
            .to_owned();
        let client_secret = auth.client_secret.as_ref().map(|k| k.0.clone());
        let issuer = auth
            .issuer
            .unwrap_or_else(|| Url::parse(DEFAULT_XAI_ISSUER).expect("static xAI issuer URL"));

        let http = oauth_http_client()?;
        let discovery = fetch_discovery(&http, &issuer).await?;
        let mut refreshed = request_refresh(
            &http,
            &discovery.token_endpoint,
            &client_id,
            client_secret.as_deref(),
            refresh,
        )
        .await?;
        if refreshed.refresh_token.is_none() {
            refreshed.refresh_token = Some(refresh.to_owned());
        }
        if refreshed.scope.is_none() {
            refreshed.scope = auth.scope;
        }
        if refreshed.id_token.is_none() {
            refreshed.id_token = auth.id_token.map(|k| k.0);
        }
        let secret = SecretString::from(refreshed.access_token.clone());
        let registered = RegisteredClient {
            client_id,
            client_secret,
        };
        tokio::task::spawn_blocking(move || {
            save_credentials_at(&config_path, &issuer, &registered, &refreshed)
        })
        .await??;
        Ok(secret)
    }
}

#[async_trait::async_trait]
impl AccessTokenSource for XaiSubscriptionTokens {
    async fn access_token(&self) -> Result<SecretString> {
        let path = self.config_path.clone();
        tokio::spawn(async move { Self::new(path).resolve_token().await })
            .await
            .context("xAI subscription token task failed")?
    }
}

/// Select the active xAI subscription token source from `config`.
///
/// Precedence:
/// 1. `XAI_SUBSCRIPTION_TOKEN` environment variable (when non-empty).
/// 2. Inline `[providers.xai.chat_auth] access_token` (when non-expired, e.g. in tests or before migration).
/// 3. File-backed `XaiSubscriptionTokens` (`xai.json` in `config_dir()`).
pub(crate) fn subscription_token_source(config: &Config) -> Result<Arc<dyn AccessTokenSource>> {
    if let Some(token) = &config.env_xai_subscription_token
        && !token.0.trim().is_empty()
    {
        return Ok(Arc::new(EnvSubscriptionToken(token.0.clone().into())));
    }
    if let Some(auth) = config
        .providers
        .get("xai")
        .and_then(|entry| entry.chat_auth.as_ref())
    {
        if let Some(inline) = &auth.access_token
            && !inline.0.trim().is_empty()
            && auth.file.is_none()
            && auth.refresh_token.is_none()
            && !token_expired(auth.expires_at, chrono::Utc::now().timestamp())
        {
            return Ok(Arc::new(EnvSubscriptionToken(inline.0.clone().into())));
        }
        let path = config_dir()?.join("config.toml");
        return Ok(Arc::new(XaiSubscriptionTokens::new(path)));
    }
    bail!("xAI subscription auth is not configured")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> (String, Vec<u8>) {
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            head.push(socket.read_u8().await.unwrap());
        }
        let head_str = String::from_utf8(head).unwrap();
        let len = head_str
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length: ")
                    .map(|v| v.trim().parse::<usize>().unwrap())
            })
            .unwrap_or(0);
        let mut body = vec![0; len];
        if len > 0 {
            socket.read_exact(&mut body).await.unwrap();
        }
        (head_str, body)
    }

    #[tokio::test]
    async fn refuses_oauth_when_no_client_id_and_issuer_lacks_dynamic_registration() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let http = oauth_http_client().unwrap();
        let issuer = Url::parse("https://auth.x.ai").unwrap();
        let discovery = OidcDiscovery {
            issuer: issuer.clone(),
            authorization_endpoint: Url::parse("https://auth.x.ai/oauth2/authorize").unwrap(),
            token_endpoint: Url::parse("https://auth.x.ai/oauth2/token").unwrap(),
            device_authorization_endpoint: Some(
                Url::parse("https://auth.x.ai/oauth2/device/code").unwrap(),
            ),
            registration_endpoint: None,
        };
        let err = resolve_client_registration(
            &http,
            &issuer,
            &discovery,
            None,
            None,
            &["http://127.0.0.1:9999/auth/callback".into()],
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("does not advertise public dynamic client registration"),
            "{err}"
        );
        assert!(err.contains("client_id"), "{err}");
    }

    #[tokio::test]
    async fn oauth_discovery_rejects_external_issuers_and_token_endpoints() {
        let http = oauth_http_client().unwrap();
        let external = Url::parse("https://example.test").unwrap();
        let error = fetch_discovery(&http, &external).await.unwrap_err();
        assert!(error.to_string().contains("OAuth issuer must be"));

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let issuer = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let discovery = json!({
            "issuer": issuer,
            "authorization_endpoint": issuer.join("/oauth2/authorize").unwrap(),
            "token_endpoint": external.join("/oauth2/token").unwrap(),
        })
        .to_string();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let (head, _) = read_http_request(&mut socket).await;
            assert!(head.starts_with("GET /.well-known/openid-configuration "));
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{discovery}",
                discovery.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        let error = fetch_discovery(&http, &issuer).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("endpoint must use the issuer origin")
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn supports_rfc7591_dynamic_registration_code_exchange_and_refresh_rotation() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let issuer = Url::parse(&base).unwrap();

        let server = tokio::spawn({
            let base = base.clone();
            async move {
                // 1. OIDC discovery
                let (mut sock, _) = listener.accept().await.unwrap();
                let (head, _) = read_http_request(&mut sock).await;
                assert!(head.starts_with("GET /.well-known/openid-configuration "));
                let disc = json!({
                    "issuer": base,
                    "authorization_endpoint": format!("{base}/oauth2/authorize"),
                    "token_endpoint": format!("{base}/oauth2/token"),
                    "registration_endpoint": format!("{base}/oauth2/register")
                })
                .to_string();
                sock.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{disc}",
                        disc.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();

                // 2. Dynamic client registration
                let (mut sock, _) = listener.accept().await.unwrap();
                let (head, body) = read_http_request(&mut sock).await;
                assert!(head.starts_with("POST /oauth2/register "));
                let reg_req: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(reg_req["client_name"], "flsh");
                let reg_resp = r#"{"client_id":"oauth_client_registered"}"#;
                sock.write_all(
                    format!(
                        "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reg_resp}",
                        reg_resp.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();

                // 3. Authorization code exchange
                let (mut sock, _) = listener.accept().await.unwrap();
                let (head, body) = read_http_request(&mut sock).await;
                assert!(head.starts_with("POST /oauth2/token "));
                let params: HashMap<_, _> =
                    url::form_urlencoded::parse(&body).into_owned().collect();
                assert_eq!(params["grant_type"], "authorization_code");
                assert_eq!(params["client_id"], "oauth_client_registered");
                assert_eq!(params["code"], "auth-code-1");
                let tok_resp = r#"{"access_token":"sub-access-1","refresh_token":"sub-refresh-1","expires_in":1,"token_type":"Bearer","scope":"openid offline_access"}"#;
                sock.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{tok_resp}",
                        tok_resp.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();

                // 4. Discovery during refresh
                let (mut sock, _) = listener.accept().await.unwrap();
                let _ = read_http_request(&mut sock).await;
                sock.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{disc}",
                        disc.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();

                // 5. Refresh token rotation
                let (mut sock, _) = listener.accept().await.unwrap();
                let (_, body) = read_http_request(&mut sock).await;
                let params: HashMap<_, _> =
                    url::form_urlencoded::parse(&body).into_owned().collect();
                assert_eq!(params["grant_type"], "refresh_token");
                assert_eq!(params["client_id"], "oauth_client_registered");
                assert_eq!(params["refresh_token"], "sub-refresh-1");
                let refreshed = r#"{"access_token":"sub-access-2","refresh_token":"sub-refresh-2","expires_in":3600,"token_type":"Bearer"}"#;
                sock.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{refreshed}",
                        refreshed.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            }
        });

        let http = oauth_http_client().unwrap();
        let discovery = fetch_discovery(&http, &issuer).await.unwrap();
        let client = resolve_client_registration(
            &http,
            &issuer,
            &discovery,
            None,
            None,
            &["http://127.0.0.1:8123/auth/callback".into()],
        )
        .await
        .unwrap();
        assert_eq!(client.client_id, "oauth_client_registered");

        let exchanged = exchange_authorization_code(
            &http,
            &discovery.token_endpoint,
            &client,
            "auth-code-1",
            "pkce-verifier",
            "http://127.0.0.1:8123/auth/callback",
        )
        .await
        .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(&config_path, "[providers.xai]\napi_key = 'keep-api-key'\n").unwrap();
        save_credentials_at(&config_path, &issuer, &client, &exchanged).unwrap();

        // Force expiry within the 60s refresh window -> triggers refresh_token rotation.
        let tokens = XaiSubscriptionTokens::new(config_path.clone());
        let rotated = tokens.resolve_token().await.unwrap();
        use secrecy::ExposeSecret;
        assert_eq!(rotated.expose_secret(), "sub-access-2");

        // Verify config.toml stripped inline secrets while keeping providers.xai.api_key intact.
        let saved_toml = std::fs::read_to_string(&config_path).unwrap();
        assert!(!saved_toml.contains("sub-access"));
        assert!(!saved_toml.contains("sub-refresh"));
        let parsed: Config = toml::from_str(&saved_toml).unwrap();
        assert_eq!(
            parsed.api_key_for(&"xai".parse().unwrap()),
            Some("keep-api-key")
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.path().join("xai.json"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        server.await.unwrap();
    }

    #[tokio::test]
    async fn expired_subscription_token_without_refresh_fails_without_api_key_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        let cred_path = dir.path().join("xai.json");
        std::fs::write(
            &config_path,
            format!(
                "[providers.xai]\napi_key = 'paid-api-key'\n[providers.xai.chat_auth]\nfile = '{}'\n",
                cred_path.display()
            ),
        )
        .unwrap();
        std::fs::write(
            &cred_path,
            r#"{"access_token":"expired-sub","expires_at":10}"#,
        )
        .unwrap();

        let err = XaiSubscriptionTokens::new(config_path)
            .resolve_token()
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("expired"), "{err}");
    }
}
