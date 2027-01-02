use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use rmcp::model::{
    ClientCapabilities, ClientConfig, Implementation, ProtocolVersion, ServerNotification,
    ServerRequest,
};
use rmcp::service::{
    ClientInitializeError, NotificationContext, RequestContext, RoleClient, RunningService,
    Service, ServiceRole,
};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::transport::auth::{
    AuthClient, AuthError, AuthorizationManager, CredentialStore, OAuthClientConfig,
    OAuthTokenResponse,
};
use rmcp::transport::streamable_http_client::{
    StreamableHttpClientTransportConfig, StreamableHttpError,
};
use rmcp::{ErrorData, ServiceExt};
use tokio::time::timeout;

use super::auth::{ProviderCredentialStore, RefreshCapturingStore, access_token_of};
use super::config::McpConfigProvider;
use super::redact::without_url_details;
use super::types::McpAuthRequired;

pub(super) const CONNECTION_TIMEOUT: Duration = Duration::from_secs(30);

pub(crate) type McpService = RunningService<RoleClient, McpClient>;

/// An initialized client for a registry connection supplied by
/// [`McpConfigProvider::connect_transport`].
pub struct McpTransport(pub(super) McpService);

impl McpTransport {
    /// Use the supplied client for all streamable HTTP requests on this connection.
    /// Configure proxies, basic authentication or custom headers on the client.
    /// For SOCKS proxies enable the `socks` feature on reqwest.
    pub async fn http(url: &str, client: reqwest::Client) -> Result<Self> {
        let config = StreamableHttpClientTransportConfig::with_uri(url);
        Self::serve(StreamableHttpClientTransport::with_client(client, config)).await
    }

    /// Initialize an rmcp transport, such as a bridged stdio reader/writer pair.
    pub async fn serve<T, E, A>(transport: T) -> Result<Self>
    where
        T: rmcp::transport::IntoTransport<RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        client_info()
            .serve(transport)
            .await
            .map(Self)
            .context("MCP initialization failed")
    }
}

/// Protocol versions servers answer `initialize` with that rmcp does not list.
/// Each falls between two known versions and is spoken like the older one,
/// which still has the `initialize` handshake.
const EXTRA_PROTOCOL_VERSIONS: &[&str] = &["2026-01-26"];

pub(crate) fn client_info() -> McpClient {
    // serve starts with initialize, which newer protocol versions removed.
    McpClient(
        ClientConfig::new(
            ClientCapabilities::default(),
            Implementation::new("flashmind", env!("CARGO_PKG_VERSION")),
        )
        .with_protocol_version(ProtocolVersion::LATEST_WITH_INITIALIZE),
    )
}

/// The MCP client: rmcp's default client, but it also accepts a server that
/// answers with one of [`EXTRA_PROTOCOL_VERSIONS`] instead of refusing it.
pub(crate) struct McpClient(ClientConfig);

impl Service<RoleClient> for McpClient {
    async fn handle_request(
        &self,
        request: ServerRequest,
        context: RequestContext<RoleClient>,
    ) -> Result<<RoleClient as ServiceRole>::Resp, ErrorData> {
        Service::<RoleClient>::handle_request(&self.0, request, context).await
    }

    async fn handle_notification(
        &self,
        notification: ServerNotification,
        context: NotificationContext<RoleClient>,
    ) -> Result<(), ErrorData> {
        Service::<RoleClient>::handle_notification(&self.0, notification, context).await
    }

    fn get_info(&self) -> ClientConfig {
        Service::<RoleClient>::get_info(&self.0)
    }

    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        let extras = EXTRA_PROTOCOL_VERSIONS
            .iter()
            .filter_map(|version| serde_json::from_value(serde_json::json!(version)).ok());
        let mut versions: Vec<ProtocolVersion> = ProtocolVersion::KNOWN_VERSIONS
            .iter()
            .cloned()
            .chain(extras)
            .collect();
        versions.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        Cow::Owned(versions)
    }
}

/// Give reqwest a TLS provider when the host installed none. Without one,
/// building a client panics, also for the clients rmcp builds itself.
pub(super) fn ensure_tls_provider() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
}

pub(crate) async fn connect_http(
    provider: &Arc<dyn McpConfigProvider>,
    server_name: &str,
    url: &str,
    client_secret: Option<&str>,
    bearer_token: Option<&str>,
    requires_auth: bool,
) -> Result<McpService> {
    ensure_tls_provider();
    if let Some(token) = bearer_token {
        let result = timeout(CONNECTION_TIMEOUT, try_connect_bearer(url, token)).await;
        match result {
            Ok(Ok(service)) => return Ok(service),
            Ok(Err(e)) => {
                let error = without_url_details(&format!("{e:#}"));
                bail!("Bearer token auth failed for '{server_name}': {error}");
            }
            Err(_) => {
                bail!("MCP connection timed out for '{server_name}' (bearer)");
            }
        }
    }

    let timed_out = |_| anyhow::anyhow!("the connection timed out");
    let stored = try_connect_with_credentials(provider, server_name, url, client_secret);
    let stored = timeout(CONNECTION_TIMEOUT, stored).await;
    let mut failures = Vec::new();
    match stored.map_err(timed_out).flatten() {
        Ok(Some(service)) => return Ok(service),
        Ok(None) => {}
        Err(error) => failures.push(error),
    }
    if !requires_auth {
        let plain = timeout(CONNECTION_TIMEOUT, try_connect_plain(url)).await;
        match plain.map_err(timed_out).flatten() {
            Ok(service) => return Ok(service),
            Err(error) => failures.push(error),
        }
    }

    // A sign-in helps only when the server refused every attempt for lack of one.
    if let Some(error) = failures.iter().find(|error| !is_refused(error)) {
        let error = without_url_details(&format!("{error:#}"));
        bail!("could not connect to MCP server '{server_name}': {error}");
    }
    bail!(McpAuthRequired {
        server: server_name.to_string(),
    })
}

/// Whether the server wants a sign-in, or another one.
fn is_refused(error: &anyhow::Error) -> bool {
    if let Some(error) = error.downcast_ref::<AuthError>() {
        return matches!(
            error,
            AuthError::AuthorizationRequired | AuthError::TokenRefreshRejected(_)
        );
    }
    let Some(ClientInitializeError::TransportError { error, .. }) = error.downcast_ref() else {
        return false;
    };
    match error
        .error
        .downcast_ref::<StreamableHttpError<reqwest::Error>>()
    {
        Some(
            StreamableHttpError::AuthRequired(_)
            | StreamableHttpError::InsufficientScope(_)
            | StreamableHttpError::Auth(
                AuthError::AuthorizationRequired | AuthError::TokenRefreshRejected(_),
            ),
        ) => true,
        // A server that refuses without saying how to sign in.
        Some(StreamableHttpError::UnexpectedServerResponse(said)) => said.starts_with("HTTP 401"),
        _ => false,
    }
}

pub(crate) fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

async fn try_connect_with_credentials(
    provider: &Arc<dyn McpConfigProvider>,
    server_name: &str,
    url: &str,
    client_secret: Option<&str>,
) -> Result<Option<McpService>> {
    let store = ProviderCredentialStore::new(provider, server_name);
    let creds = match store.load().await {
        Ok(Some(c)) => c,
        Ok(None) => {
            tracing::debug!(server = %server_name, "no stored credentials");
            return Ok(None);
        }
        Err(e) => {
            tracing::warn!(server = %server_name, error = %e, "failed to load credentials");
            return Ok(None);
        }
    };

    tracing::debug!(server = %server_name, "found stored OAuth credentials");

    let Some(mut token_response) = creds.token_response else {
        tracing::warn!(server = %server_name, "stored credentials have no token_response");
        return Ok(None);
    };

    // `set_credentials` resets `token_received_at` to now, masking real
    // expiry. Check *before* calling it so we don't send a stale token.
    // Default to epoch 0 when unknown — treat as expired since we can't
    // know when the token was actually issued.
    let received_at = creds.token_received_at.unwrap_or(0);
    let expires_in = serde_json::to_value(&token_response)
        .ok()
        .and_then(|v| v.get("expires_in")?.as_u64());
    let expired = if let Some(ttl) = expires_in {
        let elapsed = now_epoch_secs().saturating_sub(received_at);
        elapsed >= ttl
    } else {
        false
    };

    if expired {
        let has_refresh = serde_json::to_value(&token_response)
            .ok()
            .and_then(|v| v.get("refresh_token")?.as_str().map(|_| ()))
            .is_some();
        if !has_refresh {
            tracing::info!(server = %server_name, "stored token expired with no refresh token");
            let _ = store.clear().await;
            return Ok(None);
        }

        tracing::debug!(server = %server_name, "stored token expired, refreshing before connect");

        let target = OAuthTarget {
            server_name,
            url,
            client_id: &creds.client_id,
            client_secret,
        };
        let mut mgr = authorization_manager(&target, token_response).await?;
        mgr.set_credential_store(store.clone());

        match mgr.refresh_token().await {
            Ok(new_token) => {
                // `refresh_token` already saved the refreshed `StoredCredentials`
                // (including `issuer` and `granted_scopes`) via `store`.
                tracing::info!(server = %server_name, "refreshed OAuth token before connect");
                token_response = new_token;
            }
            Err(e) => return Err(e.into()),
        }
    }

    // Capture the access token we connect with, so the connection store can
    // tell a genuine mid-session refresh (token changes) from a proactive
    // re-save of this same token (must be dropped to avoid a clobber race).
    let seed_access_token = access_token_of(&token_response);

    let target = OAuthTarget {
        server_name,
        url,
        client_id: &creds.client_id,
        client_secret,
    };
    let mut mgr = authorization_manager(&target, token_response).await?;

    // Seed-aware store: persist a mid-session refresh (rotated refresh token),
    // but drop a stale process's proactive re-save of the seed token so it can't
    // clobber fresher credentials written elsewhere. Genuine new tokens are
    // persisted by rmcp during OAuth completion and pre-connect refresh.
    mgr.set_credential_store(RefreshCapturingStore::new(
        Arc::new(store),
        seed_access_token,
    ));
    let client = super::http::client_builder()
        .build()
        .context("failed to build HTTP client")?;
    let auth_client = AuthClient::new(client, mgr);
    let config = StreamableHttpClientTransportConfig::with_uri(url);
    let transport = StreamableHttpClientTransport::with_client(auth_client, config);

    Ok(Some(client_info().serve(transport).await?))
}

/// The server and OAuth client an authorization manager is built for.
struct OAuthTarget<'a> {
    server_name: &'a str,
    url: &'a str,
    client_id: &'a str,
    client_secret: Option<&'a str>,
}

/// Build an authorization manager seeded with `token`. A client configuration
/// error is logged only.
async fn authorization_manager(
    target: &OAuthTarget<'_>,
    token: OAuthTokenResponse,
) -> Result<AuthorizationManager> {
    let server_name = target.server_name;
    let mut oauth_state = super::http::oauth_state(target.url).await?;
    oauth_state.set_credentials(target.client_id, token).await?;
    let mut mgr = oauth_state
        .into_authorization_manager()
        .context("the stored sign-in cannot be used")?;
    let mut client_config = OAuthClientConfig::new(target.client_id, target.url);
    if let Some(secret) = target.client_secret {
        client_config = client_config.with_client_secret(secret);
    }
    if let Err(e) = mgr.configure_client(client_config) {
        tracing::warn!(server = %server_name, error = %without_url_details(&e.to_string()), "failed to configure OAuth client");
    }
    Ok(mgr)
}

async fn try_connect_bearer(url: &str, token: &str) -> Result<McpService> {
    use reqwest::header::{self, HeaderMap, HeaderValue};

    let mut headers = HeaderMap::new();
    let val =
        HeaderValue::from_str(&format!("Bearer {token}")).context("invalid bearer token value")?;
    headers.insert(header::AUTHORIZATION, val);

    let client = super::http::client_builder()
        .default_headers(headers)
        .build()
        .context("failed to build HTTP client")?;

    let config = StreamableHttpClientTransportConfig::with_uri(url);
    let transport = StreamableHttpClientTransport::with_client(client, config);

    client_info()
        .serve(transport)
        .await
        .context("MCP connect with bearer token failed")
}

async fn try_connect_plain(url: &str) -> Result<McpService> {
    let config = StreamableHttpClientTransportConfig::with_uri(url);
    let client = super::http::client_builder()
        .build()
        .context("failed to build HTTP client")?;
    let transport = StreamableHttpClientTransport::with_client(client, config);
    Ok(client_info().serve(transport).await?)
}

pub(crate) async fn connect_stdio(
    command: &str,
    args: &[String],
    env: &HashMap<String, String>,
) -> Result<McpService> {
    use rmcp::transport::TokioChildProcess;
    use tokio::process::Command;

    let resolved = if !command.contains('/') {
        resolve_command(command).unwrap_or_else(|| command.to_owned())
    } else {
        command.to_owned()
    };

    let mut command = Command::new(&resolved);
    command.args(args).envs(env);
    let (transport, _stderr) = TokioChildProcess::builder(command)
        .stderr(std::process::Stdio::null())
        .spawn()
        .with_context(|| format!("failed to spawn MCP server: {resolved}"))?;

    timeout(CONNECTION_TIMEOUT, client_info().serve(transport))
        .await
        .context("MCP initialization timed out")?
        .context("MCP initialize failed")
}

pub(crate) fn resolve_command(command: &str) -> Option<String> {
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".to_owned());

    let output = std::process::Command::new(&shell)
        .args(["-l", "-c", &format!("which {command}")])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let path = String::from_utf8(output.stdout).ok()?.trim().to_owned();

    if path.is_empty() || !path.starts_with('/') {
        return None;
    }

    tracing::debug!(command, resolved = %path, "resolved MCP command via login shell");
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};

    /// A server on the other end of `stream` that answers `initialize` with
    /// `version`, then stays open until the client goes away.
    fn fake_server(stream: DuplexStream, version: &'static str) {
        tokio::spawn(async move {
            let (read, mut write) = tokio::io::split(stream);
            let mut lines = BufReader::new(read).lines();
            let Ok(Some(line)) = lines.next_line().await else {
                return;
            };
            let request: serde_json::Value = serde_json::from_str(&line).unwrap();
            let reply = serde_json::json!({
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {
                    "protocolVersion": version,
                    "capabilities": {},
                    "serverInfo": {"name": "fake", "version": "0"},
                },
            });
            write
                .write_all(format!("{reply}\n").as_bytes())
                .await
                .unwrap();
            while let Ok(Some(_)) = lines.next_line().await {}
        });
    }

    #[tokio::test]
    async fn supplied_http_client_routes_initialization_through_proxy() -> Result<()> {
        let proxy = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await?;
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-test", "custom".parse()?);
        let client = reqwest::Client::builder()
            .proxy(reqwest::Proxy::all(format!(
                "http://{}",
                proxy.local_addr()?
            ))?)
            .default_headers(headers)
            .build()?;

        let receive = async {
            let (mut socket, _) = proxy.accept().await?;
            let mut lines = BufReader::new(&mut socket).lines();
            let request = lines.next_line().await?.context("missing request")?;
            assert!(request.starts_with("POST http://example.invalid/mcp "));
            let mut custom = false;

            while let Some(line) = lines.next_line().await? {
                if line.is_empty() {
                    break;
                }
                custom |= line.eq_ignore_ascii_case("x-test: custom");
            }

            assert!(custom);
            socket
                .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                .await?;
            Ok::<_, anyhow::Error>(())
        };
        let connect = McpTransport::http("http://example.invalid/mcp", client);
        let (result, received) = timeout(Duration::from_secs(5), async {
            tokio::join!(connect, receive)
        })
        .await?;
        received?;
        assert!(result.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn accepts_server_answering_unlisted_dated_version() {
        let (client, server) = tokio::io::duplex(64 * 1024);
        fake_server(server, "2026-01-26");

        let McpTransport(service) = McpTransport::serve(tokio::io::split(client))
            .await
            .expect("client accepts 2026-01-26");

        let info = service.peer_info().expect("server info");
        assert_eq!(info.protocol_version.as_str(), "2026-01-26");
    }

    #[tokio::test]
    async fn plain_rmcp_client_refuses_unlisted_dated_version() {
        let (client, server) = tokio::io::duplex(64 * 1024);
        fake_server(server, "2026-01-26");

        let result = client_info().0.serve(tokio::io::split(client)).await;

        assert!(matches!(
            result,
            Err(ClientInitializeError::NoCompatibleProtocolVersion { .. })
        ));
    }

    #[test]
    fn initialization_offers_a_version_that_supports_initialize() {
        let version = client_info().get_info().protocol_version;
        assert!(version.has_initialize(), "{version} removed initialize");
    }

    #[test]
    fn supported_versions_keep_known_ones_and_add_extras() {
        let versions = client_info().supported_protocol_versions();

        for known in ProtocolVersion::KNOWN_VERSIONS {
            assert!(versions.contains(known));
        }
        assert!(versions.iter().any(|v| v.as_str() == "2026-01-26"));
    }

    #[test]
    fn test_resolve_command_finds_common_binaries() {
        let resolved = resolve_command("ls");
        assert!(resolved.is_some());
        assert!(resolved.unwrap().starts_with('/'));
    }

    #[test]
    fn test_resolve_command_returns_none_for_nonexistent() {
        let resolved = resolve_command("definitely_not_a_real_binary_abc123");
        assert!(resolved.is_none());
    }
}
