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
    NotificationContext, RequestContext, RoleClient, RunningService, Service, ServiceRole,
};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::transport::auth::{
    AuthClient, AuthorizationManager, CredentialStore, OAuthClientConfig, OAuthState,
    OAuthTokenResponse, StoredCredentials,
};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::{ErrorData, ServiceExt};
use tokio::time::timeout;

use super::auth::{
    ArcCredentialStore, ProviderCredentialStore, RefreshCapturingStore, access_token_of,
};
use super::config::McpConfigProvider;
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

pub(crate) fn make_credential_store(
    provider: &Arc<dyn McpConfigProvider>,
    server_name: &str,
) -> Arc<dyn CredentialStore> {
    Arc::new(ProviderCredentialStore {
        provider: provider.clone(),
        server_name: server_name.to_string(),
    })
}

pub(crate) async fn connect_http(
    provider: &Arc<dyn McpConfigProvider>,
    server_name: &str,
    url: &str,
    client_secret: Option<&str>,
    bearer_token: Option<&str>,
    requires_auth: bool,
) -> Result<McpService> {
    if let Some(token) = bearer_token {
        let result = timeout(CONNECTION_TIMEOUT, try_connect_bearer(url, token)).await;
        match result {
            Ok(Ok(service)) => return Ok(service),
            Ok(Err(e)) => {
                bail!("Bearer token auth failed for '{server_name}': {e}");
            }
            Err(_) => {
                bail!("MCP connection timed out for '{server_name}' (bearer)");
            }
        }
    }

    let result = timeout(
        CONNECTION_TIMEOUT,
        try_connect_with_credentials(provider, server_name, url, client_secret),
    )
    .await;
    match result {
        Ok(Some(service)) => return Ok(service),
        Ok(None) => {}
        Err(_) => {
            tracing::warn!(server = %server_name, "MCP connection timed out (credentials)");
        }
    }

    if !requires_auth {
        let result = timeout(CONNECTION_TIMEOUT, try_connect_plain(url)).await;
        match result {
            Ok(Some(service)) => return Ok(service),
            Ok(None) => {}
            Err(_) => {
                tracing::warn!(server = %server_name, "MCP connection timed out (plain)");
            }
        }
    }

    bail!(McpAuthRequired {
        server: server_name.to_string(),
    })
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
) -> Option<McpService> {
    let store = make_credential_store(provider, server_name);
    let creds = match store.load().await {
        Ok(Some(c)) => c,
        Ok(None) => {
            tracing::debug!(server = %server_name, "no stored credentials");
            return None;
        }
        Err(e) => {
            tracing::warn!(server = %server_name, error = %e, "failed to load credentials");
            return None;
        }
    };

    tracing::debug!(server = %server_name, "found stored OAuth credentials");

    let Some(mut token_response) = creds.token_response else {
        tracing::warn!(server = %server_name, "stored credentials have no token_response");
        return None;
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
            return None;
        }

        tracing::debug!(server = %server_name, "stored token expired, refreshing before connect");

        let target = OAuthTarget {
            server_name,
            url,
            client_id: &creds.client_id,
            client_secret,
        };
        let mut mgr = authorization_manager(&target, token_response).await?;
        mgr.set_credential_store(ArcCredentialStore(store.clone()));

        match mgr.refresh_token().await {
            Ok(new_token) => {
                tracing::info!(server = %server_name, "refreshed OAuth token before connect");
                let now = now_epoch_secs();
                let stored = StoredCredentials::new(
                    creds.client_id.clone(),
                    Some(new_token.clone()),
                    vec![],
                    Some(now),
                );
                if let Err(e) = store.save(stored).await {
                    tracing::warn!(server = %server_name, error = %e, "failed to persist refreshed token");
                }
                token_response = new_token;
            }
            Err(e) => {
                tracing::warn!(server = %server_name, error = %e, "token refresh failed");
                return None;
            }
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
    // clobber fresher credentials written elsewhere. Genuine new tokens are also
    // persisted explicitly by OAuth completion and the pre-connect refresh above.
    mgr.set_credential_store(RefreshCapturingStore::new(store, seed_access_token));
    let auth_client = AuthClient::new(reqwest::Client::default(), mgr);
    let config = StreamableHttpClientTransportConfig::with_uri(url);
    let transport = StreamableHttpClientTransport::with_client(auth_client, config);

    match client_info().serve(transport).await {
        Ok(service) => Some(service),
        Err(e) => {
            tracing::warn!(server = %server_name, error = %e, "connect with stored credentials failed");
            None
        }
    }
}

/// The server and OAuth client an authorization manager is built for.
struct OAuthTarget<'a> {
    server_name: &'a str,
    url: &'a str,
    client_id: &'a str,
    client_secret: Option<&'a str>,
}

/// Build an authorization manager seeded with `token`, logging and returning
/// `None` on any setup failure. A client configuration error is logged only.
async fn authorization_manager(
    target: &OAuthTarget<'_>,
    token: OAuthTokenResponse,
) -> Option<AuthorizationManager> {
    let server_name = target.server_name;
    let mut oauth_state = match OAuthState::new(target.url, None).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(server = %server_name, error = %e, "OAuth state init failed");
            return None;
        }
    };
    if let Err(e) = oauth_state.set_credentials(target.client_id, token).await {
        tracing::warn!(server = %server_name, error = %e, "set_credentials failed");
        return None;
    }
    let Some(mut mgr) = oauth_state.into_authorization_manager() else {
        tracing::warn!(server = %server_name, "into_authorization_manager returned None");
        return None;
    };
    let mut client_config = OAuthClientConfig::new(target.client_id, target.url);
    if let Some(secret) = target.client_secret {
        client_config = client_config.with_client_secret(secret);
    }
    if let Err(e) = mgr.configure_client(client_config) {
        tracing::warn!(server = %server_name, error = %e, "failed to configure OAuth client");
    }
    Some(mgr)
}

async fn try_connect_bearer(url: &str, token: &str) -> Result<McpService> {
    use reqwest::header::{self, HeaderMap, HeaderValue};

    let mut headers = HeaderMap::new();
    let val =
        HeaderValue::from_str(&format!("Bearer {token}")).context("invalid bearer token value")?;
    headers.insert(header::AUTHORIZATION, val);

    let client = reqwest::Client::builder()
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

async fn try_connect_plain(url: &str) -> Option<McpService> {
    let config = StreamableHttpClientTransportConfig::with_uri(url);
    let transport = StreamableHttpClientTransport::from_config(config);

    match client_info().serve(transport).await {
        Ok(service) => Some(service),
        Err(e) => {
            tracing::debug!(error = %e, "unauthenticated connect failed");
            None
        }
    }
}

pub(crate) async fn connect_stdio(
    command: &str,
    args: &[String],
    env: &HashMap<String, String>,
) -> Result<McpService> {
    use rmcp::transport::{ConfigureCommandExt, TokioChildProcess};
    use tokio::process::Command;

    let resolved = if !command.contains('/') {
        resolve_command(command).unwrap_or_else(|| command.to_owned())
    } else {
        command.to_owned()
    };

    let args = args.to_vec();
    let env = env.clone();
    let (transport, _stderr) =
        TokioChildProcess::builder(Command::new(&resolved).configure(move |cmd| {
            for arg in &args {
                cmd.arg(arg);
            }
            for (k, v) in &env {
                cmd.env(k, v);
            }
        }))
        .stderr(std::process::Stdio::null())
        .spawn()
        .with_context(|| format!("failed to spawn MCP server: {resolved}"))?;

    let service = client_info()
        .serve(transport)
        .await
        .context("MCP initialize failed")?;

    Ok(service)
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
    use rmcp::service::ClientInitializeError;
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
