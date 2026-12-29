use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rmcp::model::CallToolRequestParams;
use rmcp::service::{Peer, RoleClient, ServiceError};
use rmcp::transport::auth::{AuthorizationRequest, OAuthState};
use tokio::sync::Mutex as AsyncMutex;

use super::Host;
use super::auth::{AuthOutcome, McpAuthHandler, ProviderCredentialStore};
use super::config::{McpConfigProvider, McpServerConfig};
use super::redact::without_url_details;
use super::session::CALL_TIMEOUT;
use super::transport::{self, McpService};
use super::types::{
    McpToolCallResult, McpToolDef, McpToolOp, call_result_from_rmcp, tool_def_from_rmcp,
};

struct McpConnection {
    service: McpService,
    tool_names: Vec<String>,
    last_used: Instant,
    /// Names this connection, and is cloned by each request that uses it.
    in_use: Arc<()>,
}

/// Registry managing MCP server connections and their tool definitions.
///
/// Servers are added/removed at runtime via `mcp_add`/`mcp_remove` tools.
/// Each server's tools are wrapped in
/// [`McpToolWrapper`](super::tools::McpToolWrapper) and registered in the
/// agent's tool registry.
#[derive(Clone)]
pub struct McpRegistry {
    skip_permissions: Arc<AtomicBool>,
    provider: Arc<dyn McpConfigProvider>,
    auth_handler: Option<Arc<dyn McpAuthHandler>>,
    configs: Arc<AsyncMutex<HashMap<Host, McpServerConfig>>>,
    connections: Arc<AsyncMutex<HashMap<Host, McpConnection>>>,
    pending_ops: Arc<Mutex<Vec<McpToolOp>>>,
    current_tools: Arc<Mutex<HashMap<Host, Vec<McpToolDef>>>>,
    pending_auth: Arc<AsyncMutex<HashMap<Host, OAuthState>>>,
    /// Per-server restriction sets (tool names requiring approval).
    restrictions: Arc<Mutex<HashMap<Host, Arc<HashSet<String>>>>>,
    /// Per-server session-approved sets (populated at runtime by user approval).
    #[allow(clippy::type_complexity)]
    session_sets: Arc<Mutex<HashMap<Host, Arc<RwLock<HashSet<String>>>>>>,
    /// Per-server lock held while opening a connection, so concurrent callers
    /// never open two to the same server. Two at once would both refresh the
    /// same OAuth refresh token, and servers that rotate refresh tokens revoke
    /// the grant when one is reused. Nothing called under it takes it again.
    connecting: Arc<Mutex<HashMap<Host, Arc<AsyncMutex<()>>>>>,
}

impl McpRegistry {
    /// Create a new registry backed by the given config provider.
    ///
    /// The optional `auth_handler` is called when a tool invocation discovers
    /// the server needs authentication (e.g. expired OAuth token). Pass `None`
    /// to fall back to [`AuthOutcome::InteractionRequired`], which lets the
    /// caller (REPL, CLI) drive the flow.
    ///
    /// ```ignore
    /// let provider = McpDiskConfig::new("/path/to/mcp");
    /// let registry = McpRegistry::new(Arc::new(provider), None);
    /// registry.load_saved().await;
    /// ```
    pub fn new(
        provider: Arc<dyn McpConfigProvider>,
        auth_handler: Option<Arc<dyn McpAuthHandler>>,
    ) -> Self {
        Self {
            skip_permissions: Arc::new(AtomicBool::new(false)),
            provider,
            auth_handler,
            configs: Arc::new(AsyncMutex::new(HashMap::new())),
            connections: Arc::new(AsyncMutex::new(HashMap::new())),
            pending_ops: Arc::new(Mutex::new(Vec::new())),
            current_tools: Arc::new(Mutex::new(HashMap::new())),
            pending_auth: Arc::new(AsyncMutex::new(HashMap::new())),
            restrictions: Arc::new(Mutex::new(HashMap::new())),
            session_sets: Arc::new(Mutex::new(HashMap::new())),
            connecting: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    // -- Startup & config management ------------------------------------------

    /// Load all server configs from the provider and start connecting.
    ///
    /// Servers with cached tool definitions are registered immediately so the
    /// agent can see them while the real connections happen in the background.
    /// Each server is connected in a spawned task — failures are logged but
    /// do not prevent other servers from connecting.
    pub async fn load_saved(&self) {
        let saved = match self.provider.list_configs().await {
            Ok(configs) => configs,
            Err(e) => {
                tracing::warn!(error = %e, "failed to load MCP configs");
                return;
            }
        };

        for cfg in &saved {
            if !cfg.restricted_tools.is_empty() {
                self.set_restrictions(&cfg.name, cfg.restricted_tools.iter().cloned().collect());
            }
            self.configs
                .lock()
                .await
                .insert(cfg.name.clone(), cfg.clone());

            if !cfg.cached_tools.is_empty() {
                tracing::info!(server = %cfg.name, tools = cfg.cached_tools.len(), "registering cached MCP tools");

                self.current_tools
                    .lock()
                    .unwrap()
                    .insert(cfg.name.clone(), cfg.cached_tools.clone());
                self.pending_ops.lock().unwrap().push(McpToolOp::Register {
                    server_name: cfg.name.clone(),
                    tool_defs: cfg.cached_tools.clone(),
                    restricted: self.restrictions_for(&cfg.name),
                    session_approved: self.session_approved_for(&cfg.name),
                });
            }
        }

        for cfg in saved {
            let name = cfg.name.clone();
            let registry = self.clone();
            tokio::spawn(async move {
                if let Err(e) = registry.ensure_connected(&name).await {
                    if cfg.cached_tools.is_empty() {
                        tracing::warn!(server = %name, error = %e, "startup MCP connect failed (no cached tools)");
                    } else {
                        tracing::debug!(server = %name, error = %e, "startup MCP connect failed (using cached tools)");
                    }
                }
            });
        }
    }

    /// Persist a server config and register it in the in-memory map.
    ///
    /// This does **not** connect — call [`reconnect`](Self::reconnect) or
    /// [`connect`](Self::connect) afterwards if you want to establish the
    /// connection immediately.
    ///
    /// The config's `restricted_tools` apply at once and replace those of a
    /// config saved before. An empty list keeps what a host set with
    /// [`set_restrictions`](Self::set_restrictions).
    ///
    /// ```ignore
    /// registry.add(config).await?;
    /// let tools = registry.reconnect("my-server").await?;
    /// println!("{} tools available", tools.len());
    /// ```
    pub async fn add(&self, config: McpServerConfig) -> Result<()> {
        self.provider.save_config(&config).await?;
        let mut configs = self.configs.lock().await;
        let had_restrictions = configs
            .get(&config.name)
            .is_some_and(|saved| !saved.restricted_tools.is_empty());
        if had_restrictions || !config.restricted_tools.is_empty() {
            self.set_restrictions(
                &config.name,
                config.restricted_tools.iter().cloned().collect(),
            );
        }
        configs.insert(config.name.clone(), config);
        Ok(())
    }

    /// Remove a server: disconnect, delete config from disk, and queue an
    /// [`McpToolOp::Unregister`] so the agent drops its tool wrappers.
    ///
    /// Session approvals end with it. Restrictions stay in this registry, so
    /// adding the server again does not lift them, but the saved list is gone.
    pub async fn remove(&self, name: &str) -> Result<()> {
        self.drop_connection(name, None).await;

        self.configs.lock().await.remove(name);
        self.provider.delete_config(name).await?;

        self.pending_ops
            .lock()
            .unwrap()
            .push(McpToolOp::Unregister {
                server_name: name.to_string(),
            });
        self.current_tools.lock().unwrap().remove(name);
        self.session_sets.lock().unwrap().remove(name);

        tracing::info!(server = %name, "MCP server removed");
        Ok(())
    }

    // -- Restriction & session-approval accessors -----------------------------

    /// Bypass tool approval prompts for this registry and its clones.
    pub fn set_skip_permissions(&self, skip: bool) {
        self.skip_permissions.store(skip, Ordering::Relaxed);
    }

    pub fn skips_permissions(&self) -> bool {
        self.skip_permissions.load(Ordering::Relaxed)
    }

    /// Get or create the session-approved set for a server.
    ///
    /// Returns the same `Arc` on repeated calls for the same server, so all
    /// tool wrappers for that server share one set.
    pub fn session_approved_for(&self, server_name: &str) -> Arc<RwLock<HashSet<String>>> {
        self.session_sets
            .lock()
            .unwrap()
            .entry(server_name.to_string())
            .or_default()
            .clone()
    }

    /// Set the restriction list for a server (called at connection time).
    pub fn set_restrictions(&self, server_name: &str, restricted: HashSet<String>) {
        self.restrictions
            .lock()
            .unwrap()
            .insert(server_name.to_string(), Arc::new(restricted));
    }

    /// Get the restriction set for a server (empty set if none configured).
    pub fn restrictions_for(&self, server_name: &str) -> Arc<HashSet<String>> {
        self.restrictions
            .lock()
            .unwrap()
            .get(server_name)
            .cloned()
            .unwrap_or_default()
    }

    /// Check whether a specific tool on a server requires approval.
    pub fn is_tool_restricted(&self, server_name: &str, tool_name: &str) -> bool {
        self.restrictions
            .lock()
            .unwrap()
            .get(server_name)
            .is_some_and(|set| set.contains(tool_name))
    }

    // -- Accessors ------------------------------------------------------------

    /// Take all pending tool registration/unregistration ops.
    ///
    /// Called by [`ToolSync`](crate::tool_sync::ToolSync) each agent turn to
    /// apply MCP tool changes to the agent's [`ToolRegistry`](flashmind_types::tool::ToolRegistry).
    pub fn drain_pending_ops(&self) -> Vec<McpToolOp> {
        std::mem::take(&mut *self.pending_ops.lock().unwrap())
    }

    /// Snapshot of all currently known tools, keyed by server name.
    ///
    /// Includes both live tools from connected servers and cached tools from
    /// servers that haven't connected yet.
    pub fn current_mcp_tools(&self) -> HashMap<Host, Vec<McpToolDef>> {
        self.current_tools.lock().unwrap().clone()
    }

    /// Look up a server's config by name. Returns `None` if not registered.
    pub async fn get_config(&self, server_name: &str) -> Option<McpServerConfig> {
        self.configs.lock().await.get(server_name).cloned()
    }

    /// Names of all registered servers (connected or not).
    pub async fn server_names(&self) -> Vec<String> {
        self.configs.lock().await.keys().cloned().collect()
    }

    /// Check whether a server currently has an active connection.
    pub async fn is_connected(&self, server_name: &str) -> bool {
        self.connections.lock().await.contains_key(server_name)
    }

    // -- Connection management ------------------------------------------------

    /// Open a transport to the server, list its tools, and store the connection.
    ///
    /// For HTTP servers with stored OAuth credentials, the transport is created
    /// with an authenticated client. For stdio servers, the command is spawned
    /// as a child process.
    ///
    /// On success, queues an [`McpToolOp::Register`] and caches the tool
    /// definitions and the server's instructions to disk so they're available
    /// on next startup.
    pub async fn connect(&self, mut config: McpServerConfig) -> Result<Vec<McpToolDef>> {
        let service = self.open_transport(&config).await?;
        config.instructions = service
            .peer()
            .peer_info()
            .and_then(|info| info.instructions.clone())
            .filter(|text| !text.trim().is_empty());
        let tool_defs = Self::list_server_tools(&service).await?;
        let tool_names: Vec<String> = tool_defs.iter().map(|t| t.name.clone()).collect();

        tracing::info!(
            server = %config.name, tool_count = tool_names.len(),
            "MCP server connected"
        );

        self.store_connection(&config, service, tool_names, &tool_defs)
            .await;

        Ok(tool_defs)
    }

    /// Invoke a tool on a server, auto-connecting if needed.
    ///
    /// A call is sent once. When the connection breaks before the answer, the
    /// server may have done the work already, so the error says so and only
    /// the next call reconnects.
    pub async fn call_tool(
        &self,
        server_name: &str,
        tool_name: &str,
        arguments: serde_json::Value,
    ) -> Result<McpToolCallResult> {
        let (peer, in_use) = self.peer(server_name).await?;
        let args_map = arguments.as_object().cloned().unwrap_or_default();
        let params = CallToolRequestParams::new(tool_name.to_string()).with_arguments(args_map);
        match tokio::time::timeout(CALL_TIMEOUT, peer.call_tool(params)).await {
            Ok(Ok(result)) => Ok(call_result_from_rmcp(result)),
            Ok(Err(error @ ServiceError::McpError(_))) => {
                bail!(
                    "tools/call failed for '{tool_name}': {}",
                    without_url_details(&error.to_string())
                )
            }
            Ok(Err(error)) => {
                let error = without_url_details(&error.to_string());
                tracing::warn!(server = %server_name, tool = %tool_name, %error, "MCP call failed");
                self.drop_connection(server_name, Some(&in_use)).await;
                bail!("tools/call failed for '{tool_name}': {error}; completion is unknown")
            }
            Err(_) => bail!("tools/call timed out for '{tool_name}'; completion is unknown"),
        }
    }

    /// List tools from a single server, auto-connecting if needed.
    ///
    /// Unlike [`current_mcp_tools`](Self::current_mcp_tools), this always
    /// queries the live server rather than returning cached definitions.
    pub async fn list_tools(&self, server_name: &str) -> Result<Vec<McpToolDef>> {
        let (peer, _in_use) = self.peer(server_name).await?;
        Self::list_server_tools(&peer).await
    }

    /// List all registered servers with their tool names and connection status.
    ///
    /// Returns immediately using cached tools and live connection state —
    /// does **not** attempt to connect unconnected servers (that would block
    /// if a server is unreachable or waiting for auth).
    pub async fn list(&self) -> Vec<(Host, Vec<String>, Option<String>)> {
        let configs = self.configs.lock().await.clone();
        let conns = self.connections.lock().await;
        let cached = self.current_tools.lock().unwrap();

        let mut result: Vec<(Host, Vec<String>, Option<String>)> = Vec::new();
        for (name, cfg) in configs.iter() {
            if let Some(conn) = conns.get(name) {
                result.push((name.clone(), conn.tool_names.clone(), None));
            } else if let Some(tools) = cached.get(name) {
                let names = tools.iter().map(|t| t.name.clone()).collect();
                result.push((
                    name.clone(),
                    names,
                    Some("not connected, connects on the next call".into()),
                ));
            } else {
                let transport = if cfg.command.is_some() {
                    "stdio"
                } else if cfg.url.is_some() {
                    "http"
                } else {
                    "unknown"
                };
                result.push((
                    name.clone(),
                    vec![],
                    Some(format!("not connected ({transport})")),
                ));
            }
        }

        result
    }

    /// Tear down all active server connections immediately.
    ///
    /// We don't perform the graceful `cancel()` handshake: dropping a
    /// `RunningService` already tears down the underlying transport (stdio
    /// children are killed, HTTP/SSE streams are closed), so simply dropping
    /// the drained connections leaves no orphaned server. Skipping the
    /// handshake keeps CLI shutdown instant, even when several servers (or slow
    /// HTTP/SSE ones) are connected.
    pub async fn shutdown_all(&self) {
        let conns: Vec<(Host, McpConnection)> = self.connections.lock().await.drain().collect();
        if conns.is_empty() {
            return;
        }
        let count = conns.len();
        // Dropping `conns` here kills every transport.
        drop(conns);
        tracing::info!(count, "MCP servers torn down");
    }

    /// Disconnect all servers and reconnect from scratch.
    ///
    /// Useful after config changes or when the agent wants a clean slate.
    /// Returns per-server results so the caller can report failures.
    #[allow(clippy::await_holding_invalid_type, reason = "one connect per server")]
    pub async fn refresh_all(&self) -> Vec<(Host, Result<Vec<McpToolDef>>)> {
        self.shutdown_all().await;
        self.connections.lock().await.clear();
        self.current_tools.lock().unwrap().clear();
        self.pending_ops.lock().unwrap().clear();

        let configs: Vec<McpServerConfig> = self.configs.lock().await.values().cloned().collect();

        let mut results = Vec::new();
        for cfg in configs {
            let name = cfg.name.clone();
            let lock = self.connect_lock(&name);
            let _connecting = lock.lock().await;
            results.push((name, self.connect(cfg).await));
        }

        results
    }

    /// Drop the current connection (if any) and reconnect a single server.
    ///
    /// ```ignore
    /// // After a reauth command succeeds:
    /// let tools = registry.reconnect("gmail").await?;
    /// println!("reconnected with {} tools", tools.len());
    /// ```
    #[allow(clippy::await_holding_invalid_type, reason = "one connect per server")]
    pub async fn reconnect(&self, server_name: &str) -> Result<Vec<McpToolDef>> {
        let lock = self.connect_lock(server_name);
        let _connecting = lock.lock().await;
        self.drop_connection(server_name, None).await;

        let config = {
            let configs = self.configs.lock().await;
            configs
                .get(server_name)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("MCP server '{server_name}' not found"))?
        };

        self.connect(config).await
    }

    // -- Auth -----------------------------------------------------------------

    /// Try to authenticate with a server via the auth handler.
    ///
    /// If an [`McpAuthHandler`] was provided, delegates to it. Otherwise
    /// falls back to [`AuthOutcome::InteractionRequired`].
    /// On [`AuthOutcome::Completed`], automatically reconnects the server.
    pub async fn authenticate(&self, server_name: &str) -> Result<AuthOutcome> {
        let outcome = match &self.auth_handler {
            Some(handler) => handler.authenticate(server_name).await?,
            None => AuthOutcome::InteractionRequired {
                message: serde_json::json!({"server": server_name}).to_string(),
            },
        };

        if matches!(outcome, AuthOutcome::Completed) {
            self.reconnect(server_name).await?;
            tracing::info!(server = %server_name, "re-connected after authentication");
        }

        Ok(outcome)
    }

    /// Begin an OAuth authorization flow for an HTTP server.
    ///
    /// Discovers the server's OAuth metadata, registers a dynamic client (or
    /// uses a pre-configured `client_id`), and returns the authorization URL
    /// to open in a browser. The caller should redirect the user there, then
    /// call [`complete_auth`](Self::complete_auth) with the callback params.
    ///
    /// ```ignore
    /// let url = registry.start_auth("fastmail", "http://localhost:19836/callback").await?;
    /// open_browser(&url);
    /// // ... wait for callback with code + state (+ optional RFC 9207 iss) ...
    /// registry.complete_auth("fastmail", &code, &state, iss.as_deref()).await?;
    /// ```
    pub async fn start_auth(&self, server_name: &str, redirect_uri: &str) -> Result<String> {
        let (url, client_id, client_secret, scopes) = {
            let configs = self.configs.lock().await;
            let cfg = configs
                .get(server_name)
                .ok_or_else(|| anyhow::anyhow!("MCP server '{server_name}' not found"))?;
            let url = cfg
                .url
                .clone()
                .ok_or_else(|| anyhow::anyhow!("MCP server '{server_name}' has no URL"))?;
            (
                url,
                cfg.client_id.clone(),
                cfg.client_secret.clone(),
                cfg.scopes.clone(),
            )
        };

        transport::ensure_tls_provider();
        let mut oauth_state = OAuthState::new(&url, None)
            .await
            .context("OAuth metadata discovery failed")?;

        let store = ProviderCredentialStore::new(&self.provider, server_name);
        if let OAuthState::Unauthorized(ref mut mgr) = oauth_state {
            mgr.set_credential_store(store);
        }

        let mut request = AuthorizationRequest::new(redirect_uri)
            .with_client_name("flashmind")
            .with_scopes(scopes);
        if let Some(client_id) = client_id {
            request = request.with_preregistered_client(client_id);
            if let Some(client_secret) = client_secret {
                request = request.with_client_secret(client_secret);
            }
        }
        oauth_state
            .start_authorization(request)
            .await
            .context("OAuth authorization setup failed")?;

        let auth_url = oauth_state
            .get_authorization_url()
            .await
            .context("failed to get authorization URL")?;

        tracing::info!(%auth_url, server = %server_name, "OAuth authorization started");

        self.pending_auth
            .lock()
            .await
            .insert(server_name.to_string(), oauth_state);

        Ok(auth_url.to_string())
    }

    /// Complete an OAuth flow started by [`start_auth`](Self::start_auth).
    ///
    /// Exchanges the authorization `code` for tokens, persists the credentials
    /// to the config provider, and connects the server. After this succeeds,
    /// the server's tools are available via [`call_tool`](Self::call_tool).
    #[allow(clippy::await_holding_invalid_type, reason = "one connect per server")]
    pub async fn complete_auth(
        &self,
        server_name: &str,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> Result<()> {
        let mut oauth_state = self
            .pending_auth
            .lock()
            .await
            .remove(server_name)
            .ok_or_else(|| anyhow::anyhow!("no pending OAuth flow for server '{server_name}'"))?;

        tracing::debug!(server = %server_name, code_len = code.len(), state_len = state.len(), has_issuer = issuer.is_some(), "exchanging OAuth code for token");
        // Pass the RFC 9207 `iss` parameter from the callback through to rmcp.
        // Servers that advertise `authorization_response_iss_parameter_supported`
        // (e.g. Fastmail) require it back, and rmcp rejects the exchange with
        // `AuthorizationServerMissingIssuer` when it is absent.
        oauth_state
            .handle_callback_with_issuer(code, state, issuer)
            .await
            .map_err(|e| anyhow::anyhow!("OAuth token exchange for '{server_name}': {e}"))?;

        // `handle_callback_with_issuer` already persisted the complete
        // `StoredCredentials` (including `issuer` and `granted_scopes`) via
        // `ProviderCredentialStore`. Mirror them into the in-memory config so
        // `connect` -> `cache_tools_to_config` keeps them in sync.
        match self.provider.load_credentials(server_name).await {
            Ok(Some(value)) => {
                if let Some(entry) = self.configs.lock().await.get_mut(server_name) {
                    entry.credentials = Some(value);
                }
            }
            Ok(None) => {
                tracing::warn!(server = %server_name, "OAuth credentials missing from provider after token exchange");
            }
            Err(e) => {
                tracing::warn!(server = %server_name, error = %e, "failed to reload persisted OAuth credentials");
            }
        }

        let config = self.configs.lock().await.get(server_name).cloned();
        if let Some(cfg) = config {
            let lock = self.connect_lock(server_name);
            let _connecting = lock.lock().await;
            self.connect(cfg).await?;
        }

        tracing::info!(server = %server_name, "OAuth authentication completed");
        Ok(())
    }

    // -- Private helpers ------------------------------------------------------

    async fn cache_tools_to_config(&self, config: &McpServerConfig, tool_defs: &[McpToolDef]) {
        let mut updated = config.clone();
        updated.cached_tools = tool_defs.to_vec();
        if let Ok(Some(credentials)) = self.provider.load_credentials(&config.name).await {
            updated.credentials = Some(credentials);
        }
        if let Err(e) = self.provider.save_config(&updated).await {
            tracing::warn!(server = %config.name, error = %e, "failed to persist cached MCP tools");
        } else {
            tracing::debug!(server = %config.name, tools = tool_defs.len(), "cached MCP tools updated");
        }

        if let Ok(mut guard) = self.configs.try_lock()
            && let Some(entry) = guard.get_mut(&config.name)
        {
            entry.cached_tools = tool_defs.to_vec();
            entry.instructions = config.instructions.clone();
            if updated.credentials.is_some() {
                entry.credentials = updated.credentials;
            }
        }
    }

    async fn open_transport(&self, config: &McpServerConfig) -> Result<McpService> {
        let custom = tokio::time::timeout(
            transport::CONNECTION_TIMEOUT,
            self.provider.connect_transport(config),
        )
        .await
        .with_context(|| format!("MCP connection timed out for '{}'", config.name))??;

        if let Some(transport) = custom {
            return Ok(transport.0);
        }

        if let Some(ref url) = config.url {
            transport::connect_http(
                &self.provider,
                &config.name,
                url,
                config.client_secret.as_deref(),
                config.bearer_token.as_deref(),
                !config.scopes.is_empty(),
            )
            .await
        } else if let Some(ref command) = config.command {
            transport::connect_stdio(command, &config.args, &config.env).await
        } else {
            bail!("MCP server '{}' has neither command nor url", config.name);
        }
    }

    async fn list_server_tools(service: &Peer<RoleClient>) -> Result<Vec<McpToolDef>> {
        let tools = tokio::time::timeout(transport::CONNECTION_TIMEOUT, service.list_all_tools())
            .await
            .context("MCP tool discovery timed out")?
            .map_err(|error| without_url_details(&error.to_string()))
            .map_err(|error| anyhow::anyhow!("failed to list tools: {error}"))?;
        Ok(tools.iter().map(tool_def_from_rmcp).collect())
    }

    async fn store_connection(
        &self,
        config: &McpServerConfig,
        service: McpService,
        tool_names: Vec<String>,
        tool_defs: &[McpToolDef],
    ) {
        self.cache_tools_to_config(config, tool_defs).await;

        if !config.restricted_tools.is_empty() {
            self.set_restrictions(
                &config.name,
                config.restricted_tools.iter().cloned().collect(),
            );
        }

        let conn = McpConnection {
            service,
            tool_names,
            last_used: Instant::now(),
            in_use: Arc::default(),
        };

        self.drop_connection(&config.name, None).await;
        self.connections
            .lock()
            .await
            .insert(config.name.clone(), conn);

        self.current_tools
            .lock()
            .unwrap()
            .insert(config.name.clone(), tool_defs.to_vec());

        self.pending_ops.lock().unwrap().push(McpToolOp::Register {
            server_name: config.name.clone(),
            tool_defs: tool_defs.to_vec(),
            restricted: self.restrictions_for(&config.name),
            session_approved: self.session_approved_for(&config.name),
        });
    }

    fn connect_lock(&self, server_name: &str) -> Arc<AsyncMutex<()>> {
        self.connecting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(server_name.to_string())
            .or_default()
            .clone()
    }

    #[allow(clippy::await_holding_invalid_type, reason = "one connect per server")]
    async fn ensure_connected(&self, server_name: &str) -> Result<()> {
        if self.connections.lock().await.contains_key(server_name) {
            return Ok(());
        }

        // Check again under the lock: another caller may have connected while
        // this one waited.
        let lock = self.connect_lock(server_name);
        let _connecting = lock.lock().await;
        if self.connections.lock().await.contains_key(server_name) {
            return Ok(());
        }

        let config = self
            .configs
            .lock()
            .await
            .get(server_name)
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!("MCP server '{server_name}' is not registered. Use mcp_add first.")
            })?;

        tracing::info!(server = %server_name, "auto-connecting to MCP server");
        self.connect(config).await?;
        Ok(())
    }

    /// The server's peer, connecting first if needed. Requests run on it
    /// without the lock on the connections, so they do not wait for each other.
    async fn peer(&self, server_name: &str) -> Result<(Peer<RoleClient>, Arc<()>)> {
        if let Some((peer, in_use)) = self.open_peer(server_name).await {
            if !peer.is_transport_closed() {
                return Ok((peer, in_use));
            }
            self.drop_connection(server_name, Some(&in_use)).await;
        }
        self.ensure_connected(server_name).await?;
        self.open_peer(server_name)
            .await
            .with_context(|| format!("MCP server '{server_name}' is not connected"))
    }

    async fn open_peer(&self, server_name: &str) -> Option<(Peer<RoleClient>, Arc<()>)> {
        let mut conns = self.connections.lock().await;
        let conn = conns.get_mut(server_name)?;
        conn.last_used = Instant::now();
        Some((conn.service.peer().clone(), conn.in_use.clone()))
    }

    /// Close connections that haven't been used within `max_idle`.
    ///
    /// Returns the names of servers that were reaped. Their configs and cached
    /// tools remain — they'll reconnect on the next `call_tool`.
    pub async fn reap_idle(&self, max_idle: Duration) -> Vec<String> {
        let now = Instant::now();
        let idle: Vec<(Host, McpConnection)> = self
            .connections
            .lock()
            .await
            .extract_if(|_, conn| {
                now.duration_since(conn.last_used) >= max_idle
                    && Arc::strong_count(&conn.in_use) == 1
            })
            .collect();

        let mut reaped = Vec::new();
        for (name, conn) in idle {
            conn.service.cancel().await.ok();
            tracing::info!(server = %name, "reaped idle MCP connection");
            reaped.push(name);
        }

        reaped
    }

    /// Close the server's connection, or only the one that `opened` names.
    async fn drop_connection(&self, server_name: &str, opened: Option<&Arc<()>>) {
        let dead = {
            let mut conns = self.connections.lock().await;
            match conns.get(server_name) {
                Some(conn) if opened.is_none_or(|opened| Arc::ptr_eq(opened, &conn.in_use)) => {
                    conns.remove(server_name)
                }
                _ => None,
            }
        };
        if let Some(dead) = dead {
            dead.service.cancel().await.ok();
        }
    }
}

// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct InMemoryProvider;

    #[async_trait::async_trait]
    impl crate::mcp::config::McpConfigProvider for InMemoryProvider {
        async fn connect_transport(
            &self,
            config: &McpServerConfig,
        ) -> Result<Option<crate::mcp::McpTransport>> {
            match config.name.as_str() {
                "blocked" => bail!("proxy unavailable"),
                "bridge" => {
                    let mut command = tokio::process::Command::new("python3");
                    command.arg("-c").arg(include_str!("test_server.py"));
                    let child = rmcp::transport::TokioChildProcess::new(command)?;

                    crate::mcp::McpTransport::serve(child).await.map(Some)
                }
                _ => Ok(None),
            }
        }

        async fn list_configs(&self) -> Result<Vec<McpServerConfig>> {
            Ok(vec![])
        }
        async fn save_config(&self, _: &McpServerConfig) -> Result<()> {
            Ok(())
        }
        async fn delete_config(&self, _: &str) -> Result<()> {
            Ok(())
        }
        async fn save_credentials(&self, _: &str, _: &serde_json::Value) -> Result<()> {
            Ok(())
        }
        async fn load_credentials(&self, _: &str) -> Result<Option<serde_json::Value>> {
            Ok(None)
        }
    }

    fn make_registry() -> McpRegistry {
        let provider: Arc<dyn crate::mcp::config::McpConfigProvider> = Arc::new(InMemoryProvider);
        McpRegistry::new(provider, None)
    }

    #[tokio::test]
    async fn custom_transport_is_used_for_discovery_calls_and_reconnect() -> Result<()> {
        let registry = make_registry();
        registry
            .add(McpServerConfig {
                name: "bridge".into(),
                ..Default::default()
            })
            .await?;

        for _ in 0..2 {
            let tools = registry.reconnect("bridge").await?;
            assert_eq!(tools.len(), 2);
            let result = registry
                .call_tool("bridge", "start_agent", serde_json::json!({}))
                .await?;
            assert!(!result.is_error);
        }

        registry.remove("bridge").await
    }

    async fn bridge() -> McpRegistry {
        let registry = make_registry();
        let config = McpServerConfig {
            name: "bridge".into(),
            ..Default::default()
        };
        registry.add(config).await.unwrap();
        registry
    }

    #[tokio::test]
    async fn a_call_that_kills_its_server_is_not_sent_again() {
        let registry = bridge().await;
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("log");
        let arguments = serde_json::json!({"task": "die", "log": log});
        let error = registry
            .call_tool("bridge", "start_agent", arguments)
            .await
            .err()
            .unwrap();
        assert_eq!(std::fs::read_to_string(&log).unwrap(), "called\n");
        assert!(error.to_string().contains("completion is unknown"));

        // The next call gets a new connection.
        let task = serde_json::json!({"task": "work"});
        let result = registry.call_tool("bridge", "start_agent", task).await;
        assert!(!result.unwrap().is_error);
        registry.shutdown_all().await;
    }

    #[tokio::test]
    async fn a_waiting_call_blocks_no_other_and_times_out() {
        let registry = bridge().await;
        let hang = serde_json::json!({"task": "hang"});
        let waiting = registry.call_tool("bridge", "start_agent", hang.clone());
        tokio::pin!(waiting);
        // Connect and send the call that gets no answer.
        let sent = tokio::time::timeout(Duration::from_secs(2), &mut waiting).await;
        assert!(sent.is_err());
        let work = serde_json::json!({"task": "work"});
        let other = registry.call_tool("bridge", "start_agent", work);
        let other = tokio::time::timeout(Duration::from_secs(20), other).await;
        assert!(!other.expect("the call waited").unwrap().is_error);

        tokio::time::pause();
        let error = waiting.await.err().unwrap();
        assert!(error.to_string().contains("timed out"), "{error}");
        tokio::time::resume();
        registry.shutdown_all().await;
    }

    #[tokio::test]
    async fn a_stdio_server_that_never_answers_times_out() {
        for (method, expected) in [
            ("initialize", "MCP initialization timed out"),
            ("tools/list", "MCP tool discovery timed out"),
        ] {
            let registry = make_registry();
            let connecting = registry.connect(McpServerConfig {
                name: "silent".into(),
                command: Some("python3".into()),
                args: vec!["-c".into(), include_str!("test_server.py").into()],
                env: HashMap::from([("HANG_ON".into(), method.into())]),
                ..Default::default()
            });
            tokio::pin!(connecting);
            // Start the server and send the request that gets no answer.
            let sent = tokio::time::timeout(Duration::from_secs(2), &mut connecting).await;
            assert!(sent.is_err(), "{method}");

            tokio::time::pause();
            let result = tokio::time::timeout(Duration::from_secs(120), connecting).await;
            tokio::time::resume();
            let error = result.expect("it waited").unwrap_err();
            assert_eq!(error.to_string(), expected);
        }
    }

    #[tokio::test]
    async fn custom_transport_error_blocks_default_connection() {
        let error = make_registry()
            .connect(McpServerConfig {
                name: "blocked".into(),
                command: Some("missing-command".into()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "proxy unavailable");
    }

    #[test]
    fn test_session_approved_set_created_per_server() {
        let registry = make_registry();

        let set1 = registry.session_approved_for("gmail");
        let set2 = registry.session_approved_for("gmail");
        // Same server returns the same Arc
        assert!(Arc::ptr_eq(&set1, &set2));

        let set3 = registry.session_approved_for("github");
        // Different server returns different Arc
        assert!(!Arc::ptr_eq(&set1, &set3));
    }

    #[test]
    fn test_is_tool_restricted() {
        let registry = make_registry();

        let restricted: HashSet<String> = ["send_email".into()].into_iter().collect();
        registry.set_restrictions("gmail", restricted);

        assert!(registry.is_tool_restricted("gmail", "send_email"));
        assert!(!registry.is_tool_restricted("gmail", "search_emails"));
        assert!(!registry.is_tool_restricted("github", "send_email"));
    }

    #[test]
    fn test_restrictions_for_returns_empty_set_when_unset() {
        let registry = make_registry();

        let set = registry.restrictions_for("nonexistent");
        assert!(set.is_empty());
    }

    /// Provider that counts how many connects are reading credentials at once.
    /// The credential read is where a connect would refresh the OAuth token.
    #[derive(Default)]
    struct CountingProvider {
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
        loads: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl crate::mcp::config::McpConfigProvider for CountingProvider {
        async fn list_configs(&self) -> Result<Vec<McpServerConfig>> {
            Ok(vec![])
        }
        async fn save_config(&self, _: &McpServerConfig) -> Result<()> {
            Ok(())
        }
        async fn delete_config(&self, _: &str) -> Result<()> {
            Ok(())
        }
        async fn save_credentials(&self, _: &str, _: &serde_json::Value) -> Result<()> {
            Ok(())
        }
        async fn load_credentials(&self, _: &str) -> Result<Option<serde_json::Value>> {
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            self.loads.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(50)).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            Ok(None)
        }
    }

    // An OAuth-only HTTP server with no stored credentials: every connect reads
    // credentials once and then fails with auth required, without any network.
    fn oauth_config(name: &str) -> McpServerConfig {
        McpServerConfig {
            name: name.to_string(),
            url: Some("http://127.0.0.1:9/mcp".to_string()),
            scopes: vec!["mail".to_string()],
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn test_concurrent_connects_to_one_server_are_serialized() {
        let provider = Arc::new(CountingProvider::default());
        let registry = McpRegistry::new(provider.clone(), None);
        registry.add(oauth_config("fastmail")).await.unwrap();

        // Same shape as the startup race: a background connect from
        // load_saved plus a tool call arriving at the same time.
        let background = {
            let registry = registry.clone();
            tokio::spawn(async move { registry.ensure_connected("fastmail").await })
        };
        let (call, connect) = tokio::join!(
            registry.call_tool("fastmail", "search", serde_json::json!({})),
            registry.ensure_connected("fastmail"),
        );
        let background = background.await.unwrap();

        assert!(call.is_err());
        assert!(connect.is_err());
        assert!(background.is_err());
        assert!(provider.loads.load(Ordering::SeqCst) >= 3);
        assert_eq!(provider.max_in_flight.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_connects_to_different_servers_do_not_wait_on_each_other() {
        let provider = Arc::new(CountingProvider::default());
        let registry = McpRegistry::new(provider.clone(), None);
        registry.add(oauth_config("fastmail")).await.unwrap();
        registry.add(oauth_config("github")).await.unwrap();

        let (a, b) = tokio::join!(
            registry.ensure_connected("fastmail"),
            registry.ensure_connected("github"),
        );

        assert!(a.is_err());
        assert!(b.is_err());
        assert_eq!(provider.max_in_flight.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn test_set_restrictions_overwrites_previous() {
        let registry = make_registry();

        let first: HashSet<String> = ["send_email".into()].into_iter().collect();
        registry.set_restrictions("gmail", first);
        assert!(registry.is_tool_restricted("gmail", "send_email"));

        let second: HashSet<String> = ["delete_email".into()].into_iter().collect();
        registry.set_restrictions("gmail", second);
        assert!(!registry.is_tool_restricted("gmail", "send_email"));
        assert!(registry.is_tool_restricted("gmail", "delete_email"));
    }
    #[tokio::test]
    async fn test_connect_keeps_and_refreshes_the_servers_instructions() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("server.py");
        tokio::fs::write(&source, include_str!("test_server.py"))
            .await
            .unwrap();
        let provider: Arc<dyn McpConfigProvider> =
            crate::mcp::McpDiskConfig::new(dir.path().join("configs"));
        let registry = McpRegistry::new(provider.clone(), None);
        let config = |instructions: Option<&str>| McpServerConfig {
            name: "fixture".into(),
            command: Some("python3".into()),
            args: vec![source.to_str().unwrap().into()],
            env: instructions
                .map(|text| HashMap::from([("MCP_INSTRUCTIONS".into(), text.into())]))
                .unwrap_or_default(),
            ..Default::default()
        };
        registry
            .add(config(Some("Search before you write.")))
            .await
            .unwrap();

        registry
            .connect(config(Some("Search before you write.")))
            .await
            .unwrap();
        let saved = provider.list_configs().await.unwrap();
        assert_eq!(
            saved[0].instructions.as_deref(),
            Some("Search before you write.")
        );
        assert_eq!(
            registry
                .get_config("fixture")
                .await
                .unwrap()
                .instructions
                .as_deref(),
            Some("Search before you write.")
        );

        registry.connect(config(None)).await.unwrap();
        let saved = provider.list_configs().await.unwrap();
        assert_eq!(saved[0].instructions, None);
        assert_eq!(
            registry.get_config("fixture").await.unwrap().instructions,
            None
        );
        registry.shutdown_all().await;
    }

    async fn spawn_fake_oauth_mcp_server() -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server_base = base.clone();

        let handle = tokio::spawn(async move {
            let mut active_token = "tok-1".to_string();

            while let Ok((stream, _)) = listener.accept().await {
                let mut reader = BufReader::new(stream);
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).await.unwrap_or(0) == 0 {
                    continue;
                }
                let mut parts = request_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");

                let mut content_length = 0usize;
                let mut auth_header = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                        break;
                    }
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((name, value)) = trimmed.split_once(':') {
                        if name.eq_ignore_ascii_case("content-length") {
                            content_length = value.trim().parse().unwrap_or(0);
                        } else if name.eq_ignore_ascii_case("authorization") {
                            auth_header = Some(value.trim().to_string());
                        }
                    }
                }

                let mut body = vec![0u8; content_length];
                if content_length > 0 && reader.read_exact(&mut body).await.is_err() {
                    continue;
                }
                let body_str = String::from_utf8_lossy(&body);

                let (status, content_type, response_body) = match (method, path) {
                    ("GET", "/.well-known/oauth-authorization-server") => (
                        "200 OK",
                        "application/json",
                        serde_json::json!({
                            "issuer": server_base,
                            "authorization_endpoint": format!("{server_base}/authorize"),
                            "token_endpoint": format!("{server_base}/token"),
                            "registration_endpoint": format!("{server_base}/register"),
                            "response_types_supported": ["code"],
                            "code_challenge_methods_supported": ["S256"],
                            "authorization_response_iss_parameter_supported": true,
                        })
                        .to_string(),
                    ),
                    ("POST", "/register") => (
                        "201 Created",
                        "application/json",
                        serde_json::json!({
                            "client_id": "test-client",
                            "redirect_uris": ["http://127.0.0.1:43210/callback"],
                            "token_endpoint_auth_method": "none",
                        })
                        .to_string(),
                    ),
                    ("POST", "/token") if body_str.contains("grant_type=authorization_code") => (
                        "200 OK",
                        "application/json",
                        serde_json::json!({
                            "access_token": "tok-1",
                            "token_type": "Bearer",
                            "expires_in": 3600,
                            "refresh_token": "ref-1",
                            "scope": "mail",
                        })
                        .to_string(),
                    ),
                    ("POST", "/token") if body_str.contains("grant_type=refresh_token") => {
                        active_token = "tok-2".to_string();
                        (
                            "200 OK",
                            "application/json",
                            serde_json::json!({
                                "access_token": "tok-2",
                                "token_type": "Bearer",
                                "expires_in": 3600,
                                "refresh_token": "ref-2",
                                "scope": "mail",
                            })
                            .to_string(),
                        )
                    }
                    ("POST", "/mcp") => {
                        let expected = format!("Bearer {active_token}");
                        if auth_header.as_deref() != Some(expected.as_str()) {
                            ("401 Unauthorized", "application/json", "{}".to_string())
                        } else {
                            let req: serde_json::Value =
                                serde_json::from_str(&body_str).unwrap_or_default();
                            match req.get("method").and_then(|m| m.as_str()) {
                                Some("initialize") => (
                                    "200 OK",
                                    "application/json",
                                    serde_json::json!({
                                        "jsonrpc": "2.0",
                                        "id": req["id"],
                                        "result": {
                                            "protocolVersion": "2025-11-25",
                                            "capabilities": { "tools": {} },
                                            "serverInfo": { "name": "fake-oauth", "version": "1.0" },
                                        },
                                    })
                                    .to_string(),
                                ),
                                Some("tools/list") => (
                                    "200 OK",
                                    "application/json",
                                    serde_json::json!({
                                        "jsonrpc": "2.0",
                                        "id": req["id"],
                                        "result": { "tools": [] },
                                    })
                                    .to_string(),
                                ),
                                _ => ("202 Accepted", "application/json", String::new()),
                            }
                        }
                    }
                    ("DELETE", "/mcp") => ("204 No Content", "text/plain", String::new()),
                    _ => ("404 Not Found", "text/plain", String::new()),
                };

                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                    response_body.len()
                );
                let mut stream = reader.into_inner();
                let _ = stream.write_all(response.as_bytes()).await;
            }
        });

        (base, handle)
    }

    #[tokio::test]
    async fn oauth_completion_and_refresh_preserve_issuer() {
        let (base, server) = spawn_fake_oauth_mcp_server().await;
        let dir = tempfile::tempdir().unwrap();
        let provider: Arc<dyn McpConfigProvider> =
            crate::mcp::McpDiskConfig::new(dir.path().join("configs"));
        let registry = McpRegistry::new(provider.clone(), None);

        registry
            .add(McpServerConfig {
                name: "oauth-test".into(),
                url: Some(format!("{base}/mcp")),
                scopes: vec!["mail".into()],
                ..Default::default()
            })
            .await
            .unwrap();

        let auth_url = registry
            .start_auth("oauth-test", "http://127.0.0.1:43210/callback")
            .await
            .unwrap();
        let parsed = url::Url::parse(&auth_url).unwrap();
        let state = parsed
            .query_pairs()
            .find(|(k, _)| k == "state")
            .map(|(_, v)| v.into_owned())
            .expect("state parameter in auth URL");

        registry
            .complete_auth("oauth-test", "code-1", &state, Some(&base))
            .await
            .unwrap();

        let saved = provider
            .load_credentials("oauth-test")
            .await
            .unwrap()
            .expect("credentials saved after OAuth completion");
        assert_eq!(saved["issuer"].as_str(), Some(base.as_str()));
        assert_eq!(saved["token_response"]["access_token"], "tok-1");
        assert_eq!(saved["granted_scopes"], serde_json::json!(["mail"]));

        // Mark the access token expired and reconnect to exercise pre-connect refresh.
        let mut expired = saved;
        expired["token_received_at"] = serde_json::json!(0);
        provider
            .save_credentials("oauth-test", &expired)
            .await
            .unwrap();

        registry.reconnect("oauth-test").await.unwrap();

        let refreshed = provider
            .load_credentials("oauth-test")
            .await
            .unwrap()
            .expect("credentials saved after token refresh");
        assert_eq!(refreshed["issuer"].as_str(), Some(base.as_str()));
        assert_eq!(refreshed["token_response"]["access_token"], "tok-2");
        assert_eq!(refreshed["token_response"]["refresh_token"], "ref-2");

        registry.shutdown_all().await;
        server.abort();
    }
}
