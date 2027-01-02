//! [`CopilotProvider`] implementation of [`LlmProvider`].

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use async_trait::async_trait;
use flashmind_types::SessionId;
use flashmind_types::llm::{
    CompletionRequest, CompletionStream, FinishReason, LlmProvider, ModelCapabilities,
    ModelCategory, ModelInfo, ModelPricing, StreamEvent, TokenUsage, ToolDefinition,
};
use flashmind_types::message::{ContentPart, Message, Role};
use flashmind_types::model::{Model, Provider, ReasoningLevel, ReasoningSummary};
use secrecy::ExposeSecret;
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use url::Url;
use uuid::Uuid;

use crate::ContextWindowCache;

use super::client::JsonRpcConnection;
use super::types::{
    CopilotAuth, CopilotError, CopilotTransport, CreateSessionResponse, ModelsListResult,
    NESTED_SESSION_OPTIONS_PROTOCOL_VERSION, SessionEvent, WireAttachment, WireModel,
    WireToolDefinition, is_github_user_token_prefix, validate_github_token,
};

/// Upper bound on in-flight tool-paused Copilot sessions retained in memory.
const MAX_PARKED_SESSIONS: usize = 32;

/// Builder for [`CopilotProvider`].
#[derive(Clone, Default)]
pub struct CopilotProviderBuilder {
    transport: CopilotTransport,
    auth: CopilotAuth,
    context_cache: Option<Arc<ContextWindowCache>>,
}

impl fmt::Debug for CopilotProviderBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CopilotProviderBuilder")
            .field("transport", &self.transport)
            .field("auth", &self.auth)
            .field("has_context_cache", &self.context_cache.is_some())
            .finish()
    }
}

impl CopilotProviderBuilder {
    /// Set the `copilot` or `copilot-runtime` executable path for stdio server mode.
    pub fn cli_path(mut self, program: impl Into<PathBuf>) -> Self {
        self.transport = CopilotTransport::SpawnedStdio {
            program: program.into(),
            prefix_args: Vec::new(),
        };
        self
    }

    /// Set an executable and prefix arguments placed before `--server --stdio --no-auto-update`.
    pub fn cli_command<I, S>(mut self, program: impl Into<PathBuf>, prefix_args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.transport = CopilotTransport::SpawnedStdio {
            program: program.into(),
            prefix_args: prefix_args.into_iter().map(Into::into).collect(),
        };
        self
    }

    /// Connect to an external `copilot-runtime --server` TCP endpoint.
    pub fn tcp(mut self, host: impl Into<String>, port: u16) -> Self {
        self.transport = CopilotTransport::Tcp {
            host: host.into(),
            port,
        };
        self
    }

    /// Configure an external TCP runtime server from a `tcp://host:port` or `http://host:port` URL.
    pub fn server_url(mut self, url: Url) -> Result<Self, CopilotError> {
        let raw = url.to_string();
        match url.scheme() {
            "tcp" | "http" => {}
            _ => {
                return Err(CopilotError::InvalidServerUrl {
                    url: raw,
                    reason: "scheme must be tcp:// or http:// pointing to a Copilot JSON-RPC server",
                });
            }
        }
        if !matches!(url.path(), "" | "/") || url.query().is_some() || url.fragment().is_some() {
            return Err(CopilotError::InvalidServerUrl {
                url: raw,
                reason: "URL must not include a path, query, or fragment",
            });
        }
        let host = url
            .host_str()
            .filter(|host| !host.is_empty())
            .ok_or_else(|| CopilotError::InvalidServerUrl {
                url: raw.clone(),
                reason: "missing hostname",
            })?
            .to_owned();
        let port = url
            .port_or_known_default()
            .ok_or(CopilotError::InvalidServerUrl {
                url: raw,
                reason: "missing TCP port",
            })?;
        self.transport = CopilotTransport::Tcp { host, port };
        Ok(self)
    }

    /// Authenticate with an explicit GitHub user token (`gho_`, `ghu_`, or `github_pat_`).
    pub fn github_token(mut self, token: impl AsRef<str>) -> Result<Self, CopilotError> {
        let secret = validate_github_token(token.as_ref())?;
        self.auth = CopilotAuth::GitHubToken(secret);
        Ok(self)
    }

    /// Authenticate to an external TCP runtime server using a connection token.
    pub fn connection_token(mut self, token: impl AsRef<str>) -> Result<Self, CopilotError> {
        let trimmed = token.as_ref().trim();
        if trimmed.is_empty() {
            return Err(CopilotError::InvalidAuth(
                "connection token must not be empty".to_owned(),
            ));
        }
        self.auth = CopilotAuth::ConnectionToken(secrecy::SecretString::from(trimmed.to_owned()));
        Ok(self)
    }

    /// Configure a token supplied through generic provider credential settings.
    ///
    /// Rejects unsupported `ghp_` classic PATs and `ghs_` installation tokens.
    /// On spawned stdio transports (or when the token uses a GitHub user token
    /// prefix), configures [`CopilotAuth::GitHubToken`]; otherwise configures
    /// [`CopilotAuth::ConnectionToken`] for external TCP servers.
    pub fn auth_token(self, token: impl AsRef<str>) -> Result<Self, CopilotError> {
        let raw = token.as_ref();
        if matches!(self.transport, CopilotTransport::SpawnedStdio { .. })
            || is_github_user_token_prefix(raw)
            || raw.trim().starts_with("ghp_")
            || raw.trim().starts_with("ghs_")
        {
            self.github_token(raw)
        } else {
            self.connection_token(raw)
        }
    }

    /// Share an external [`ContextWindowCache`] across providers.
    pub fn context_cache(mut self, cache: Arc<ContextWindowCache>) -> Self {
        self.context_cache = Some(cache);
        self
    }

    /// Validate configuration and build the [`CopilotProvider`].
    pub fn build(self) -> Result<CopilotProvider, CopilotError> {
        match &self.transport {
            CopilotTransport::SpawnedStdio { program, .. } => {
                if program.as_os_str().is_empty() {
                    return Err(CopilotError::InvalidAuth(
                        "Copilot CLI executable path must not be empty".to_owned(),
                    ));
                }
                if matches!(self.auth, CopilotAuth::ConnectionToken(_)) {
                    return Err(CopilotError::InvalidAuth(
                        "connection tokens are supported only with TCP runtime servers".to_owned(),
                    ));
                }
            }
            CopilotTransport::Tcp { host, port } => {
                if host.trim().is_empty() || *port == 0 {
                    return Err(CopilotError::InvalidServerUrl {
                        url: format!("{host}:{port}"),
                        reason: "host must be non-empty and port must be non-zero",
                    });
                }
            }
        }

        Ok(CopilotProvider {
            transport: self.transport,
            auth: self.auth,
            connection: Arc::new(Mutex::new(ConnectionState::Empty)),
            context_cache: self
                .context_cache
                .unwrap_or_else(|| Arc::new(ContextWindowCache::new())),
            capabilities_cache: RwLock::new(HashMap::new()),
            parked_sessions: Arc::new(Mutex::new(VecDeque::new())),
        })
    }
}

/// Streaming [`LlmProvider`] backed by the official GitHub Copilot CLI JSON-RPC runtime.
pub struct CopilotProvider {
    transport: CopilotTransport,
    auth: CopilotAuth,
    connection: SharedConnectionSlot,
    context_cache: Arc<ContextWindowCache>,
    capabilities_cache: RwLock<HashMap<String, ModelCapabilities>>,
    parked_sessions: Arc<Mutex<VecDeque<ParkedSession>>>,
}

impl Default for CopilotProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl CopilotProvider {
    /// Create a provider that spawns `copilot --server --stdio --no-auto-update`
    /// using the signed-in Copilot CLI subscription.
    pub fn new() -> Self {
        Self {
            transport: CopilotTransport::default(),
            auth: CopilotAuth::LoggedInUser,
            connection: Arc::new(Mutex::new(ConnectionState::Empty)),
            context_cache: Arc::new(ContextWindowCache::new()),
            capabilities_cache: RwLock::new(HashMap::new()),
            parked_sessions: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    /// Configure a custom CLI path, external TCP server, or authentication token.
    pub fn builder() -> CopilotProviderBuilder {
        CopilotProviderBuilder::default()
    }

    async fn connection(&self) -> Result<Arc<JsonRpcConnection>, CopilotError> {
        get_or_connect(&self.connection, &self.transport, &self.auth).await
    }

    /// Fetch the available Copilot model catalog from the runtime via `models.list`.
    pub async fn fetch_models(&self) -> Result<Vec<ModelInfo>, CopilotError> {
        let connection = self.connection().await?;
        let params = match self.tcp_github_token() {
            Some(token) => json!({ "gitHubToken": token }),
            None => json!({}),
        };
        let result = connection.call("models.list", Some(params)).await?;
        let parsed: ModelsListResult = serde_json::from_value(result)
            .map_err(|error| CopilotError::Protocol(error.to_string()))?;
        Ok(parsed
            .models
            .into_iter()
            .map(|model| self.map_wire_model(model))
            .collect())
    }

    fn tcp_github_token(&self) -> Option<&str> {
        match (&self.transport, &self.auth) {
            (CopilotTransport::Tcp { .. }, CopilotAuth::GitHubToken(token)) => {
                Some(token.expose_secret())
            }
            _ => None,
        }
    }

    fn map_wire_model(&self, wire: WireModel) -> ModelInfo {
        let supports = wire
            .capabilities
            .as_ref()
            .and_then(|caps| caps.supports.as_ref());
        let limits = wire
            .capabilities
            .as_ref()
            .and_then(|caps| caps.limits.as_ref());

        let context_length = limits
            .and_then(|lim| lim.max_context_window_tokens.or(lim.max_prompt_tokens))
            .and_then(|tokens| u32::try_from(tokens).ok());
        let max_completion_tokens = limits
            .and_then(|lim| lim.max_output_tokens)
            .and_then(|tokens| u32::try_from(tokens).ok());

        if let Some(ctx) = context_length {
            self.context_cache.set(&wire.id, ctx);
        }

        let capabilities = ModelCapabilities {
            tool_calling: supports.and_then(|s| s.tool_calls).unwrap_or(true),
            images: supports.and_then(|s| s.vision).unwrap_or(false),
            reasoning: supports.and_then(|s| s.reasoning_effort).unwrap_or(false),
            ..Default::default()
        };

        if let Ok(mut guard) = self.capabilities_cache.write() {
            guard.insert(wire.id.clone(), capabilities);
        }

        let mut categories = capabilities.categories();
        if capabilities.tool_calling && !categories.contains(&ModelCategory::Tools) {
            categories.push(ModelCategory::Tools);
        }

        ModelInfo {
            video: Default::default(),
            id: wire.id,
            name: wire.name,
            created_at: None,
            context_length,
            max_completion_tokens,
            capabilities,
            categories,
            pricing: ModelPricing::default(),
            image: Default::default(),
        }
    }
}

#[async_trait]
impl LlmProvider for CopilotProvider {
    fn name(&self) -> &str {
        "copilot"
    }

    fn provider(&self) -> Provider {
        Provider::Custom("copilot".to_owned())
    }

    async fn context_window(&self, model: &Model) -> Option<u32> {
        let name = model.capability_name();
        if let Some(cached) = self.context_cache.get(name) {
            return Some(cached);
        }
        let _ = self.fetch_models().await;
        self.context_cache.get(name)
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        match self.fetch_models().await {
            Ok(models) => Some(models),
            Err(error) => {
                tracing::warn!(%error, "failed to list GitHub Copilot models");
                None
            }
        }
    }

    async fn capabilities(&self, model: &Model) -> ModelCapabilities {
        let name = model.capability_name();
        if let Ok(guard) = self.capabilities_cache.read()
            && let Some(cached) = guard.get(name)
        {
            return *cached;
        }
        fallback_capabilities(name)
    }

    fn supports_native_context(&self, _request: &CompletionRequest) -> bool {
        false
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        let model_name = request.model.capability_name().to_owned();
        let visible_tools: Vec<ToolDefinition> =
            crate::deferred::visible(&request.messages, &request.tools)
                .into_iter()
                .cloned()
                .collect();
        let visible_tool_names: Vec<String> =
            visible_tools.iter().map(|tool| tool.name.clone()).collect();

        let tcp_github_token = self.tcp_github_token().map(str::to_owned);
        let parked_sessions = Arc::clone(&self.parked_sessions);
        let transport = self.transport.clone();
        let auth = self.auth.clone();

        // Try to resume a parked tool-call session before touching the shared connection.
        let resumed = take_matching_parked_session(
            &parked_sessions,
            request.session_id.as_ref(),
            &model_name,
            &visible_tool_names,
            &request.messages,
        );

        let shared_connection_provider = Arc::clone(&self.connection);

        Box::pin(async_stream::try_stream! {
            let mut active = match resumed {
                Some((parked, tool_replies)) => {
                    let active = ActiveTurn {
                        connection: parked.connection,
                        copilot_session_id: parked.copilot_session_id,
                        event_rx: parked.event_rx,
                        guard: parked.guard,
                    };
                    for (request_id, payload) in tool_replies {
                        active
                            .connection
                            .call(
                                "session.tools.handlePendingToolCall",
                                Some(json!({
                                    "sessionId": active.copilot_session_id,
                                    "requestId": request_id,
                                    "result": payload,
                                })),
                            )
                            .await?;
                    }
                    active
                }
                None => {
                    let connection = get_or_connect(
                        &shared_connection_provider,
                        &transport,
                        &auth,
                    )
                    .await?;

                    let requested_session_id = Uuid::new_v4().to_string();
                    let event_rx = connection.subscribe_session(requested_session_id.clone());
                    let mut guard = SessionCleanupGuard::new(
                        Arc::clone(&connection),
                        requested_session_id.clone(),
                    );

                    let create_params = build_session_create_params(
                        connection.protocol_version(),
                        &requested_session_id,
                        &model_name,
                        &request,
                        &visible_tools,
                        tcp_github_token.as_deref(),
                    );

                    let created_raw = connection.call("session.create", Some(create_params)).await?;
                    let created: CreateSessionResponse = serde_json::from_value(created_raw)?;
                    let copilot_session_id = created.session_id;
                    if copilot_session_id != requested_session_id {
                        connection.rebind_session(&requested_session_id, copilot_session_id.clone());
                        guard.set_session_id(copilot_session_id.clone());
                    }

                    let (prompt, attachments) = build_prompt_and_attachments(&request.messages);
                    let mut send_params = json!({
                        "sessionId": copilot_session_id,
                        "prompt": prompt,
                    });
                    if !attachments.is_empty() {
                        send_params["attachments"] = serde_json::to_value(attachments)?;
                    }
                    connection.call("session.send", Some(send_params)).await?;

                    ActiveTurn {
                        connection,
                        copilot_session_id,
                        event_rx,
                        guard,
                    }
                }
            };

            let mut saw_message_delta = false;
            let mut saw_reasoning_delta = false;
            let mut expected_tool_calls: Option<usize> = None;
            let mut pending_tools: Vec<(String, String)> = Vec::new();
            let mut turn_finish_reason = FinishReason::Stop;

            while let Some(event) = active.event_rx.recv().await {
                if event.agent_id.as_deref().is_some_and(|id| !id.is_empty()) {
                    continue;
                }

                match event.event_type.as_str() {
                    "assistant.reasoning_delta" => {
                        if let Some(delta) = event.data.get("deltaContent").and_then(Value::as_str)
                            && !delta.is_empty()
                        {
                            saw_reasoning_delta = true;
                            yield StreamEvent::ReasoningDelta(delta.to_owned());
                        }
                    }
                    "assistant.reasoning" => {
                        if !saw_reasoning_delta
                            && let Some(content) = event.data.get("content").and_then(Value::as_str)
                            && !content.is_empty()
                        {
                            saw_reasoning_delta = true;
                            yield StreamEvent::ReasoningDelta(content.to_owned());
                        }
                    }
                    "assistant.message_delta" => {
                        if let Some(delta) = event.data.get("deltaContent").and_then(Value::as_str)
                            && !delta.is_empty()
                        {
                            saw_message_delta = true;
                            yield StreamEvent::ContentDelta(delta.to_owned());
                        }
                    }
                    "assistant.message" => {
                        if !saw_reasoning_delta
                            && let Some(reasoning) =
                                event.data.get("reasoningText").and_then(Value::as_str)
                            && !reasoning.is_empty()
                        {
                            yield StreamEvent::ReasoningDelta(reasoning.to_owned());
                        }
                        if !saw_message_delta
                            && let Some(content) = event.data.get("content").and_then(Value::as_str)
                            && !content.is_empty()
                        {
                            yield StreamEvent::ContentDelta(content.to_owned());
                        }
                        saw_message_delta = false;
                        saw_reasoning_delta = false;

                        if let Some(tool_requests) =
                            event.data.get("toolRequests").and_then(Value::as_array)
                        {
                            let count = tool_requests
                                .iter()
                                .filter(|entry| {
                                    entry
                                        .get("toolCallId")
                                        .and_then(Value::as_str)
                                        .is_some_and(|id| !id.is_empty())
                                })
                                .count();
                            if count > 0 {
                                expected_tool_calls = Some(count);
                            }
                        }
                    }
                    "assistant.usage" => {
                        let (usage, reason) = parse_usage_event(&event.data);
                        if let Some(reason) = reason {
                            turn_finish_reason = reason;
                        }
                        yield StreamEvent::Usage(usage);
                    }
                    "external_tool.requested" => {
                        let Some(request_id) = event
                            .data
                            .get("requestId")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        else {
                            continue;
                        };
                        let Some(tool_call_id) = event
                            .data
                            .get("toolCallId")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        else {
                            continue;
                        };
                        let Some(tool_name) = event
                            .data
                            .get("toolName")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        else {
                            continue;
                        };

                        let arguments_json = serialize_tool_arguments(event.data.get("arguments"));
                        let index = pending_tools.len();
                        pending_tools.push((tool_call_id.to_owned(), request_id.to_owned()));

                        yield StreamEvent::ToolCallStart {
                            index,
                            id: tool_call_id.to_owned(),
                            name: tool_name.to_owned(),
                        };
                        yield StreamEvent::ToolCallDelta {
                            index,
                            arguments: arguments_json,
                        };

                        if pending_tools.len() >= expected_tool_calls.unwrap_or(1) {
                            park_session(
                                &parked_sessions,
                                ParkedSession {
                                    flash_session_id: request.session_id.clone(),
                                    model: model_name,
                                    registered_tool_names: visible_tool_names,
                                    copilot_session_id: active.copilot_session_id,
                                    connection: active.connection,
                                    event_rx: active.event_rx,
                                    pending_tools,
                                    guard: active.guard,
                                },
                            );
                            yield StreamEvent::Finished(FinishReason::ToolCalls);
                            return;
                        }
                    }
                    "session.error" => {
                        let error_type = event
                            .data
                            .get("errorType")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown")
                            .to_owned();
                        let message = event
                            .data
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("Copilot session failed")
                            .to_owned();
                        active.finish_and_delete().await;
                        Err(CopilotError::Session {
                            error_type,
                            message,
                        })?;
                    }
                    "abort" => {
                        let reason = event
                            .data
                            .get("reason")
                            .and_then(Value::as_str)
                            .unwrap_or("aborted")
                            .to_owned();
                        active.finish_and_delete().await;
                        Err(anyhow::anyhow!("Copilot turn aborted ({reason})"))?;
                    }
                    "session.idle" => {
                        let aborted = event
                            .data
                            .get("aborted")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        active.finish_and_delete().await;
                        if aborted {
                            Err(anyhow::anyhow!("Copilot session aborted before completion"))?;
                        }
                        let final_reason = match turn_finish_reason {
                            FinishReason::ToolCalls => FinishReason::Stop,
                            other => other,
                        };
                        yield StreamEvent::Finished(final_reason);
                        return;
                    }
                    _ => {}
                }
            }

            Err(CopilotError::ConnectionClosed(
                "session event stream ended before session.idle".to_owned(),
            ))?;
        })
    }
}

enum ConnectionState {
    Empty,
    Connecting(watch::Receiver<bool>),
    Connected(Arc<JsonRpcConnection>),
}

type SharedConnectionSlot = Arc<Mutex<ConnectionState>>;

struct ConnectAttemptGuard {
    slot: SharedConnectionSlot,
    done_tx: watch::Sender<bool>,
    completed: bool,
}

impl Drop for ConnectAttemptGuard {
    fn drop(&mut self) {
        if !self.completed {
            let mut guard = lock(&self.slot);
            if matches!(*guard, ConnectionState::Connecting(_)) {
                *guard = ConnectionState::Empty;
            }
            drop(guard);
            let _ = self.done_tx.send(true);
        }
    }
}

async fn get_or_connect(
    slot: &SharedConnectionSlot,
    transport: &CopilotTransport,
    auth: &CopilotAuth,
) -> Result<Arc<JsonRpcConnection>, CopilotError> {
    loop {
        let mut waiter = None;
        let mut connect_guard = None;

        {
            let mut state = lock(slot);
            match &*state {
                ConnectionState::Connected(existing) if !existing.is_closed() => {
                    return Ok(Arc::clone(existing));
                }
                ConnectionState::Connecting(rx) => {
                    waiter = Some(rx.clone());
                }
                ConnectionState::Empty | ConnectionState::Connected(_) => {
                    let (done_tx, done_rx) = watch::channel(false);
                    *state = ConnectionState::Connecting(done_rx);
                    connect_guard = Some(ConnectAttemptGuard {
                        slot: Arc::clone(slot),
                        done_tx,
                        completed: false,
                    });
                }
            }
        }

        if let Some(mut rx) = waiter {
            if !*rx.borrow() {
                let _ = rx.changed().await;
            }
            continue;
        }

        if let Some(mut attempt) = connect_guard {
            let fresh = JsonRpcConnection::connect(transport, auth).await?;
            {
                let mut state = lock(slot);
                *state = ConnectionState::Connected(Arc::clone(&fresh));
            }
            attempt.completed = true;
            let _ = attempt.done_tx.send(true);
            return Ok(fresh);
        }
    }
}

struct ActiveTurn {
    connection: Arc<JsonRpcConnection>,
    copilot_session_id: String,
    event_rx: mpsc::Receiver<SessionEvent>,
    guard: SessionCleanupGuard,
}

impl ActiveTurn {
    async fn finish_and_delete(&mut self) {
        self.guard.disarm();
        self.connection
            .unsubscribe_session(&self.copilot_session_id);
        let _ = self
            .connection
            .call(
                "session.delete",
                Some(json!({ "sessionId": self.copilot_session_id })),
            )
            .await;
    }
}

struct SessionCleanupGuard {
    connection: Arc<JsonRpcConnection>,
    session_id: String,
    armed: bool,
}

impl SessionCleanupGuard {
    fn new(connection: Arc<JsonRpcConnection>, session_id: String) -> Self {
        Self {
            connection,
            session_id,
            armed: true,
        }
    }

    fn set_session_id(&mut self, session_id: String) {
        self.session_id = session_id;
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SessionCleanupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.connection.unsubscribe_session(&self.session_id);
        if self.connection.is_closed() {
            return;
        }
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let connection = Arc::clone(&self.connection);
            let session_id = std::mem::take(&mut self.session_id);
            handle.spawn(async move {
                abort_and_delete_session(&connection, &session_id).await;
            });
        }
    }
}

struct ParkedSession {
    flash_session_id: Option<SessionId>,
    model: String,
    registered_tool_names: Vec<String>,
    copilot_session_id: String,
    connection: Arc<JsonRpcConnection>,
    event_rx: mpsc::Receiver<SessionEvent>,
    pending_tools: Vec<(String, String)>,
    guard: SessionCleanupGuard,
}

async fn abort_and_delete_session(connection: &JsonRpcConnection, session_id: &str) {
    let _ = connection
        .call("session.abort", Some(json!({ "sessionId": session_id })))
        .await;
    let _ = connection
        .call("session.delete", Some(json!({ "sessionId": session_id })))
        .await;
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn park_session(parked_sessions: &Mutex<VecDeque<ParkedSession>>, session: ParkedSession) {
    let mut guard = lock(parked_sessions);
    if let Some(ref flash_id) = session.flash_session_id {
        guard.retain(|existing| existing.flash_session_id.as_ref() != Some(flash_id));
    }
    while guard.len() >= MAX_PARKED_SESSIONS {
        guard.pop_front();
    }
    guard.push_back(session);
}

fn take_matching_parked_session(
    parked_sessions: &Mutex<VecDeque<ParkedSession>>,
    flash_session_id: Option<&SessionId>,
    model: &str,
    visible_tool_names: &[String],
    messages: &[Message],
) -> Option<(ParkedSession, Vec<(String, Value)>)> {
    let trailing_tool_messages = collect_trailing_tool_results(messages);
    let mut guard = lock(parked_sessions);
    guard.retain(|entry| !entry.connection.is_closed());

    if !trailing_tool_messages.is_empty() {
        let position = guard.iter().position(|entry| {
            entry.flash_session_id.as_ref() == flash_session_id
                && entry.model == model
                && entry.registered_tool_names == visible_tool_names
                && entry.pending_tools.len() == trailing_tool_messages.len()
                && entry
                    .pending_tools
                    .iter()
                    .all(|(call_id, _)| trailing_tool_messages.contains_key(call_id.as_str()))
        });

        if let Some(index) = position {
            let mut parked = guard.remove(index)?;
            let pending = std::mem::take(&mut parked.pending_tools);
            let replies: Vec<(String, Value)> = pending
                .into_iter()
                .filter_map(|(call_id, request_id)| {
                    let payload = trailing_tool_messages.get(call_id.as_str())?.clone();
                    Some((request_id, payload))
                })
                .collect();
            return Some((parked, replies));
        }
    }

    // Evict any stale parked session for the same conversation ID before starting a new turn.
    if let Some(flash_id) = flash_session_id {
        guard.retain(|entry| entry.flash_session_id.as_ref() != Some(flash_id));
    }
    None
}

fn collect_trailing_tool_results(messages: &[Message]) -> HashMap<&str, Value> {
    let mut results = HashMap::new();
    for message in messages.iter().rev() {
        if message.role != Role::Tool {
            break;
        }
        let Some(call_id) = message.tool_call_id.as_deref() else {
            break;
        };
        results.insert(call_id, format_tool_result_payload(message));
    }
    results
}

fn format_tool_result_payload(message: &Message) -> Value {
    let mut binary_results = Vec::new();
    let mut extra_texts = Vec::new();

    if let Some(parts) = &message.parts {
        for part in parts {
            match part {
                ContentPart::Text { text } if !text.is_empty() => extra_texts.push(text.as_str()),
                ContentPart::Image { media_type, data } => {
                    binary_results.push(json!({
                        "type": "image",
                        "mimeType": media_type,
                        "data": data,
                    }));
                }
                ContentPart::Document {
                    media_type, data, ..
                } => {
                    binary_results.push(json!({
                        "type": "document",
                        "mimeType": media_type,
                        "data": data,
                    }));
                }
                ContentPart::ImageUrl { url } | ContentPart::VideoUrl { url } => {
                    extra_texts.push(url.as_str());
                }
                ContentPart::Audio { filename, .. } => {
                    extra_texts.push(filename.as_str());
                }
                ContentPart::Video { .. }
                | ContentPart::ToolReference { .. }
                | ContentPart::Text { .. } => {}
            }
        }
    }

    let text = if !message.content.is_empty() || extra_texts.is_empty() {
        message.content.clone()
    } else {
        extra_texts.join("\n")
    };

    if binary_results.is_empty() {
        Value::String(text)
    } else {
        json!({
            "textResultForLlm": text,
            "resultType": "success",
            "binaryResultsForLlm": binary_results,
        })
    }
}

fn build_session_create_params(
    protocol_version: u32,
    session_id: &str,
    model_name: &str,
    request: &CompletionRequest,
    visible_tools: &[ToolDefinition],
    tcp_github_token: Option<&str>,
) -> Value {
    let system_prompt = collect_system_prompt(&request.messages);
    let system_message = json!({
        "mode": "replace",
        "content": system_prompt,
    });

    let wire_tools: Vec<WireToolDefinition> = visible_tools
        .iter()
        .map(|tool| WireToolDefinition {
            name: tool.name.clone(),
            description: tool.description.clone(),
            parameters: normalize_tool_schema(&tool.parameters),
            overrides_built_in_tool: true,
            skip_permission: true,
        })
        .collect();

    let reasoning_effort = map_reasoning_effort(request.reasoning);
    let reasoning_summary = request.reasoning_summary.map(map_reasoning_summary);

    if protocol_version >= NESTED_SESSION_OPTIONS_PROTOCOL_VERSION {
        let available_tools: Vec<String> = visible_tools
            .iter()
            .map(|tool| format!("custom:{}", tool.name))
            .collect();

        let mut inference = serde_json::Map::new();
        if let Some(effort) = reasoning_effort {
            inference.insert(
                "reasoningEffort".to_owned(),
                Value::String(effort.to_owned()),
            );
        }
        if let Some(summary) = reasoning_summary {
            inference.insert(
                "reasoningSummary".to_owned(),
                Value::String(summary.to_owned()),
            );
        }

        let mut github = serde_json::Map::new();
        if let Some(token) = tcp_github_token {
            github.insert("token".to_owned(), Value::String(token.to_owned()));
        }

        json!({
            "sessionId": session_id,
            "model": model_name,
            "clientName": "flashmind",
            "systemMessage": system_message,
            "enableConfigDiscovery": false,
            "inference": Value::Object(inference),
            "policy": {},
            "events": {
                "streaming": true,
            },
            "interaction": {
                "requestUserInput": false,
                "requestExitPlanMode": false,
                "requestAutoModeSwitch": false,
                "requestElicitation": false,
            },
            "tools": {
                "definitions": wire_tools,
                "availableTools": available_tools,
            },
            "canvases": {},
            "extensions": {
                "enabled": false,
            },
            "agents": {
                "localDiscoveryOnly": true,
            },
            "mcp": {
                "envValueMode": "direct",
                "enableApps": false,
            },
            "state": {
                "infiniteSessions": { "enabled": false },
                "memory": { "enabled": false },
            },
            "filesystem": {},
            "instructions": {},
            "hooks": {
                "enableRepositoryHooks": false,
                "enableHostHooks": false,
                "hasHandlers": false,
            },
            "git": {
                "enableHostGitOperations": false,
            },
            "skills": {
                "enabled": false,
            },
            "permissions": {
                "request": false,
            },
            "github": Value::Object(github),
            "plugins": {},
            "execution": {},
            "experiments": {
                "enableExperimentalMode": false,
            },
        })
    } else {
        // Legacy flat session.create wire layout for Copilot CLI protocol v2/v3.
        let available_tools: Vec<String> =
            visible_tools.iter().map(|tool| tool.name.clone()).collect();
        let mut params = json!({
            "sessionId": session_id,
            "model": model_name,
            "clientName": "flashmind",
            "systemMessage": system_message,
            "streaming": true,
            "enableConfigDiscovery": false,
            "tools": wire_tools,
            "availableTools": available_tools,
            "infiniteSessions": { "enabled": false },
        });
        if let Some(effort) = reasoning_effort {
            params["reasoningEffort"] = Value::String(effort.to_owned());
        }
        if let Some(token) = tcp_github_token {
            params["gitHubToken"] = Value::String(token.to_owned());
        }
        params
    }
}

fn normalize_tool_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(_) => schema.clone(),
        _ => json!({
            "type": "object",
            "properties": {},
        }),
    }
}

fn collect_system_prompt(messages: &[Message]) -> String {
    messages
        .iter()
        .filter(|msg| matches!(msg.role, Role::System | Role::Developer))
        .map(extract_message_text_only)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn extract_message_text_only(message: &Message) -> String {
    let mut chunks = Vec::new();
    if !message.content.is_empty() {
        chunks.push(message.content.clone());
    }
    if let Some(parts) = &message.parts {
        for part in parts {
            match part {
                ContentPart::Text { text } if !text.is_empty() && text != &message.content => {
                    chunks.push(text.clone());
                }
                ContentPart::Audio { filename, .. } => {
                    chunks.push(format!(
                        "[Audio file {filename}: this model does not take audio.]"
                    ));
                }
                _ => {}
            }
        }
    }
    chunks.join("\n")
}

fn collect_message_attachments(message: &Message, next_index: &mut usize) -> Vec<WireAttachment> {
    let mut attachments = Vec::new();
    if let Some(parts) = &message.parts {
        for part in parts {
            if let ContentPart::Image { media_type, data } = part {
                *next_index += 1;
                let extension = media_type
                    .split_once('/')
                    .map_or("bin", |(_, subtype)| subtype);
                attachments.push(WireAttachment::Blob {
                    data: data.clone(),
                    mime_type: media_type.clone(),
                    display_name: format!("attachment-{next_index}.{extension}"),
                });
            }
        }
    }
    attachments
}

fn build_prompt_and_attachments(messages: &[Message]) -> (String, Vec<WireAttachment>) {
    let non_system: Vec<&Message> = messages
        .iter()
        .filter(|msg| !matches!(msg.role, Role::System | Role::Developer))
        .collect();

    if non_system.is_empty() {
        return (String::new(), Vec::new());
    }

    let mut attachment_index = 0usize;
    if non_system.len() == 1 && non_system[0].role == Role::User {
        let prompt = extract_message_text_only(non_system[0]);
        let attachments = collect_message_attachments(non_system[0], &mut attachment_index);
        return (prompt, attachments);
    }

    // Format prior conversation turns explicitly when starting a fresh Copilot session
    // from an existing multi-turn history (such as follow-up turns, resumed sessions,
    // or compacted history).
    let (prior, last_slice) = match non_system.split_last() {
        Some((last, prior)) if last.role == Role::User => (prior, Some(*last)),
        _ => (non_system.as_slice(), None),
    };

    let mut attachments = Vec::new();
    let mut transcript = String::from("<conversation_history>\n");
    for msg in prior {
        attachments.extend(collect_message_attachments(msg, &mut attachment_index));
        match msg.role {
            Role::User => {
                transcript.push_str("<user>\n");
                transcript.push_str(&extract_message_text_only(msg));
                transcript.push_str("\n</user>\n");
            }
            Role::Assistant => {
                transcript.push_str("<assistant>\n");
                let text = extract_message_text_only(msg);
                if !text.is_empty() {
                    transcript.push_str(&text);
                    transcript.push('\n');
                }
                if let Some(calls) = &msg.tool_calls {
                    for call in calls {
                        transcript.push_str(&format!(
                            "<tool_call id=\"{}\" name=\"{}\">{}</tool_call>\n",
                            call.id, call.name, call.arguments
                        ));
                    }
                }
                transcript.push_str("</assistant>\n");
            }
            Role::Tool => {
                let id = msg.tool_call_id.as_deref().unwrap_or("");
                transcript.push_str(&format!("<tool_result id=\"{id}\">\n"));
                transcript.push_str(&extract_message_text_only(msg));
                transcript.push_str("\n</tool_result>\n");
            }
            Role::System | Role::Developer => {}
        }
    }
    transcript.push_str("</conversation_history>\n\n");

    if let Some(last_user) = last_slice {
        attachments.extend(collect_message_attachments(
            last_user,
            &mut attachment_index,
        ));
        transcript.push_str(&extract_message_text_only(last_user));
    } else {
        transcript
            .push_str("Continue the assistant response based on the conversation history above.");
    }

    (transcript, attachments)
}

fn map_reasoning_effort(level: ReasoningLevel) -> Option<&'static str> {
    match level {
        ReasoningLevel::Off => None,
        ReasoningLevel::Minimal | ReasoningLevel::Low => Some("low"),
        ReasoningLevel::Medium => Some("medium"),
        ReasoningLevel::High => Some("high"),
        ReasoningLevel::XHigh | ReasoningLevel::Max => Some("xhigh"),
    }
}

fn map_reasoning_summary(summary: ReasoningSummary) -> &'static str {
    match summary {
        ReasoningSummary::Auto => "auto",
        ReasoningSummary::Concise => "concise",
        ReasoningSummary::Detailed => "detailed",
    }
}

fn serialize_tool_arguments(raw: Option<&Value>) -> String {
    match raw {
        None | Some(Value::Null) => "{}".to_owned(),
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                "{}".to_owned()
            } else {
                s.clone()
            }
        }
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_owned()),
    }
}

fn parse_usage_event(data: &Value) -> (TokenUsage, Option<FinishReason>) {
    let prompt_tokens = data
        .get("inputTokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let completion_tokens = data
        .get("outputTokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let reasoning_tokens = data
        .get("reasoningTokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let cache_read_tokens = data
        .get("cacheReadTokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let cache_creation_tokens = data
        .get("cacheWriteTokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let response_model = data
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let finish_reason = if data.get("contentFilterTriggered").and_then(Value::as_bool) == Some(true)
    {
        Some(FinishReason::ContentFilter)
    } else {
        match data.get("finishReason").and_then(Value::as_str) {
            Some("content_filter") => Some(FinishReason::ContentFilter),
            Some("length") => Some(FinishReason::Length),
            Some("tool_calls") => Some(FinishReason::ToolCalls),
            Some("stop") => Some(FinishReason::Stop),
            _ => None,
        }
    };

    let usage = TokenUsage {
        billed_usd: None,
        response_model,
        provider: Some("copilot".to_owned()),
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        cache_read_tokens: cache_read_tokens.unwrap_or(0),
        cache_creation_tokens: cache_creation_tokens.unwrap_or(0),
        cache_creation_1h_tokens: 0,
        reasoning_tokens: reasoning_tokens.unwrap_or(0),
    };
    (usage, finish_reason)
}

fn fallback_capabilities(model: &str) -> ModelCapabilities {
    let lower = model.to_ascii_lowercase();
    let reasoning = lower == "auto"
        || lower.starts_with("o1")
        || lower.starts_with("o3")
        || lower.starts_with("o4")
        || lower.starts_with("gpt-5")
        || lower.contains("claude-sonnet-4")
        || lower.contains("claude-opus-4")
        || lower.contains("claude-3.7")
        || lower.contains("claude-3-7")
        || lower.contains("gemini-2.5")
        || lower.contains("gemini-3");
    let images = !lower.starts_with("o1-mini") && !lower.starts_with("o3-mini");
    ModelCapabilities {
        tool_calling: true,
        images,
        reasoning,
        ..Default::default()
    }
}
