//! Public configuration, error types, and JSON-RPC wire payloads for GitHub Copilot.

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;

use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Minimum Copilot JSON-RPC protocol version supported by this provider.
pub(crate) const MIN_PROTOCOL_VERSION: u32 = 2;

/// Latest Copilot JSON-RPC protocol version supported by this provider.
pub(crate) const MAX_PROTOCOL_VERSION: u32 = 4;

/// Protocol version that introduced nested `session.create` option groups.
pub(crate) const NESTED_SESSION_OPTIONS_PROTOCOL_VERSION: u32 = 4;

/// Standard JSON-RPC 2.0 `Method not found` error code.
pub(crate) const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;

/// Environment variable passed to `--auth-token-env` for spawned CLI runtimes.
pub(crate) const SDK_AUTH_TOKEN_ENV: &str = "COPILOT_SDK_AUTH_TOKEN";

/// How [`CopilotProvider`](super::CopilotProvider) connects to the official Copilot runtime.
#[derive(Debug, Clone)]
pub enum CopilotTransport {
    /// Spawn `copilot --server --stdio --no-auto-update` as a child process.
    SpawnedStdio {
        /// Executable name or path (`"copilot"` by default).
        program: PathBuf,
        /// Optional arguments placed before `--server --stdio --no-auto-update`
        /// (for example a script path when `program` is an interpreter in tests).
        prefix_args: Vec<OsString>,
    },
    /// Connect to an external `copilot-runtime --server` or `copilot --server --port` TCP endpoint.
    Tcp {
        /// Server hostname or IP address.
        host: String,
        /// Server TCP port.
        port: u16,
    },
}

impl Default for CopilotTransport {
    fn default() -> Self {
        Self::SpawnedStdio {
            program: PathBuf::from("copilot"),
            prefix_args: Vec::new(),
        }
    }
}

/// Authentication mode for the Copilot CLI or external runtime server.
#[derive(Clone, Default)]
pub enum CopilotAuth {
    /// Use the signed-in Copilot CLI account (`copilot login`) or ambient CLI credentials.
    #[default]
    LoggedInUser,
    /// Authenticate with an explicit GitHub token (`gho_`, `ghu_`, or `github_pat_`).
    GitHubToken(SecretString),
    /// Authenticate to an external TCP runtime listener with a connection token.
    ConnectionToken(SecretString),
}

impl fmt::Debug for CopilotAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LoggedInUser => f.write_str("LoggedInUser"),
            Self::GitHubToken(_) => f.write_str("GitHubToken([redacted])"),
            Self::ConnectionToken(_) => f.write_str("ConnectionToken([redacted])"),
        }
    }
}

/// Errors produced by [`CopilotProvider`](super::CopilotProvider) configuration and RPC transport.
#[derive(Debug, thiserror::Error)]
pub enum CopilotError {
    /// Authentication token is empty or malformed.
    #[error("invalid GitHub Copilot authentication: {0}")]
    InvalidAuth(String),

    /// Token prefix is unsupported by GitHub Copilot (such as classic `ghp_` PATs).
    #[error("unsupported GitHub token for Copilot: {0}")]
    UnsupportedToken(&'static str),

    /// Configured runtime server URL does not map to a TCP JSON-RPC endpoint.
    #[error("invalid Copilot runtime server URL '{url}': {reason}")]
    InvalidServerUrl {
        /// Original URL string.
        url: String,
        /// Validation failure reason.
        reason: &'static str,
    },

    /// Failed to spawn the `copilot` CLI binary.
    #[error("failed to start Copilot CLI '{program}': {source}")]
    Spawn {
        /// Executable name or path.
        program: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// The interactive login command exited unsuccessfully.
    #[error("Copilot CLI login failed ({0})")]
    LoginFailed(std::process::ExitStatus),

    /// The runtime did not return an authentication status before the deadline.
    #[error("timed out checking Copilot CLI authentication status")]
    AuthStatusTimeout,

    /// Failed to connect to a TCP Copilot runtime server.
    #[error("failed to connect to Copilot runtime at {host}:{port}: {source}")]
    TcpConnect {
        /// Target host.
        host: String,
        /// Target port.
        port: u16,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// Negotiated Copilot server protocol version is outside the supported range.
    #[error(
        "unsupported Copilot runtime protocol version {server} (supported: {min}..={max}); update the Copilot CLI"
    )]
    UnsupportedProtocolVersion {
        /// Version reported by the server.
        server: u32,
        /// Minimum supported protocol version.
        min: u32,
        /// Maximum supported protocol version.
        max: u32,
    },

    /// JSON-RPC framing or serialization failure.
    #[error("Copilot JSON-RPC framing error: {0}")]
    Protocol(String),

    /// JSON-RPC error returned by the Copilot runtime.
    #[error("Copilot RPC error ({code}): {message}")]
    Rpc {
        /// JSON-RPC numeric error code.
        code: i64,
        /// Error message returned by the server.
        message: String,
    },

    /// Session error emitted on `session.event` (`session.error`).
    #[error("Copilot session error ({error_type}): {message}")]
    Session {
        /// Error category reported by the runtime.
        error_type: String,
        /// Human-readable error message.
        message: String,
    },

    /// Transport closed before the request or turn completed.
    #[error("Copilot runtime connection closed: {0}")]
    ConnectionClosed(String),
}

pub(crate) fn validate_github_token(raw: &str) -> Result<SecretString, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::InvalidAuth(
            "token must not be empty".to_owned(),
        ));
    }
    if trimmed.starts_with("ghp_") {
        return Err(CopilotError::UnsupportedToken(
            "classic personal access tokens (ghp_) are not supported; sign in with `copilot login` or use a fine-grained github_pat_, gho_, or ghu_ token",
        ));
    }
    if trimmed.starts_with("ghs_") {
        return Err(CopilotError::UnsupportedToken(
            "GitHub App installation tokens (ghs_) are not supported; use a user-to-server ghu_ token",
        ));
    }
    Ok(SecretString::from(trimmed.to_owned()))
}

pub(crate) fn is_github_user_token_prefix(token: &str) -> bool {
    let trimmed = token.trim();
    trimmed.starts_with("gho_") || trimmed.starts_with("ghu_") || trimmed.starts_with("github_pat_")
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsonRpcRequest<'a> {
    pub jsonrpc: &'static str,
    pub id: u64,
    pub method: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct JsonRpcErrorReply {
    pub jsonrpc: &'static str,
    pub id: Value,
    pub error: JsonRpcWireError,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct JsonRpcWireError {
    pub code: i64,
    pub message: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct JsonRpcEnvelope {
    #[serde(default)]
    pub id: Option<Value>,
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub params: Option<Value>,
    #[serde(default)]
    pub result: Option<Value>,
    #[serde(default)]
    pub error: Option<JsonRpcWireError>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ConnectRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token: Option<&'a str>,
    pub client_info: ClientInfoWire<'a>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ClientInfoWire<'a> {
    pub name: &'a str,
    pub version: &'a str,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct HandshakeResult {
    #[serde(default)]
    pub protocol_version: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ModelsListResult {
    #[serde(default)]
    pub models: Vec<WireModel>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WireModel {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub capabilities: Option<WireModelCapabilities>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WireModelCapabilities {
    #[serde(default)]
    pub supports: Option<WireModelSupports>,
    #[serde(default)]
    pub limits: Option<WireModelLimits>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WireModelSupports {
    #[serde(default)]
    pub vision: Option<bool>,
    #[serde(default)]
    pub tool_calls: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WireModelLimits {
    #[serde(default)]
    pub max_context_window_tokens: Option<u64>,
    #[serde(default)]
    pub max_prompt_tokens: Option<u64>,
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WireToolDefinition {
    pub name: String,
    pub description: String,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub parameters: Value,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub overrides_built_in_tool: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub skip_permission: bool,
}

#[derive(Debug, Serialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub(crate) enum WireAttachment {
    Blob {
        data: String,
        mime_type: String,
        display_name: String,
    },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CreateSessionResponse {
    pub session_id: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SessionEventNotification {
    pub session_id: String,
    pub event: SessionEvent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SessionEvent {
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(rename = "type")]
    pub event_type: String,
    #[serde(default)]
    pub data: Value,
}
