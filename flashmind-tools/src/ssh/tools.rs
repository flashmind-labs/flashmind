//! SSH `Tool` trait implementations.
//!
//! Five tools: [`SshOpenTool`] opens a persistent session, [`SshCloseTool`]
//! tears it down, [`SshExecTool`] for remote command execution,
//! [`SshUploadTool`] for uploading local files, and [`SshDownloadTool`] for
//! downloading remote files.  Exec/upload/download accept an optional
//! `session_id` to reuse an open connection; without one they connect fresh.

use std::sync::Arc;

use async_trait::async_trait;
use russh::ChannelMsg;
use serde::Deserialize;
use serde_json::{Value, json};
use tracing::debug;
use uuid::Uuid;

use flashmind_types::Tool;
use flashmind_types::tool::{ToolContext, ToolResult};

use super::{SshProfile, SshSessionManager, connect};
use crate::file_ops::{expand_tilde, resolve_path, resolve_shareable};
use crate::protected::ProtectedPaths;
use crate::utils::truncate_utf8;

/// Maximum output length before truncation (chars).
const MAX_OUTPUT_CHARS: usize = 50_000;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Look up a profile by name from the shared list.
fn find_profile<'a>(profiles: &'a [SshProfile], name: &str) -> anyhow::Result<&'a SshProfile> {
    profiles.iter().find(|p| p.name == name).ok_or_else(|| {
        let known: Vec<&str> = profiles.iter().map(|p| p.name.as_str()).collect();
        anyhow::anyhow!(
            "Unknown SSH profile '{name}'. Available profiles: {}",
            known.join(", ")
        )
    })
}

/// Truncate a string to `MAX_OUTPUT_CHARS`, appending a notice if truncated.
fn truncate(s: &str) -> String {
    if s.len() <= MAX_OUTPUT_CHARS {
        s.to_string()
    } else {
        let mut out = truncate_utf8(s, MAX_OUTPUT_CHARS).to_string();
        out.push_str("\n\n[output truncated]");
        out
    }
}

/// Resolve a connection handle: reuse a session if `session_id` is provided,
/// otherwise connect fresh.
async fn resolve_handle(
    session_id: &Option<String>,
    sessions: &SshSessionManager,
    profile: &SshProfile,
) -> anyhow::Result<Arc<russh::client::Handle<super::SshHandler>>> {
    match session_id {
        Some(id) => sessions.get_for_profile(id, &profile.name),
        None => Ok(Arc::new(connect(profile).await?)),
    }
}

// ---------------------------------------------------------------------------
// ssh_open
// ---------------------------------------------------------------------------

/// Open a persistent SSH session.
///
/// Connects to the named profile and stores the handle in the shared session
/// manager.  Returns a session ID that can be passed to other SSH tools.
pub struct SshOpenTool {
    /// Available SSH connection profiles.
    pub profiles: Arc<Vec<SshProfile>>,
    /// Shared session store.
    pub sessions: SshSessionManager,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenArgs {
    profile: String,
}

#[async_trait]
impl Tool for SshOpenTool {
    fn name(&self) -> &str {
        "ssh_open"
    }

    fn description(&self) -> &str {
        "Open a persistent SSH session to a remote host. \
         Returns a session_id that can be passed to ssh_exec, ssh_upload, \
         and ssh_download to reuse the connection."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "profile": {
                    "type": "string",
                    "description": "Name of the SSH profile to connect to"
                }
            },
            "required": ["profile"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
        }

        let args: OpenArgs = ctx.parse_args(self.name())?;
        let profile = find_profile(&self.profiles, &args.profile)?;

        debug!(profile = %args.profile, "ssh_open");

        let handle = connect(profile).await?;
        let id = Uuid::new_v4().to_string();
        self.sessions
            .insert_with_profile(id.clone(), Some(profile.name.clone()), handle);

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Session opened: {id}"),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let profile = args.get("profile").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Opening SSH session to {profile}")
    }
}

// ---------------------------------------------------------------------------
// ssh_close
// ---------------------------------------------------------------------------

/// Close a persistent SSH session.
pub struct SshCloseTool {
    /// Shared session store.
    pub sessions: SshSessionManager,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CloseArgs {
    session_id: String,
}

#[async_trait]
impl Tool for SshCloseTool {
    fn name(&self) -> &str {
        "ssh_close"
    }

    fn description(&self) -> &str {
        "Close a persistent SSH session opened with ssh_open."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "The session ID returned by ssh_open"
                }
            },
            "required": ["session_id"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: CloseArgs = ctx.parse_args(self.name())?;

        debug!(session_id = %args.session_id, "ssh_close");

        if self.sessions.remove(&args.session_id) {
            Ok(ToolResult::success(
                ctx.tool_call_id,
                format!("Session {} closed.", args.session_id),
            ))
        } else {
            Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("No session found with ID '{}'.", args.session_id),
            ))
        }
    }

    fn humanize(&self, args: &Value) -> String {
        let id = args
            .get("session_id")
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        format!("Closing SSH session {id}")
    }
}

// ---------------------------------------------------------------------------
// ssh_exec
// ---------------------------------------------------------------------------

/// Execute a command on a remote host via SSH.
///
/// When `session_id` is provided, reuses an existing persistent connection.
/// Otherwise connects fresh (backwards compatible).
pub struct SshExecTool {
    /// Available SSH connection profiles.
    pub profiles: Arc<Vec<SshProfile>>,
    /// When `true` only a short list of inspection commands may run.
    pub readonly: bool,
    /// Shared session store.
    pub sessions: SshSessionManager,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecArgs {
    profile: String,
    command: String,
    session_id: Option<String>,
}

#[async_trait]
impl Tool for SshExecTool {
    fn name(&self) -> &str {
        "ssh_exec"
    }

    fn description(&self) -> &str {
        if self.readonly {
            "Execute a read-only command on a remote host via SSH. \
             Only inspection commands such as ls, cat, grep, find, ps, df, \
             journalctl and systemctl status may run, one per call or joined \
             with `|`. Redirections, variables and unquoted globs are refused. \
             Pass session_id from ssh_open to reuse a persistent connection."
        } else {
            "Execute a command on a remote host via SSH. \
             Returns stdout, stderr, and the exit status. \
             Pass session_id from ssh_open to reuse a persistent connection."
        }
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "profile": {
                    "type": "string",
                    "description": "Name of the SSH profile to connect to"
                },
                "command": {
                    "type": "string",
                    "description": "Shell command to execute on the remote host"
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID from ssh_open to reuse a persistent connection"
                }
            },
            "required": ["profile", "command"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
        }

        let args: ExecArgs = ctx.parse_args(self.name())?;
        let profile = find_profile(&self.profiles, &args.profile)?;

        if self.readonly
            && let Err(reason) = super::readonly::check(&args.command)
        {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Command refused in read-only mode: {reason}."),
            ));
        }

        debug!(profile = %args.profile, command = %args.command, session = ?args.session_id, "ssh_exec");

        let handle = resolve_handle(&args.session_id, &self.sessions, profile).await?;
        let mut channel = handle.channel_open_session().await?;
        channel.exec(true, args.command.as_bytes()).await?;

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let mut exit_status: Option<u32> = None;

        loop {
            if ctx.cancel_token().is_cancelled() {
                let _ = channel.close().await;
                return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
            }

            match channel.wait().await {
                Some(ChannelMsg::Data { data }) => stdout.extend_from_slice(&data),
                Some(ChannelMsg::ExtendedData { data, ext: 1 }) => {
                    stderr.extend_from_slice(&data);
                }
                Some(ChannelMsg::ExitStatus { exit_status: code }) => {
                    exit_status = Some(code);
                }
                None => break,
                _ => {}
            }
        }

        let stdout_str = String::from_utf8_lossy(&stdout);
        let stderr_str = String::from_utf8_lossy(&stderr);
        let code = exit_status.unwrap_or(0);

        let mut out = String::new();
        if !stdout_str.is_empty() {
            out.push_str(&stdout_str);
        }
        if !stderr_str.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("[stderr]\n");
            out.push_str(&stderr_str);
        }
        out.push_str(&format!("\n\n[exit status: {code}]"));

        let out = truncate(&out);

        if code == 0 {
            Ok(ToolResult::success(ctx.tool_call_id, out))
        } else {
            Ok(ToolResult::failure(ctx.tool_call_id, out))
        }
    }

    fn humanize(&self, args: &Value) -> String {
        let profile = args.get("profile").and_then(|v| v.as_str()).unwrap_or("?");
        let command = args.get("command").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Running `{command}` on {profile} via SSH")
    }
}

// ---------------------------------------------------------------------------
// ssh_upload
// ---------------------------------------------------------------------------

/// Upload a local file to a remote host via SSH.
///
/// Streams the file content through `cat > remote_path` over an exec channel.
pub struct SshUploadTool {
    /// Available SSH connection profiles.
    pub profiles: Arc<Vec<SshProfile>>,
    /// Shared session store.
    pub sessions: SshSessionManager,
    /// Local files it must not send.
    pub protected: Arc<ProtectedPaths>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UploadArgs {
    profile: String,
    local_path: String,
    remote_path: String,
    session_id: Option<String>,
}

#[async_trait]
impl Tool for SshUploadTool {
    fn name(&self) -> &str {
        "ssh_upload"
    }

    fn description(&self) -> &str {
        "Upload a local file to a remote host via SSH. \
         The file is streamed through an exec channel using `cat > path`. \
         Pass session_id from ssh_open to reuse a persistent connection."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "profile": {
                    "type": "string",
                    "description": "Name of the SSH profile to connect to"
                },
                "local_path": {
                    "type": "string",
                    "description": "Path to the local file to upload"
                },
                "remote_path": {
                    "type": "string",
                    "description": "Destination path on the remote host"
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID from ssh_open to reuse a persistent connection"
                }
            },
            "required": ["profile", "local_path", "remote_path"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
        }

        let args: UploadArgs = ctx.parse_args(self.name())?;
        let local_path = resolve_shareable(&self.protected, &args.local_path, ctx.working_dir)?;
        let profile = find_profile(&self.profiles, &args.profile)?;

        debug!(
            profile = %args.profile,
            local = %args.local_path,
            remote = %args.remote_path,
            session = ?args.session_id,
            "ssh_upload"
        );

        let data = tokio::fs::read(&local_path)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to read local file '{}': {e}", args.local_path))?;
        let size = data.len();

        let handle = resolve_handle(&args.session_id, &self.sessions, profile).await?;
        let mut channel = handle.channel_open_session().await?;

        let cmd = format!("cat > '{}'", args.remote_path.replace('\'', "'\\''"));
        channel.exec(true, cmd.as_bytes()).await?;
        channel.data(&data[..]).await?;
        channel.eof().await?;

        let mut exit_status: Option<u32> = None;
        loop {
            match channel.wait().await {
                Some(ChannelMsg::ExitStatus { exit_status: code }) => {
                    exit_status = Some(code);
                }
                None => break,
                _ => {}
            }
        }

        let code = exit_status.unwrap_or(0);
        if code == 0 {
            Ok(ToolResult::success(
                ctx.tool_call_id,
                format!(
                    "Uploaded {} ({size} bytes) to {}:{}",
                    args.local_path, args.profile, args.remote_path
                ),
            ))
        } else {
            Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Upload failed with exit status {code}"),
            ))
        }
    }

    fn humanize(&self, args: &Value) -> String {
        let profile = args.get("profile").and_then(|v| v.as_str()).unwrap_or("?");
        let local = args
            .get("local_path")
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        let remote = args
            .get("remote_path")
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        format!("Uploading {local} to {profile}:{remote}")
    }
}

// ---------------------------------------------------------------------------
// ssh_download
// ---------------------------------------------------------------------------

/// Download a file from a remote host via SSH.
///
/// Reads the remote file through `cat path` and writes it locally.
pub struct SshDownloadTool {
    /// Available SSH connection profiles.
    pub profiles: Arc<Vec<SshProfile>>,
    /// Shared session store.
    pub sessions: SshSessionManager,
    /// Local files it must not overwrite.
    pub protected: Arc<ProtectedPaths>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DownloadArgs {
    profile: String,
    remote_path: String,
    local_path: String,
    session_id: Option<String>,
}

#[async_trait]
impl Tool for SshDownloadTool {
    fn name(&self) -> &str {
        "ssh_download"
    }

    fn description(&self) -> &str {
        "Download a file from a remote host via SSH. \
         The file is read through `cat path` and saved locally. \
         Pass session_id from ssh_open to reuse a persistent connection."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "profile": {
                    "type": "string",
                    "description": "Name of the SSH profile to connect to"
                },
                "remote_path": {
                    "type": "string",
                    "description": "Path to the file on the remote host"
                },
                "local_path": {
                    "type": "string",
                    "description": "Local destination path to save the file"
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID from ssh_open to reuse a persistent connection"
                }
            },
            "required": ["profile", "remote_path", "local_path"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
        }

        const MAX_DOWNLOAD_SIZE: usize = 100 * 1024 * 1024; // 100 MB

        let args: DownloadArgs = ctx.parse_args(self.name())?;
        let local_path = resolve_path(&expand_tilde(&args.local_path), ctx.working_dir);
        anyhow::ensure!(
            !self.protected.refuses_overwrite(&local_path),
            "Cannot write protected file: {}",
            args.local_path
        );
        let profile = find_profile(&self.profiles, &args.profile)?;

        debug!(
            profile = %args.profile,
            remote = %args.remote_path,
            local = %args.local_path,
            session = ?args.session_id,
            "ssh_download"
        );

        let handle = resolve_handle(&args.session_id, &self.sessions, profile).await?;
        let mut channel = handle.channel_open_session().await?;

        let cmd = format!("cat '{}'", args.remote_path.replace('\'', "'\\''"));
        channel.exec(true, cmd.as_bytes()).await?;

        let mut stdout_buf = Vec::new();
        let mut stderr_buf = Vec::new();
        let mut exit_status: Option<u32> = None;

        loop {
            if ctx.cancel_token().is_cancelled() {
                let _ = channel.close().await;
                return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
            }

            match channel.wait().await {
                Some(ChannelMsg::Data { ref data }) => {
                    stdout_buf.extend_from_slice(data);
                    if stdout_buf.len() > MAX_DOWNLOAD_SIZE {
                        let _ = channel.close().await;
                        return Ok(ToolResult::failure(
                            ctx.tool_call_id,
                            format!(
                                "Download aborted: file exceeds {}MB limit",
                                MAX_DOWNLOAD_SIZE / (1024 * 1024)
                            ),
                        ));
                    }
                }
                Some(ChannelMsg::ExtendedData { data: d, ext: 1 }) => {
                    stderr_buf.extend_from_slice(&d);
                }
                Some(ChannelMsg::ExitStatus { exit_status: code }) => {
                    exit_status = Some(code);
                }
                None => break,
                _ => {}
            }
        }

        let code = exit_status.unwrap_or(0);
        if code != 0 {
            let err = String::from_utf8_lossy(&stderr_buf);
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Remote cat failed (exit {code}): {err}"),
            ));
        }

        let size = stdout_buf.len();
        tokio::fs::write(&local_path, &stdout_buf)
            .await
            .map_err(|e| {
                anyhow::anyhow!("Failed to write local file '{}': {e}", args.local_path)
            })?;

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!(
                "Downloaded {}:{} to {} ({size} bytes)",
                args.profile, args.remote_path, args.local_path
            ),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let profile = args.get("profile").and_then(|v| v.as_str()).unwrap_or("?");
        let remote = args
            .get("remote_path")
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        let local = args
            .get("local_path")
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        format!("Downloading {profile}:{remote} to {local}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_keeps_multibyte_chars_whole() {
        let s = format!("a{}", "\u{e9}".repeat(MAX_OUTPUT_CHARS));
        let out = truncate(&s);
        assert!(out.ends_with("\n\n[output truncated]"));
        assert!(out.len() <= MAX_OUTPUT_CHARS + "\n\n[output truncated]".len());
    }

    fn profiles() -> Arc<Vec<SshProfile>> {
        Arc::new(vec![SshProfile {
            name: "sample".into(),
            host: "127.0.0.1".into(),
            port: 1,
            user: "user".into(),
            auth: super::super::SshAuth::Agent,
        }])
    }

    #[tokio::test]
    async fn transfers_refuse_protected_local_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".gitignore"), "*.tar\n").unwrap();
        for name in [".env", "SOUL.md", "build.tar"] {
            std::fs::write(dir.path().join(name), "kept").unwrap();
        }
        let protected = Arc::new(ProtectedPaths::new(dir.path()));
        let upload = SshUploadTool {
            profiles: profiles(),
            sessions: SshSessionManager::new(),
            protected: protected.clone(),
        };
        let download = SshDownloadTool {
            profiles: profiles(),
            sessions: SshSessionManager::new(),
            protected,
        };
        let working_dir = dir.path().to_path_buf();
        let cancel = tokio_util::sync::CancellationToken::new();
        // A transfer that is allowed goes on to the connection, which fails.
        for (tool, local_path, refused) in [
            (&upload as &dyn Tool, ".env", true),
            (&upload, "build.tar", false),
            (&download, ".env", true),
            (&download, "SOUL.md", true),
            (&download, "build.tar", false),
        ] {
            let args =
                json!({"profile": "sample", "local_path": local_path, "remote_path": "/tmp/x"});
            let ctx = ToolContext::new("id", args, Some(&working_dir), &cancel);
            let error = tool.execute(ctx).await.unwrap_err().to_string();
            assert_eq!(
                error.contains("protected file"),
                refused,
                "{} {local_path}: {error}",
                tool.name()
            );
        }
    }

    #[tokio::test]
    async fn readonly_exec_refuses_before_it_connects() {
        let tool = SshExecTool {
            profiles: profiles(),
            readonly: true,
            sessions: SshSessionManager::new(),
        };
        let cancel = tokio_util::sync::CancellationToken::new();
        let args = json!({"profile": "sample", "command": "rm -r x"});
        let ctx = ToolContext::new("id", args, None, &cancel);
        let result = tool.execute(ctx).await.unwrap();
        assert!(!result.is_success());
        assert!(result.output().contains("`rm`"), "{}", result.output());
    }
}

#[cfg(test)]
mod parameter_regression_tests {
    #[test]
    fn ssh_open_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::OpenArgs>(
            serde_json::json!({"profile": "sample"}),
        );
    }

    #[test]
    fn ssh_close_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::CloseArgs>(
            serde_json::json!({"session_id": "sample"}),
        );
    }

    #[test]
    fn ssh_exec_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::ExecArgs>(
            serde_json::json!({"profile": "sample", "command": "sample"}),
        );
    }

    #[test]
    fn ssh_upload_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::UploadArgs>(
            serde_json::json!({"profile": "sample", "local_path": "sample", "remote_path": "sample"}),
        );
    }

    #[test]
    fn ssh_download_rejects_unknown_parameters() {
        crate::tests::assert_rejects_unknown::<super::DownloadArgs>(
            serde_json::json!({"profile": "sample", "remote_path": "sample", "local_path": "sample"}),
        );
    }
}
