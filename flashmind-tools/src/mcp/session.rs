//! Stdio MCP connections owned by one agent session.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use flashmind_types::tool::{Tool, ToolContext, ToolRegistry, ToolResult};
use futures_util::future::join_all;
use rmcp::ServiceExt;
use rmcp::model::{CallToolRequestParams, Tool as RemoteTool};
use rmcp::service::{Peer, RoleClient};
use rmcp::transport::TokioChildProcess;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncReadExt;
use tokio::process::{ChildStderr, Command};
use tokio::task::JoinHandle;
use tokio::time::timeout;

use super::config::McpConfigProvider;
use super::redact::{without_secrets, without_url_details};
use super::transport::{McpService, client_info, connect_http};
use super::types::{McpAuthRequired, call_result_from_rmcp};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Defer MCP tools once a session has more than this many.
const DEFER_ABOVE_TOOLS: usize = 15;
/// Defer MCP tools once their definitions take roughly this many tokens.
const DEFER_ABOVE_TOKENS: usize = 10_000;
pub(super) const CALL_TIMEOUT: Duration = Duration::from_secs(300);
/// How much of a server's error output is kept to explain a failed start.
const STDERR_BYTES: usize = 4096;
const STDERR_LINES: usize = 20;

/// An MCP server for one session: a local process started with `command`, or
/// a remote server at `url`. Arguments and environment values are passed
/// literally.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SessionServerConfig {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Streamable HTTP endpoint of a remote server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// OAuth client ID, for servers without dynamic client registration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id: Option<String>,
    /// OAuth scopes to request when signing in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
    /// Do not open the session without this server.
    /// See [`SessionMcp::connect_available`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub required: bool,
}

impl SessionServerConfig {
    /// The server's transport, or an error unless exactly one of `command`
    /// and `url` is set and the other transport's settings are absent.
    pub fn transport(&self) -> Result<SessionTransport<'_>> {
        match (&self.command, &self.url) {
            (Some(command), None) => {
                ensure!(
                    self.client_id.is_none() && self.scopes.is_empty(),
                    "MCP server '{}' runs a command, so it takes no OAuth settings",
                    self.name
                );
                Ok(SessionTransport::Stdio { command })
            }
            (None, Some(url)) => {
                ensure!(
                    self.args.is_empty() && self.env.is_empty(),
                    "MCP server '{}' has a URL, so it takes no args or env",
                    self.name
                );
                Ok(SessionTransport::Http { url })
            }
            _ => anyhow::bail!("MCP server '{}' needs either a command or a URL", self.name),
        }
    }
}

/// How a session reaches a server.
pub enum SessionTransport<'a> {
    Stdio { command: &'a Path },
    Http { url: &'a str },
}

/// Keeps connections alive until session shutdown. Dropping it cancels all services.
#[derive(Default)]
pub struct SessionMcp {
    services: Vec<McpService>,
    instructions: Vec<ServerInstructions>,
    failures: Vec<ServerFailure>,
}

/// A server the session goes on without.
#[derive(Debug)]
pub struct ServerFailure {
    pub server: String,
    /// Holds no secret of the server's environment or URL. It is a
    /// [`McpAuthRequired`] when the server needs a sign-in.
    pub error: anyhow::Error,
}

/// What a server told its clients at initialization about using its tools.
#[derive(Clone)]
pub struct ServerInstructions {
    pub server: String,
    pub text: String,
}

impl SessionMcp {
    /// Start every server, then register their tools. When one fails, all of
    /// them stop and its error is returned.
    ///
    /// Remote servers sign in with the OAuth credentials kept by `credentials`;
    /// without stored credentials, or when they no longer work, the error is
    /// [`McpAuthRequired`].
    pub async fn connect(
        servers: &[SessionServerConfig],
        cwd: &Path,
        credentials: Option<&Arc<dyn McpConfigProvider>>,
        tools: &mut ToolRegistry,
    ) -> Result<Self> {
        Self::start(servers, cwd, credentials, tools, true).await
    }

    /// Like [`connect`](Self::connect), but only a server marked
    /// [`required`](SessionServerConfig::required) stops the others when it
    /// fails. [`take_failures`](Self::take_failures) names the rest.
    pub async fn connect_available(
        servers: &[SessionServerConfig],
        cwd: &Path,
        credentials: Option<&Arc<dyn McpConfigProvider>>,
        tools: &mut ToolRegistry,
    ) -> Result<Self> {
        Self::start(servers, cwd, credentials, tools, false).await
    }

    async fn start(
        servers: &[SessionServerConfig],
        cwd: &Path,
        credentials: Option<&Arc<dyn McpConfigProvider>>,
        tools: &mut ToolRegistry,
        all_required: bool,
    ) -> Result<Self> {
        let mut names = HashSet::new();
        for server in servers {
            ensure!(valid_name(&server.name), "invalid MCP server name");
            server.transport()?;
            ensure!(
                names.insert(&server.name),
                "duplicate MCP server name: {}",
                server.name
            );
        }
        let mut session = Self::default();
        let mut wrappers: Vec<SessionTool> = Vec::new();
        let mut tool_names = HashSet::new();
        let started = join_all(servers.iter().map(|server| open(server, cwd, credentials))).await;
        // In the order of the config, so a name clash always drops the same server.
        for (server, opened) in servers.iter().zip(started) {
            let mut failed = None;
            match opened {
                Ok((service, found)) => {
                    let names: Vec<String> =
                        found.iter().map(|tool| tool_name(server, tool)).collect();
                    let taken = names
                        .iter()
                        .find(|name| tools.contains(name) || tool_names.contains(*name));
                    if let Some(name) = taken {
                        failed = Some(anyhow::anyhow!("duplicate MCP tool name: {name}"));
                        cancel(service).await;
                    } else {
                        tool_names.extend(names.iter().cloned());
                        wrappers.extend(names.into_iter().zip(found).map(|(name, tool)| {
                            SessionTool {
                                name,
                                tool,
                                peer: service.peer().clone(),
                                deferred: false,
                            }
                        }));
                        session.add(server, service);
                    }
                }
                Err(error) => failed = Some(error),
            }
            if let Some(error) = failed {
                tracing::warn!(server = %server.name, "MCP server failed to start: {error:#}");
                session.failures.push(ServerFailure {
                    server: server.name.clone(),
                    error,
                });
            }
        }
        let fatal = session.failures.iter().position(|failure| {
            all_required
                || servers
                    .iter()
                    .any(|server| server.required && server.name == failure.server)
        });
        if let Some(fatal) = fatal {
            session.shutdown().await;
            return Err(session.failures.swap_remove(fatal).error);
        }
        let bytes = wrappers
            .iter()
            .map(|tool| {
                tool.name.len()
                    + tool.description().len()
                    + serde_json::to_string(&*tool.tool.input_schema)
                        .map_or(0, |schema| schema.len())
            })
            .sum();
        let deferred = should_defer(wrappers.len(), bytes);
        for mut wrapper in wrappers {
            wrapper.deferred = deferred;
            tools.register(Arc::new(wrapper));
        }
        Ok(session)
    }

    fn add(&mut self, server: &SessionServerConfig, service: McpService) {
        if let Some(text) = service
            .peer()
            .peer_info()
            .and_then(|info| info.instructions.clone())
            .filter(|text| !text.trim().is_empty())
        {
            self.instructions.push(ServerInstructions {
                server: server.name.clone(),
                text,
            });
        }
        self.services.push(service);
    }

    /// The servers that did not start, once.
    pub fn take_failures(&mut self) -> Vec<ServerFailure> {
        std::mem::take(&mut self.failures)
    }

    /// Instructions from the servers that sent any.
    pub fn instructions(&self) -> &[ServerInstructions] {
        &self.instructions
    }

    /// Close transports and reap their child processes.
    pub async fn shutdown(&mut self) {
        for service in self.services.drain(..) {
            cancel(service).await;
        }
    }
}

async fn cancel(service: McpService) {
    if let Err(error) = service.cancel().await {
        tracing::warn!(%error, "MCP shutdown failed");
    }
}

fn tool_name(server: &SessionServerConfig, tool: &RemoteTool) -> String {
    format!("mcp__{}__{}", server.name, tool.name)
}

/// Start `server` and list its tools. An error holds no secret, and ends with
/// the last lines a local server wrote to its standard error.
async fn open(
    server: &SessionServerConfig,
    cwd: &Path,
    credentials: Option<&Arc<dyn McpConfigProvider>>,
) -> Result<(McpService, Vec<RemoteTool>)> {
    let mut stderr = None;
    let connected = async {
        match server.transport()? {
            SessionTransport::Stdio { command } => {
                connect_stdio(server, command, cwd, &mut stderr).await
            }
            SessionTransport::Http { url } => {
                let credentials = credentials.with_context(|| {
                    format!("MCP server '{}' has a URL, but this session cannot sign in to remote servers", server.name)
                })?;
                connect_http(credentials, &server.name, url, None, None, false).await
            }
        }
    }
    .await;
    let error = match connected {
        Ok(service) => match discover(server, &service).await {
            Ok(tools) => return Ok((service, tools)),
            Err(error) => {
                cancel(service).await;
                error
            }
        },
        Err(error) => error,
    };
    if error.is::<McpAuthRequired>() {
        return Err(error);
    }
    let mut message = format!("{error:#}");
    if let Some(stderr) = stderr {
        let said = stderr.finish().await;
        if !said.trim().is_empty() {
            message = format!("{message}\nIts last output:\n{said}");
        }
    }
    Err(anyhow::anyhow!(without_secrets(&message, server)))
}

async fn discover(server: &SessionServerConfig, service: &McpService) -> Result<Vec<RemoteTool>> {
    let tools = timeout(CONNECT_TIMEOUT, service.list_all_tools())
        .await
        .context("MCP tool discovery timed out")?
        .with_context(|| format!("could not discover tools for MCP server '{}'", server.name))?;
    let mut names = HashSet::new();
    for tool in &tools {
        ensure!(valid_name(&tool.name), "invalid MCP tool name");
        let name = tool_name(server, tool);
        ensure!(name.len() <= 64, "MCP tool name exceeds 64 bytes: {name}");
        ensure!(
            names.insert(name.clone()),
            "duplicate MCP tool name: {name}"
        );
    }
    Ok(tools)
}

/// Reads a server's standard error to its end and keeps the last part.
struct StderrTail {
    kept: Arc<Mutex<Vec<u8>>>,
    reader: JoinHandle<()>,
}

impl StderrTail {
    fn read(mut stderr: ChildStderr) -> Self {
        let kept = Arc::new(Mutex::new(Vec::new()));
        let tail = kept.clone();
        let reader = tokio::spawn(async move {
            let mut chunk = [0; 1024];
            while let Ok(read @ 1..) = stderr.read(&mut chunk).await {
                let mut tail = tail.lock().unwrap_or_else(PoisonError::into_inner);
                tail.extend_from_slice(&chunk[..read]);
                // One byte more than the limit says that the start is cut.
                let extra = tail.len().saturating_sub(STDERR_BYTES + 1);
                tail.drain(..extra);
            }
        });
        Self { kept, reader }
    }

    /// The last lines, once the server has closed the stream or soon after.
    async fn finish(self) -> String {
        // A process the server started can keep the stream open.
        let _ = timeout(Duration::from_millis(500), self.reader).await;
        let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let text = String::from_utf8_lossy(&kept);
        // Half a line could show half a secret, which is not recognized.
        let whole = match text.split_once('\n') {
            Some((_, whole)) if kept.len() > STDERR_BYTES => whole,
            None if kept.len() > STDERR_BYTES => "",
            _ => &text,
        };
        let lines: Vec<&str> = whole.lines().collect();
        lines[lines.len().saturating_sub(STDERR_LINES)..].join("\n")
    }
}

async fn connect_stdio(
    server: &SessionServerConfig,
    command: &Path,
    cwd: &Path,
    tail: &mut Option<StderrTail>,
) -> Result<McpService> {
    let mut command = Command::new(command);
    command
        .args(&server.args)
        .envs(&server.env)
        .current_dir(cwd);
    let (transport, stderr) = TokioChildProcess::builder(command)
        .stderr(std::process::Stdio::piped())
        .spawn()
        .with_context(|| format!("could not spawn MCP server '{}'", server.name))?;
    *tail = stderr.map(StderrTail::read);
    timeout(CONNECT_TIMEOUT, client_info().serve(transport))
        .await
        .context("MCP initialization timed out")?
        .with_context(|| format!("could not initialize MCP server '{}'", server.name))
}

/// Whether `name` can be an MCP server or tool name: ASCII letters, digits,
/// underscores and hyphens.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Whether `count` tools whose definitions take `bytes` are many or large
/// enough that loading them on demand saves more than the search call costs.
fn should_defer(count: usize, bytes: usize) -> bool {
    // About four bytes per token for JSON and English text.
    count > DEFER_ABOVE_TOOLS || bytes / 4 > DEFER_ABOVE_TOKENS
}

struct SessionTool {
    name: String,
    tool: RemoteTool,
    peer: Peer<RoleClient>,
    /// Set for the whole session: see [`should_defer`].
    deferred: bool,
}

#[async_trait]
impl Tool for SessionTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        self.tool.description.as_deref().unwrap_or_default()
    }
    fn parameters(&self) -> Value {
        Value::Object(self.tool.input_schema.as_ref().clone())
    }

    fn deferred(&self) -> bool {
        self.deferred
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let arguments = match &ctx.args {
            Value::Null => Default::default(),
            Value::Object(arguments) => arguments.clone(),
            _ => {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "MCP arguments must be an object",
                ));
            }
        };
        let request =
            CallToolRequestParams::new(self.tool.name.to_string()).with_arguments(arguments);
        // A failed call may already have performed a side effect. Never retry it.
        let result = tokio::select! {
            result = timeout(CALL_TIMEOUT, self.peer.call_tool(request)) => result,
            _ = ctx.cancel_token().cancelled() => {
                return Ok(ToolResult::failure(ctx.tool_call_id, "MCP call cancelled; completion is unknown"));
            }
        };
        Ok(match result {
            Ok(Ok(result)) => call_result_from_rmcp(result).into_tool_result(ctx.tool_call_id),
            Ok(Err(error)) => {
                let error = without_url_details(&error.to_string());
                ToolResult::failure(ctx.tool_call_id, format!("MCP call failed: {error}"))
            }
            Err(_) => ToolResult::failure(
                ctx.tool_call_id,
                "MCP call timed out; completion is unknown",
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_many_or_large_tool_sets_are_deferred() {
        assert!(!should_defer(DEFER_ABOVE_TOOLS, 4 * DEFER_ABOVE_TOKENS));
        assert!(should_defer(DEFER_ABOVE_TOOLS + 1, 0));
        assert!(should_defer(1, 4 * DEFER_ABOVE_TOKENS + 4));
    }
    use flashmind_types::ToolCall;
    use serde_json::json;
    use tokio_util::sync::CancellationToken;

    use crate::mcp::{McpAuthRequired, McpDiskConfig};

    fn remote() -> SessionServerConfig {
        SessionServerConfig {
            name: "remote".into(),
            // Nothing listens on the discard port, so connecting fails at once.
            url: Some("http://127.0.0.1:9/mcp".into()),
            ..Default::default()
        }
    }

    #[test]
    fn transport_needs_exactly_one_of_command_and_url() {
        let stdio = SessionServerConfig {
            name: "local".into(),
            command: Some("server".into()),
            ..Default::default()
        };
        assert!(matches!(
            stdio.transport().unwrap(),
            SessionTransport::Stdio { .. }
        ));
        assert!(matches!(
            remote().transport().unwrap(),
            SessionTransport::Http { .. }
        ));

        let neither = SessionServerConfig {
            name: "x".into(),
            ..Default::default()
        };
        let both = SessionServerConfig {
            command: Some("server".into()),
            ..remote()
        };
        let remote_with_env = SessionServerConfig {
            env: BTreeMap::from([("A".into(), "1".into())]),
            ..remote()
        };
        let local_with_scopes = SessionServerConfig {
            scopes: vec!["mail".into()],
            ..stdio
        };
        for server in [neither, both, remote_with_env, local_with_scopes] {
            assert!(server.transport().is_err());
        }
    }

    /// Connects to `url`, which must fail.
    async fn remote_error(url: String) -> anyhow::Error {
        let dir = tempfile::tempdir().unwrap();
        let credentials: Arc<dyn McpConfigProvider> = McpDiskConfig::new(dir.path().into());
        let server = SessionServerConfig {
            url: Some(url),
            ..remote()
        };
        let mut tools = ToolRegistry::default();
        SessionMcp::connect(&[server], dir.path(), Some(&credentials), &mut tools)
            .await
            .err()
            .unwrap()
    }

    /// An HTTP server that gives every request this status and header.
    async fn refusing(head: &'static str) -> String {
        use tokio::io::AsyncWriteExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let mut request = [0; 8192];
                let _ = socket.read(&mut request).await;
                let reply =
                    format!("HTTP/1.1 {head}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                let _ = socket.write_all(reply.as_bytes()).await;
            }
        });
        url
    }

    #[tokio::test]
    async fn only_a_refused_sign_in_asks_for_one() {
        for url in [
            "http://127.0.0.1:9/example-path?key=example-query".into(),
            refusing("503 Service Unavailable").await,
        ] {
            let error = remote_error(url).await;
            assert!(error.downcast_ref::<McpAuthRequired>().is_none());
            let error = error.to_string();
            assert!(error.contains("could not connect"), "{error}");
            assert!(!error.contains("example-"), "{error}");
        }
        assert!(
            remote_error(refusing("503 Busy").await)
                .await
                .to_string()
                .contains("503")
        );
    }

    #[tokio::test]
    async fn remote_server_without_sign_in_requires_auth() {
        for head in [
            "401 Unauthorized",
            "401 Unauthorized\r\nWWW-Authenticate: Bearer",
        ] {
            let error = remote_error(refusing(head).await).await;
            let required = error.downcast_ref::<McpAuthRequired>().unwrap();
            assert_eq!(required.server, "remote");
        }

        let dir = tempfile::tempdir().unwrap();
        let mut tools = ToolRegistry::default();

        let error = SessionMcp::connect(&[remote()], dir.path(), None, &mut tools)
            .await
            .err()
            .unwrap();
        assert!(error.downcast_ref::<McpAuthRequired>().is_none());
        assert!(tools.list().is_empty());
    }

    fn fixture(dir: &Path, name: &str, env: &[(&str, &str)]) -> SessionServerConfig {
        let source = dir.join("server.py");
        std::fs::write(&source, include_str!("test_server.py")).unwrap();
        SessionServerConfig {
            name: name.into(),
            command: Some("python3".into()),
            args: [source, dir.join(name)]
                .map(|path| path.to_str().unwrap().to_owned())
                .into(),
            env: env
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn servers_start_together_and_go_on_without_a_broken_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name).to_str().unwrap().to_owned();
        // Each waits until the other has started.
        let servers = [
            fixture(dir.path(), "zeta", &[("WAIT_FOR", &path("alpha"))]),
            fixture(dir.path(), "broken", &[("FAIL_START", "env-secret")]),
            fixture(dir.path(), "alpha", &[("WAIT_FOR", &path("zeta"))]),
        ];
        let mut tools = ToolRegistry::default();
        let mut session = SessionMcp::connect_available(&servers, dir.path(), None, &mut tools)
            .await
            .unwrap();
        assert_eq!(tools.list().len(), 4);
        assert!(tools.contains("mcp__zeta__fail") && tools.contains("mcp__alpha__fail"));

        let failures = session.take_failures();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].server, "broken");
        let error = failures[0].error.to_string();
        assert!(
            error.ends_with("starting [redacted]\ncannot reach https://example.com/[redacted]"),
            "{error}"
        );
        assert!(!error.contains("secret"), "{error}");
        session.shutdown().await;
    }

    #[tokio::test]
    async fn a_required_server_that_fails_stops_the_others() {
        let dir = tempfile::tempdir().unwrap();
        let mut broken = fixture(dir.path(), "broken", &[("FAIL_START", "now")]);
        broken.required = true;
        let servers = [fixture(dir.path(), "works", &[]), broken];
        let mut tools = ToolRegistry::default();
        let result = SessionMcp::connect_available(&servers, dir.path(), None, &mut tools).await;
        assert!(result.err().unwrap().to_string().contains("broken"));
        assert!(tools.list().is_empty());
        #[cfg(target_os = "linux")]
        {
            let pid = std::fs::read_to_string(dir.path().join("works")).unwrap();
            assert!(!Path::new("/proc").join(pid).exists());
        }
    }

    #[tokio::test]
    async fn only_whole_last_lines_of_the_error_output_are_kept() {
        let mut command = Command::new("sh");
        command
            .args(["-c", "yes 0123456789 | head -c 6000 >&2; printf end >&2"])
            .stderr(std::process::Stdio::piped());
        let mut child = command.spawn().unwrap();
        let tail = StderrTail::read(child.stderr.take().unwrap())
            .finish()
            .await;
        child.wait().await.unwrap();
        let lines: Vec<&str> = tail.lines().collect();
        assert_eq!(lines.len(), STDERR_LINES);
        assert!(lines[..19].iter().all(|line| *line == "0123456789"));
    }

    #[tokio::test]
    async fn discovers_pages_calls_tools_and_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("server.py");
        let pid_file = dir.path().join("pid");
        tokio::fs::write(&source, include_str!("test_server.py"))
            .await
            .unwrap();
        let server = SessionServerConfig {
            name: "fixture".into(),
            command: Some("python3".into()),
            args: vec![
                source.to_str().unwrap().into(),
                pid_file.to_str().unwrap().into(),
            ],
            env: BTreeMap::from([("MCP_MARKER".into(), "literal $value".into())]),
            ..Default::default()
        };
        let mut tools = ToolRegistry::default();
        let mut session =
            SessionMcp::connect(std::slice::from_ref(&server), dir.path(), None, &mut tools)
                .await
                .unwrap();
        assert!(tools.get("mcp__fixture__fail").is_some());
        let cancel = CancellationToken::new();
        let mut call = ToolCall {
            id: "call".into(),
            name: "mcp__fixture__start_agent".into(),
            arguments: json!({"task": "work"}),
        };
        let result = tools.execute(&call, None, &cancel).await;
        assert!(result.is_success(), "{}", result.output());
        let output: Value = serde_json::from_str(&result.output()).unwrap();
        assert_eq!(output["marker"], "literal $value");
        assert_eq!(output["cwd"], dir.path().to_str().unwrap());
        assert_eq!(output["task"], "work");
        call.name = "mcp__fixture__fail".into();
        assert!(!tools.execute(&call, None, &cancel).await.is_success());
        call.name = "mcp__fixture__start_agent".into();
        call.arguments = json!({"task": "rpc-error"});
        assert!(
            tools
                .execute(&call, None, &cancel)
                .await
                .output()
                .contains("call failed")
        );
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        call.arguments = json!({"task": "hang"});
        assert!(
            tools
                .execute(&call, None, &cancelled)
                .await
                .output()
                .contains("cancelled")
        );
        tokio::time::pause();
        assert!(
            tools
                .execute(&call, None, &cancel)
                .await
                .output()
                .contains("timed out")
        );
        tokio::time::resume();
        call.arguments = json!([]);
        assert!(!tools.execute(&call, None, &cancel).await.is_success());
        let pid = tokio::fs::read_to_string(&pid_file).await.unwrap();
        session.shutdown().await;
        #[cfg(target_os = "linux")]
        assert!(!Path::new("/proc").join(pid).exists());
        call.arguments = json!({});
        assert!(!tools.execute(&call, None, &cancel).await.is_success());

        let mut broken = server;
        broken.env.insert("FAIL_DISCOVERY".into(), "1".into());
        let mut tools = ToolRegistry::default();
        assert!(
            SessionMcp::connect(&[broken], dir.path(), None, &mut tools)
                .await
                .is_err()
        );
        assert!(tools.list().is_empty());
        #[cfg(target_os = "linux")]
        assert!(
            !Path::new("/proc")
                .join(tokio::fs::read_to_string(&pid_file).await.unwrap())
                .exists()
        );
    }
}
