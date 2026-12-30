//! Simplified handle for syncing dynamic tool changes with a [`ToolRegistry`].

#[cfg(feature = "mcp")]
use crate::mcp::McpConfigProvider;
#[cfg(feature = "mcp")]
use crate::mcp::session::{ServerFailure, ServerInstructions, SessionMcp, SessionServerConfig};
#[cfg(feature = "mcp")]
use anyhow::Result;
#[cfg(feature = "mcp")]
use std::path::Path;
use std::sync::{Arc, Mutex};

use flashmind_types::{Tool, tool::ToolRegistry};
#[cfg(any(feature = "subagent", feature = "js"))]
use tokio::sync::RwLock;

#[cfg(feature = "mcp")]
use tokio::sync::Mutex as AsyncMutex;

/// Shared queue for tools that should be registered on the next sync.
///
/// Used by auth tools (Google, Outlook) to dynamically add service tools
/// after a successful OAuth flow.
pub type PendingTools = Arc<Mutex<Vec<Arc<dyn Tool>>>>;

// ---------------------------------------------------------------------------

/// Handle for syncing dynamic tool changes with a [`ToolRegistry`].
///
/// Created by [`ToolBuilder::build_with_sync()`](crate::builder::ToolBuilder::build_with_sync).
/// Call [`sync()`](Self::sync) after each agent turn to apply any pending
/// tool registrations from OAuth flows.
///
/// # Example
///
/// ```rust,ignore
/// let (tools, sync) = ToolBuilder::new()
///     .mcp(config, None)
///     .google(&google_config, false)
///     .build_with_sync()
///     .await;
///
/// let mut agent = Agent::builder(provider).tools(tools).build();
///
/// loop {
///     let stream = agent.start(&mut conv, input, None);
///     repl.stream_events(&cancel, stream).await?;
///     sync.sync(agent.tools_mut());
/// }
///
/// sync.shutdown().await;
/// ```
pub struct ToolSync {
    #[cfg(feature = "mcp")]
    mcp_registry: Option<crate::mcp::McpRegistry>,
    #[cfg(feature = "mcp")]
    session_mcp: AsyncMutex<Vec<SessionMcp>>,
    pending_tools: PendingTools,
    #[cfg(feature = "subagent")]
    delegate_tools: Option<Arc<RwLock<ToolRegistry>>>,
    #[cfg(feature = "js")]
    js_tools: Option<Arc<RwLock<ToolRegistry>>>,
}

impl ToolSync {
    pub(crate) fn new(
        #[cfg(feature = "mcp")] mcp_registry: Option<crate::mcp::McpRegistry>,
        pending_tools: PendingTools,
        #[cfg(feature = "subagent")] delegate_tools: Option<Arc<RwLock<ToolRegistry>>>,
        #[cfg(feature = "js")] js_tools: Option<Arc<RwLock<ToolRegistry>>>,
    ) -> Self {
        Self {
            #[cfg(feature = "mcp")]
            mcp_registry,
            #[cfg(feature = "mcp")]
            session_mcp: Default::default(),
            pending_tools,
            #[cfg(feature = "subagent")]
            delegate_tools,
            #[cfg(feature = "js")]
            js_tools,
        }
    }

    /// Apply pending tool registrations from OAuth flows.
    pub async fn sync(&self, tools: &mut ToolRegistry) {
        // Drain OAuth / auth tool registrations
        let pending: Vec<Arc<dyn Tool>> = std::mem::take(&mut *self.pending_tools.lock().unwrap());
        for tool in pending {
            tools.register(tool);
        }

        // Snapshot current registry for delegate tool's child agents.
        #[cfg(feature = "subagent")]
        if let Some(ref delegate_tools) = self.delegate_tools {
            let count = tools.list().len();
            let mut snapshot = tools.clone();
            crate::subagent::remove_subagent_tools(&mut snapshot);
            // Nested JS calls must use the child's tools. Keeping the parent
            // registry here would also retain the delegate itself.
            if let Some(js) = snapshot.get("js").cloned() {
                snapshot.remove("js");
                let child = js.for_new_session(Some(&snapshot)).unwrap_or(js);
                snapshot.register(child);
            }
            *delegate_tools.write().await = snapshot;
            tracing::debug!(tool_count = count, "snapshotted tools for delegate");
        }

        // Snapshot current registry for sandboxed JS tool calls.
        #[cfg(feature = "js")]
        if let Some(ref js_tools) = self.js_tools {
            let count = tools.list().len();
            let mut snapshot = tools.clone();
            snapshot.remove("js");
            *js_tools.write().await = snapshot;
            tracing::debug!(tool_count = count, "snapshotted tools for js");
        }
    }

    /// Connect session-owned servers and register their tools, deferred,
    /// with a `tool_search` to load them. Remote servers use the OAuth
    /// credentials kept by `credentials`. Returns the servers' instructions.
    #[cfg(feature = "mcp")]
    pub async fn connect_servers(
        &self,
        servers: &[SessionServerConfig],
        cwd: &Path,
        credentials: Option<&Arc<dyn McpConfigProvider>>,
        tools: &mut ToolRegistry,
    ) -> Result<Vec<ServerInstructions>> {
        let session = SessionMcp::connect(servers, cwd, credentials, tools).await?;
        Ok(self.keep(session, tools).await)
    }

    /// Like [`connect_servers`](Self::connect_servers), but goes on without
    /// the servers that fail, except required ones. Returns those too.
    #[cfg(feature = "mcp")]
    pub async fn connect_available_servers(
        &self,
        servers: &[SessionServerConfig],
        cwd: &Path,
        credentials: Option<&Arc<dyn McpConfigProvider>>,
        tools: &mut ToolRegistry,
    ) -> Result<(Vec<ServerInstructions>, Vec<ServerFailure>)> {
        let mut session = SessionMcp::connect_available(servers, cwd, credentials, tools).await?;
        let failures = session.take_failures();
        Ok((self.keep(session, tools).await, failures))
    }

    #[cfg(feature = "mcp")]
    async fn keep(&self, session: SessionMcp, tools: &mut ToolRegistry) -> Vec<ServerInstructions> {
        crate::tool_search::register_tool_search(tools);
        let instructions = session.instructions().to_vec();
        self.session_mcp.lock().await.push(session);
        instructions
    }

    /// Shut down all MCP server connections (no-op if MCP is not enabled).
    pub async fn shutdown(&self) {
        #[cfg(feature = "mcp")]
        {
            let sessions = std::mem::take(&mut *self.session_mcp.lock().await);
            for mut session in sessions {
                session.shutdown().await;
            }
        }
        #[cfg(feature = "mcp")]
        if let Some(registry) = &self.mcp_registry {
            registry.shutdown_all().await;
        }
    }

    /// Access the underlying MCP registry, if MCP is enabled and was configured.
    #[cfg(feature = "mcp")]
    pub fn mcp_registry(&self) -> Option<&crate::mcp::McpRegistry> {
        self.mcp_registry.as_ref()
    }

    /// Access the pending tools queue (for auth tools to push into).
    pub fn pending_tools(&self) -> &PendingTools {
        &self.pending_tools
    }
}
