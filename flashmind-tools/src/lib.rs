//! Built-in tool implementations for the Flashmind AI agent framework.
//!
//! This crate contains self-contained [`Tool`] implementations that don't depend
//! on binary-specific components (canvas, agent manager, daemon services).
//!
//! # Tool categories
//!
//! | Category | Modules |
//! |----------|---------|
//! | File & System | [`bash`], [`file_ops`], [`glob`], [`grep`], [`text_replace`] |
//! | HTTP | `http` (feature `http`) |
//! | Web search | `brave`, `firecrawl` (feature `http`), [`search_read`] |
//! | Text editing | [`text_replace`], [`text_replace_regex`] |
//! | Audio | [`audio`] |
//! | Generation | [`image_gen`], [`image_edit`], [`video_gen`] |
//! | Image/media reading | [`image_read`] |
//! | Database | `sqlite` (feature `sqlite`), `postgres`, `mysql`, `redis_tools`, `clickhouse` |
//! | Model discovery | [`list_models`] |
//! | MCP client | `mcp` (feature `mcp`) |
//! | Code navigation | `lsp` (feature `lsp`) |
//! | JS scripting | `js` (feature `js`) |
//! | Utilities | [`json_query`], [`time`], [`str_diff`] |
//! | Infrastructure | [`file_diff`], [`protected`], [`search_cache`], [`utils`] |
//!
//! # Implementing a custom tool
//!
//! ```rust
//! use async_trait::async_trait;
//! use flashmind_tools::{Tool, ToolContext, ToolResult};
//! use serde_json::json;
//!
//! struct MyTool;
//!
//! #[async_trait]
//! impl Tool for MyTool {
//!     fn name(&self) -> &str { "my_tool" }
//!     fn description(&self) -> &str { "Does something useful" }
//!     fn parameters(&self) -> serde_json::Value {
//!         json!({"type": "object", "properties": {}, "required": []})
//!     }
//!     async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
//!         Ok(ToolResult::success(ctx.tool_call_id, "done"))
//!     }
//!     fn humanize(&self, _args: &serde_json::Value) -> String {
//!         "Running my tool".into()
//!     }
//! }
//! ```
//!
//! # Features
//!
//! The defaults enable `subagent` (agent delegation and Markdown personas),
//! `sqlite`, `skills`, and `http`. Disable defaults for file and system tools
//! without HTTP clients or skill loading. Enable `full` for all built-in
//! integrations, or select individual features such as `mcp`, `lsp`, `github`,
//! `gmail`, `postgres`, `docker`, or `kubernetes`. [`ToolBuilder`] registers
//! tools in a [`ToolRegistry`]; enabling a feature only makes its API available.

pub mod utils;

// Infrastructure (no binary deps)
pub mod file_diff;
pub mod protected;
pub mod search_cache;
pub mod shell_words;

// Simple tools
pub mod json_query;
#[cfg(feature = "http")]
pub mod openrouter;
pub mod str_diff;
pub mod tailscale;
pub mod time;

// File tools
pub mod background;
pub mod bash;
pub mod file_ops;
pub mod glob;
pub mod grep;
pub(crate) mod process_group;
pub mod text_replace;
pub mod text_replace_regex;

// HTTP tools
#[cfg(feature = "http")]
pub mod http;

// Web search/scraping tools
#[cfg(feature = "http")]
pub mod brave;
#[cfg(feature = "http")]
pub mod firecrawl;
pub mod search_read;

// Audio tools
pub mod audio;

// Generation tools
#[cfg(feature = "http")]
pub mod decision;
pub mod image_edit;
pub mod image_gen;
#[cfg(feature = "http")]
pub mod meshy;
#[cfg(feature = "http")]
pub mod three_d;
pub mod video_gen;

// Chart/plotting tools
#[cfg(feature = "plot")]
pub mod plot;

// Image/media reading
pub mod attach;
pub mod image_read;

// Database
pub mod db_common;
#[cfg(feature = "sqlite")]
pub mod sqlite;

#[cfg(feature = "clickhouse")]
pub mod clickhouse;
#[cfg(feature = "mysql")]
pub mod mysql;
#[cfg(feature = "postgres")]
pub mod postgres;
#[cfg(feature = "redis")]
pub mod redis_tools;

// Model discovery
pub mod list_models;

// Agent delegation and communication
#[cfg(feature = "subagent")]
pub mod subagent;

// Named personas for sessions and delegated workers
#[cfg(feature = "subagent")]
pub mod persona;

// MCP (Model Context Protocol) client
#[cfg(feature = "mcp")]
pub mod mcp;

// Google API tools (Gmail, Calendar, Contacts)
#[cfg(any(
    feature = "gmail",
    feature = "google-calendar",
    feature = "google-contacts"
))]
pub mod google;

// Legacy path alias for backwards compatibility
#[cfg(feature = "gmail")]
pub use google::gmail;

// Microsoft Outlook tools (Mail, Calendar, Contacts)
#[cfg(feature = "outlook")]
pub mod outlook;

// CalDAV tools (generic CalDAV server)
#[cfg(feature = "caldav")]
pub mod caldav;

// GitHub API tools
#[cfg(feature = "github")]
pub mod github;

// Slack API tools
#[cfg(feature = "slack")]
pub mod slack;

// Docker API tools
#[cfg(feature = "docker")]
pub mod docker;

// Cloudflare API tools
#[cfg(feature = "cloudflare")]
pub mod cloudflare;

// Messaging tools (Twilio, SMTP)
#[cfg(feature = "messaging")]
pub mod messaging;

// SSH tools
#[cfg(feature = "ssh")]
pub mod ssh;

// Kubernetes tools
#[cfg(feature = "kubernetes")]
pub mod kubernetes;

// Rust code navigation through rust-analyzer
#[cfg(feature = "lsp")]
pub mod lsp;

// Sandboxed JavaScript execution via Boa
#[cfg(feature = "js")]
pub mod js;

// Composio integration (250+ apps via composio.dev)
#[cfg(feature = "composio")]
pub mod composio;

// Shared OAuth token persistence
#[cfg(any(
    feature = "gmail",
    feature = "google-calendar",
    feature = "google-contacts",
    feature = "outlook",
    feature = "caldav",
    feature = "github",
    feature = "slack",
    feature = "cloudflare",
    feature = "messaging",
    feature = "ssh"
))]
pub mod oauth;

// MCP server presets (known trusted servers)
pub mod mcp_presets;

// Dynamic tool sync
pub mod tool_sync;

// On-demand loading of deferred tools
pub mod tool_search;

// Builder
pub mod builder;
pub mod worktree;

// Re-export commonly used types from flashmind-types
pub use builder::ToolBuilder;
pub use flashmind_types::tool::{
    FileDiff, ForbiddenCmd, Tool, ToolContext, ToolRegistry, ToolResult, parse_args,
};
#[cfg(feature = "js")]
pub use js::JsTool;
pub use tool_sync::ToolSync;
pub use worktree::WorktreeTool;

/// Test helpers for tool implementations.
#[cfg(test)]
pub mod tests {
    use serde::de::DeserializeOwned;
    use serde_json::{Value, json};
    use tokio_util::sync::CancellationToken;

    use flashmind_types::tool::{Tool, ToolContext, ToolResult};

    /// Execute a tool with a minimal context for testing.
    pub async fn execute_tool(
        tool: &dyn Tool,
        tool_call_id: &str,
        args: Value,
    ) -> anyhow::Result<ToolResult> {
        let cancel_token = CancellationToken::new();
        let ctx = ToolContext::new(tool_call_id, args, None, &cancel_token);
        tool.execute(ctx).await
    }

    /// Assert that `args` parse as `T`, and that one extra field makes them fail.
    #[track_caller]
    pub fn assert_rejects_unknown<T: DeserializeOwned>(mut args: Value) {
        assert!(serde_json::from_value::<T>(args.clone()).is_ok(), "{args}");
        args["unexpected_parameter"] = json!(true);
        let error = serde_json::from_value::<T>(args).err().unwrap().to_string();
        assert!(
            error.contains("unknown field `unexpected_parameter`"),
            "{error}"
        );
    }

    /// Assert that a tool without parameters rejects any argument.
    pub async fn assert_accepts_no_args(tool: &dyn Tool) {
        assert_eq!(tool.parameters()["additionalProperties"], false);
        let error = execute_tool(tool, "test", json!({"unexpected_parameter": true}))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("unknown argument"), "{error}");
    }

    /// Minimal mock provider for tests that need an `Arc<dyn LlmProvider>`.
    pub fn mock_provider() -> impl flashmind_types::LlmProvider {
        struct MockLlm;
        #[async_trait::async_trait]
        impl flashmind_types::LlmProvider for MockLlm {
            fn complete(
                &self,
                _req: flashmind_types::CompletionRequest,
            ) -> flashmind_types::CompletionStream {
                Box::pin(futures_util::stream::empty())
            }
            fn name(&self) -> &str {
                "mock"
            }
            fn provider(&self) -> flashmind_types::Provider {
                flashmind_types::Provider::Ollama
            }
        }
        MockLlm
    }
}

#[cfg(all(test, any(feature = "http", feature = "postgres")))]
// SAFETY: runs before main; it only installs the rustls crypto provider and
// touches no other statics or runtime state.
#[ctor::ctor(unsafe)]
fn init_crypto_for_tests() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
}

#[cfg(test)]
mod media_contract_tests;
