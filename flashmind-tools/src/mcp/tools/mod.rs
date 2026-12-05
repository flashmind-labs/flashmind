//! MCP management tools, meta-tools, and tool wrapper.

mod add;
mod auth;
mod execute;
mod list;
mod remove;
mod search;
mod wrapper;

/// Text an MCP result may put in the conversation. A longer result is saved
/// to a file whose path follows the preview, so the model reads the rest only
/// when it needs it instead of carrying it in every later request.
pub(crate) const MCP_MAX_OUTPUT_BYTES: usize = 32 * 1024;

pub use add::McpAddTool;
pub use auth::{McpAuthTool, McpOAuthInterrupt};
pub use execute::McpExecuteTool;
pub use list::McpListTool;
pub use remove::McpRemoveTool;
pub use search::McpSearchTool;
pub use wrapper::{McpToolApproval, McpToolWrapper, make_mcp_tool_wrappers};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use async_trait::async_trait;
    use flashmind_types::ToolCall;
    use flashmind_types::tool::{Tool, ToolContext, ToolRegistry, ToolResult};
    use serde_json::{Value, json};
    use tokio_util::sync::CancellationToken;

    use super::MCP_MAX_OUTPUT_BYTES;

    /// Returns a result as long as one MCP server sent, under the MCP limit.
    struct LongResult;

    #[async_trait]
    impl Tool for LongResult {
        fn name(&self) -> &str {
            "server_info"
        }
        fn description(&self) -> &str {
            "test tool"
        }
        fn parameters(&self) -> Value {
            json!({"type": "object"})
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
            Ok(ToolResult::success(
                ctx.tool_call_id,
                "line\n".repeat(37_000),
            ))
        }
        fn max_output_bytes(&self) -> usize {
            MCP_MAX_OUTPUT_BYTES
        }
        fn max_output_lines(&self) -> usize {
            usize::MAX
        }
    }

    #[tokio::test]
    async fn a_long_mcp_result_becomes_a_preview_and_a_file() {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(LongResult));
        let call = ToolCall {
            id: "call_1".into(),
            name: "server_info".into(),
            arguments: json!({}),
        };
        let result = registry
            .execute(&call, None, &CancellationToken::new())
            .await;
        let output = result.output();
        assert!(result.is_success());
        assert!(
            output.len() < MCP_MAX_OUTPUT_BYTES + 200,
            "{}",
            output.len()
        );
        let (_, path) = output
            .rsplit_once("saved to ")
            .expect("the preview names the saved file");
        let path = path.trim_end_matches(']');
        assert_eq!(
            std::fs::read_to_string(path).unwrap(),
            "line\n".repeat(37_000)
        );
    }
}
