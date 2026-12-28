//! Slack OAuth authentication tool.
//!
//! Presents the user with a Slack authorization URL, accepts the code back,
//! exchanges it for a user token, and registers the service tools dynamically.

use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::Value;
use tracing::info;

use flashmind_types::Tool;
use flashmind_types::tool::{ToolContext, ToolResult};

use super::SlackConfig;
use super::auth;
use crate::oauth::{
    self,
    code_flow::{AuthArgs, OAuthInterrupt},
};
use crate::tool_sync::PendingTools;

// ---------------------------------------------------------------------------
// Tool
// ---------------------------------------------------------------------------

/// Auth tool that handles the Slack OAuth2 authorization code flow.
///
/// Only registered when no valid cached token exists. Credentials are
/// provided inline via `SlackConfig`.
pub struct SlackAuthTool {
    /// Configuration including credentials and token path.
    pub config: SlackConfig,
    /// When `true`, only read tools are registered after auth.
    pub readonly: bool,
    /// Shared queue for dynamically registering tools after auth completes.
    pub pending_tools: PendingTools,
}

#[async_trait]
impl Tool for SlackAuthTool {
    fn name(&self) -> &str {
        "slack_auth"
    }

    fn description(&self) -> &str {
        "Authenticate with Slack. Call without arguments to get the \
         authorization URL, then call again with the code to complete sign-in."
    }

    fn parameters(&self) -> Value {
        AuthArgs::parameters()
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: AuthArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;

        match args.code {
            None => {
                let url = auth::auth_url(&self.config.credentials);
                Ok(ToolResult::interrupt(
                    ctx.tool_call_id,
                    Arc::new(OAuthInterrupt {
                        message: format!(
                            "Please visit this URL to authorize Slack access:\n\n{url}\n\n\
                             After authorizing, you'll be redirected. Copy the `code` parameter \
                             from the redirect URL and call this tool again with that code."
                        ),
                    }),
                ))
            }
            Some(code) => {
                let token = auth::exchange_code(&self.config.credentials, &code)
                    .await
                    .context("failed to exchange authorization code")?;

                oauth::save_token(&self.config.token_path, &token)?;
                info!(
                    "Slack OAuth token saved to {}",
                    self.config.token_path.display()
                );

                self.register_service_tools()?;

                Ok(ToolResult::success(
                    ctx.tool_call_id,
                    "Authentication successful. Slack tools are now available.".to_string(),
                ))
            }
        }
    }

    fn humanize(&self, args: &Value) -> String {
        if args.get("code").is_some() {
            "Completing Slack OAuth authentication".to_string()
        } else {
            "Getting Slack OAuth authorization URL".to_string()
        }
    }
}

impl SlackAuthTool {
    fn register_service_tools(&self) -> Result<()> {
        let client = Arc::new(super::SlackClient::new(self.config.clone())?);
        let tools = super::tools::service_tools(client, self.readonly);
        self.pending_tools.lock().unwrap().extend(tools);
        Ok(())
    }
}
