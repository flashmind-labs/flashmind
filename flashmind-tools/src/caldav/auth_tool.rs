//! CalDAV OAuth authentication tool.
//!
//! Presents the user with a provider authorization URL, accepts the code back,
//! exchanges it for tokens, and registers the CalDAV tools dynamically.

use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::Value;
use tracing::info;

use flashmind_types::Tool;
use flashmind_types::tool::{ToolContext, ToolResult};

use super::CalDavConfig;
use super::auth;
use crate::oauth::{
    self,
    code_flow::{AuthArgs, OAuthInterrupt},
};
use crate::tool_sync::PendingTools;

// ---------------------------------------------------------------------------
// Tool
// ---------------------------------------------------------------------------

/// Auth tool that handles the CalDAV OAuth2 authorization code flow.
///
/// Only registered when `CalDavAuth::OAuth` is used. Credentials are
/// provided inline via `CalDavConfig`.
pub struct CalDavAuthTool {
    /// CalDAV configuration including OAuth credentials.
    pub config: CalDavConfig,
    /// When `true`, only read tools are registered after auth.
    pub readonly: bool,
    /// Queue for dynamically registering tools after auth completes.
    pub pending_tools: PendingTools,
}

#[async_trait]
impl Tool for CalDavAuthTool {
    fn name(&self) -> &str {
        "caldav_auth"
    }

    fn description(&self) -> &str {
        "Authenticate with a CalDAV server via OAuth. Call without arguments to get the \
         authorization URL, then call again with the code to complete sign-in. \
         Not needed while the other tools work."
    }

    fn parameters(&self) -> Value {
        AuthArgs::parameters()
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: AuthArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;

        let super::CalDavAuth::OAuth { credentials } = &self.config.auth else {
            anyhow::bail!("caldav_auth tool requires OAuth auth mode");
        };

        match args.code {
            None => {
                let url = auth::auth_url(credentials);
                Ok(ToolResult::interrupt(
                    ctx.tool_call_id,
                    Arc::new(OAuthInterrupt {
                        message: format!(
                            "Please visit this URL to authorize CalDAV access:\n\n{url}\n\n\
                             After authorizing, you'll be redirected. Copy the `code` parameter \
                             from the redirect URL and call this tool again with that code."
                        ),
                    }),
                ))
            }
            Some(code) => {
                let token = auth::exchange_code(credentials, &code)
                    .await
                    .context("failed to exchange CalDAV authorization code")?;

                if let Some(path) = &self.config.token_path {
                    oauth::save_token(path, &token)?;
                    info!("CalDAV OAuth token saved to {}", path.display());
                }

                self.register_service_tools()?;

                Ok(ToolResult::success(
                    ctx.tool_call_id,
                    "Authentication successful. CalDAV tools are now available.".to_string(),
                ))
            }
        }
    }

    fn humanize(&self, args: &Value) -> String {
        if args.get("code").is_some() {
            "Completing CalDAV OAuth authentication".to_string()
        } else {
            "Getting CalDAV OAuth authorization URL".to_string()
        }
    }
}

impl CalDavAuthTool {
    fn register_service_tools(&self) -> Result<()> {
        let client = Arc::new(super::CalDavClient::new(&self.config)?);
        let tools = super::tools::service_tools(client, self.readonly);
        self.pending_tools.lock().unwrap().extend(tools);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolBuilder;
    use crate::caldav::{CalDavAuth, CalDavClient};
    use crate::oauth::test_support::{save_expired, token_endpoint};

    #[tokio::test]
    async fn an_expired_sign_in_is_renewed_and_can_be_replaced() {
        let dir = tempfile::tempdir().unwrap();
        for (status, renewed) in [("200 OK", true), ("400 Bad Request", false)] {
            let (token_url, _request) = token_endpoint(status).await;
            let config = CalDavConfig {
                server_url: "http://unused".into(),
                auth: CalDavAuth::OAuth {
                    credentials: auth::CalDavOAuthCredentials {
                        client_id: "id".into(),
                        client_secret: None,
                        authorize_url: "http://unused".into(),
                        token_url,
                        redirect_uri: "http://localhost".into(),
                        scopes: vec![],
                    },
                },
                token_path: Some(save_expired(dir.path(), Some("refresh"))),
            };
            let names = ToolBuilder::new().caldav(config.clone()).tool_names();
            assert!(names.iter().any(|name| name == "caldav_auth"));
            assert!(names.iter().any(|name| name == "caldav_list_events"));

            let token = CalDavClient::new(&config).unwrap().access_token().await;
            match token {
                Ok(token) => assert!(renewed && token == "new"),
                Err(e) => assert!(!renewed && e.to_string().contains("caldav_auth"), "{e}"),
            }
        }
    }
}
