//! Outlook OAuth authentication tool.
//!
//! Presents the user with a Microsoft authorization URL, accepts the code back,
//! exchanges it for tokens, and registers the service tools dynamically.

use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::Value;
use tracing::info;

use flashmind_types::Tool;
use flashmind_types::tool::{ToolContext, ToolResult};

use super::OutlookConfig;
use super::auth;
use crate::oauth::{
    self,
    code_flow::{AuthArgs, OAuthInterrupt},
};
use crate::tool_sync::PendingTools;

// ---------------------------------------------------------------------------
// Tool
// ---------------------------------------------------------------------------

/// Auth tool that handles the Microsoft OAuth2 authorization code flow.
///
/// Also registered next to the service tools, to sign in again when the
/// cached token stops working. Credentials are
/// provided inline via `OutlookConfig`.
pub struct OutlookAuthTool {
    pub config: OutlookConfig,
    pub readonly: bool,
    pub pending_tools: PendingTools,
    /// PKCE verifier of the last authorization URL, needed with its code.
    pub code_verifier: Mutex<Option<String>>,
}

#[async_trait]
impl Tool for OutlookAuthTool {
    fn name(&self) -> &str {
        "outlook_auth"
    }

    fn description(&self) -> &str {
        "Authenticate with Microsoft Outlook. Call without arguments to get the \
         authorization URL, then call again with the code to complete sign-in. \
         Not needed while the other tools work."
    }

    fn parameters(&self) -> Value {
        AuthArgs::parameters()
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: AuthArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;

        let credentials = self
            .config
            .credentials
            .with_default_scopes(super::scopes(self.readonly));

        match args.code {
            None => {
                let verifier = auth::new_code_verifier();
                let url = auth::auth_url(&credentials, &verifier);
                *self
                    .code_verifier
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(verifier);
                Ok(ToolResult::interrupt(
                    ctx.tool_call_id,
                    Arc::new(OAuthInterrupt {
                        message: format!(
                            "Please visit this URL to authorize Outlook access:\n\n{url}\n\n\
                             After authorizing, you'll be redirected. Copy the `code` parameter \
                             from the redirect URL and call this tool again with that code."
                        ),
                    }),
                ))
            }
            Some(code) => {
                let verifier = self
                    .code_verifier
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone()
                    .context(
                        "no Outlook sign-in is in progress; call outlook_auth without a code \
                     to get a new authorization URL",
                    )?;
                let token = auth::exchange_code(&credentials, &code, &verifier)
                    .await
                    .context("failed to exchange authorization code")?;

                oauth::save_token(&self.config.token_path, &token)?;
                info!(
                    "Outlook OAuth token saved to {}",
                    self.config.token_path.display()
                );

                self.register_service_tools()?;

                Ok(ToolResult::success(
                    ctx.tool_call_id,
                    "Authentication successful. Outlook tools are now available.".to_string(),
                ))
            }
        }
    }

    fn humanize(&self, args: &Value) -> String {
        if args.get("code").is_some() {
            "Completing Outlook OAuth authentication".to_string()
        } else {
            "Getting Outlook OAuth authorization URL".to_string()
        }
    }
}

impl OutlookAuthTool {
    fn register_service_tools(&self) -> Result<()> {
        let tools = super::tools::service_tools(self.config.clone(), self.readonly)?;
        self.pending_tools.lock().unwrap().extend(tools);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ToolBuilder;
    use crate::oauth::test_support::{MockService, NEW_TOKEN, auth_url_of, names_after_sign_in};
    use crate::tests::execute_tool;
    use std::path::Path;

    fn config(token_path: &Path) -> OutlookConfig {
        OutlookConfig {
            credentials: serde_json::from_value(serde_json::json!({"client_id": "id"})).unwrap(),
            token_path: token_path.into(),
        }
    }

    fn auth_tool(config: OutlookConfig, readonly: bool) -> OutlookAuthTool {
        OutlookAuthTool {
            config,
            readonly,
            pending_tools: PendingTools::default(),
            code_verifier: Default::default(),
        }
    }

    #[tokio::test]
    async fn the_sign_in_url_has_the_scopes_of_the_tools_and_a_new_challenge() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(&dir.path().join("none.json"));
        let mut challenges = Vec::new();
        for (builder, readonly) in [
            (ToolBuilder::new().outlook_readonly(config.clone()), true),
            (ToolBuilder::new().outlook(config), false),
        ] {
            let url = auth_url_of(&builder.build(), "outlook_auth").await;
            assert_eq!(url["scope"], super::super::scopes(readonly).join(" "));
            assert_eq!(url["code_challenge_method"], "S256");
            challenges.push(url["code_challenge"].clone());
        }
        assert_ne!(challenges[0], challenges[1]);
    }

    #[tokio::test]
    async fn the_challenge_belongs_to_the_verifier_kept_for_the_code() {
        let dir = tempfile::tempdir().unwrap();
        let tool = Arc::new(auth_tool(config(&dir.path().join("none.json")), false));
        let mut tools = ToolBuilder::new().build();
        tools.register(tool.clone());
        let url = auth_url_of(&tools, "outlook_auth").await;
        let verifier = tool.code_verifier.lock().unwrap().clone().unwrap();
        assert_eq!(url["code_challenge"], auth::code_challenge(&verifier));
    }

    #[tokio::test]
    async fn a_code_without_a_started_sign_in_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let tool = auth_tool(config(&dir.path().join("none.json")), false);
        let args = serde_json::json!({"code": "code"});
        let error = execute_tool(&tool, "call", args).await.unwrap_err();
        assert!(error.to_string().contains("without a code"), "{error}");
    }

    #[tokio::test]
    async fn a_sign_in_registers_the_tools_of_a_new_start() {
        for readonly in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let service = MockService::start("new", [NEW_TOKEN]).await;
            service.replace_token_url();
            let config = config(&dir.path().join("token.json"));
            let builder = || match readonly {
                true => ToolBuilder::new().outlook_readonly(config.clone()),
                false => ToolBuilder::new().outlook(config.clone()),
            };
            let (after, at_start) = names_after_sign_in(builder, "outlook_auth").await;
            assert_eq!(after, at_start);
            for name in [
                "outlook_batch_update",
                "outlook_batch_move",
                "outlook_batch_delete",
            ] {
                assert_eq!(after.iter().any(|tool| tool == name), !readonly, "{name}");
            }
        }
    }
}
