//! Google OAuth authentication tool.
//!
//! Presents the user with an authorization URL, accepts the code back,
//! exchanges it for tokens, and registers the service tools dynamically.

use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::Value;
use tracing::info;

use flashmind_types::Tool;
use flashmind_types::tool::{ToolContext, ToolResult};

use super::auth::{self, Credentials, OAuthClientCredentials};
use super::client::GoogleConfig;
use crate::oauth::{
    self,
    code_flow::{AuthArgs, OAuthInterrupt},
};
use crate::tool_sync::PendingTools;

// ---------------------------------------------------------------------------
// Tool
// ---------------------------------------------------------------------------

/// Auth tool that handles the Google OAuth2 authorization code flow.
///
/// Only registered when `GoogleConfig` contains `Credentials::UserOAuth`,
/// also next to the service tools, to sign in again when the cached token
/// stops working.
pub struct GoogleAuthTool {
    pub config: GoogleConfig,
    pub scopes: Vec<&'static str>,
    pub readonly: bool,
    pub pending_tools: PendingTools,
}

impl GoogleAuthTool {
    fn oauth_credentials(&self) -> &OAuthClientCredentials {
        match &self.config.credentials {
            Credentials::UserOAuth(creds) => creds,
            Credentials::ServiceAccount { .. } => {
                panic!("GoogleAuthTool is only registered for UserOAuth credentials")
            }
        }
    }
}

#[async_trait]
impl Tool for GoogleAuthTool {
    fn name(&self) -> &str {
        "google_auth"
    }

    fn description(&self) -> &str {
        "Authenticate with Google APIs. Call without arguments to get the \
         authorization URL, then call again with the code to complete sign-in. \
         Not needed while the other tools work."
    }

    fn parameters(&self) -> Value {
        AuthArgs::parameters()
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: AuthArgs = flashmind_types::tool::parse_args(self.name(), ctx.args)?;

        let credentials = self.oauth_credentials();
        let combined_scope = self.scopes.join(" ");

        match args.code {
            None => {
                let url = auth::auth_url(credentials, &combined_scope);
                Ok(ToolResult::interrupt(
                    ctx.tool_call_id,
                    Arc::new(OAuthInterrupt {
                        message: format!(
                            "Please visit this URL to authorize Google access:\n\n{url}\n\n\
                             After authorizing, you'll receive a code. Call this tool again \
                             with that code to complete authentication."
                        ),
                    }),
                ))
            }
            Some(code) => {
                let token = auth::exchange_code(credentials, &code)
                    .await
                    .context("failed to exchange authorization code")?;

                oauth::save_token(&self.config.token_path, &token)?;
                info!(
                    "Google OAuth token saved to {}",
                    self.config.token_path.display()
                );

                self.register_service_tools()?;

                Ok(ToolResult::success(
                    ctx.tool_call_id,
                    "Authentication successful. Google tools are now available.".to_string(),
                ))
            }
        }
    }

    fn humanize(&self, args: &Value) -> String {
        if args.get("code").is_some() {
            "Completing Google OAuth authentication".to_string()
        } else {
            "Getting Google OAuth authorization URL".to_string()
        }
    }
}

impl GoogleAuthTool {
    fn register_service_tools(&self) -> Result<()> {
        let tools = super::service_tools(&self.config, self.readonly)?;
        self.pending_tools.lock().unwrap().extend(tools);
        Ok(())
    }
}

#[cfg(all(
    test,
    feature = "gmail",
    feature = "google-calendar",
    feature = "google-contacts"
))]
mod tests {
    use super::*;
    use crate::ToolBuilder;
    use crate::oauth::test_support::{
        MockService, NEW_TOKEN, auth_url_of, names_after_sign_in, save_test_token,
    };
    use std::path::Path;

    fn config(token_path: &Path, token_uri: Option<String>) -> GoogleConfig {
        GoogleConfig {
            credentials: Credentials::UserOAuth(OAuthClientCredentials {
                client_id: "id".into(),
                client_secret: "secret".into(),
                auth_uri: None,
                token_uri,
                redirect_uris: vec![],
            }),
            token_path: token_path.into(),
        }
    }

    #[test]
    fn a_saved_sign_in_that_can_be_renewed_keeps_its_tools() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token.json");
        let config = config(&path, None);
        for (refresh_token, expected) in [(None, 1), (Some("refresh"), 26)] {
            save_test_token(&path, refresh_token, 0);
            let names = ToolBuilder::new().google(&config).tool_names();
            assert_eq!(names.len(), expected, "{names:?}");
            assert!(names.iter().any(|name| name == "google_auth"));
        }
    }

    #[tokio::test]
    async fn a_sign_in_registers_the_tools_of_a_new_start() {
        for readonly in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let service = MockService::start("new", [NEW_TOKEN]).await;
            let config = config(&dir.path().join("token.json"), Some(service.token_url()));
            let builder = || match readonly {
                true => ToolBuilder::new().google_readonly(&config),
                false => ToolBuilder::new().google(&config),
            };
            let (after, at_start) = names_after_sign_in(builder, "google_auth").await;
            assert_eq!(after, at_start);
            for name in ["gmail_batch_modify", "gmail_batch_delete"] {
                assert_eq!(after.iter().any(|tool| tool == name), !readonly, "{name}");
            }
        }
    }

    #[tokio::test]
    async fn the_sign_in_url_asks_for_the_scopes_of_the_registered_tools() {
        let dir = tempfile::tempdir().unwrap();
        let config = config(&dir.path().join("none.json"), None);
        for (builder, expected) in [
            (
                ToolBuilder::new().google_readonly(&config),
                "https://www.googleapis.com/auth/gmail.readonly \
                 https://www.googleapis.com/auth/calendar.calendarlist.readonly \
                 https://www.googleapis.com/auth/calendar.events.readonly \
                 https://www.googleapis.com/auth/contacts.readonly",
            ),
            (
                ToolBuilder::new().google(&config),
                "https://mail.google.com/ \
                 https://www.googleapis.com/auth/calendar \
                 https://www.googleapis.com/auth/contacts",
            ),
        ] {
            let url = auth_url_of(&builder.build(), "google_auth").await;
            assert_eq!(url["scope"], expected);
        }
    }
}
