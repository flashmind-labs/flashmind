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
use super::client::{GoogleClient, GoogleConfig};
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
        let tools = self.build_service_tools()?;
        let mut pending = self.pending_tools.lock().unwrap();
        pending.extend(tools);
        Ok(())
    }

    fn build_service_tools(&self) -> Result<Vec<Arc<dyn Tool>>> {
        let mut tools: Vec<Arc<dyn Tool>> = Vec::new();

        #[cfg(feature = "gmail")]
        {
            use super::gmail::{self, tools::*};

            let client = Arc::new(GoogleClient::new(
                self.config.clone(),
                gmail::BASE_URL,
                gmail::scope(self.readonly),
            )?);

            tools.push(Arc::new(GmailSearchThreadsTool {
                client: client.clone(),
            }));
            tools.push(Arc::new(GmailGetThreadTool {
                client: client.clone(),
            }));
            tools.push(Arc::new(GmailListDraftsTool {
                client: client.clone(),
            }));
            tools.push(Arc::new(GmailListLabelsTool {
                client: client.clone(),
            }));

            if !self.readonly {
                tools.push(Arc::new(GmailSendTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GmailCreateDraftTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GmailCreateLabelTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GmailLabelMessageTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GmailUnlabelMessageTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GmailLabelThreadTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GmailUnlabelThreadTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GmailBatchModifyTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GmailBatchDeleteTool {
                    client: client.clone(),
                }));
            }
        }

        #[cfg(feature = "google-calendar")]
        {
            use super::calendar::{self, tools::*};

            let client = Arc::new(GoogleClient::new(
                self.config.clone(),
                calendar::BASE_URL,
                calendar::scope(self.readonly),
            )?);

            tools.push(Arc::new(GcalListCalendarsTool {
                client: client.clone(),
            }));
            tools.push(Arc::new(GcalListEventsTool {
                client: client.clone(),
            }));
            tools.push(Arc::new(GcalGetEventTool {
                client: client.clone(),
            }));

            if !self.readonly {
                tools.push(Arc::new(GcalCreateEventTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GcalUpdateEventTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GcalDeleteEventTool {
                    client: client.clone(),
                }));
            }
        }

        #[cfg(feature = "google-contacts")]
        {
            use super::contacts::{self, tools::*};

            let client = Arc::new(GoogleClient::new(
                self.config.clone(),
                contacts::BASE_URL,
                contacts::scope(self.readonly),
            )?);

            tools.push(Arc::new(GcontactsListTool {
                client: client.clone(),
            }));
            tools.push(Arc::new(GcontactsSearchTool {
                client: client.clone(),
            }));
            tools.push(Arc::new(GcontactsGetTool {
                client: client.clone(),
            }));

            if !self.readonly {
                tools.push(Arc::new(GcontactsCreateTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GcontactsUpdateTool {
                    client: client.clone(),
                }));
                tools.push(Arc::new(GcontactsDeleteTool {
                    client: client.clone(),
                }));
            }
        }

        Ok(tools)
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
    use crate::oauth::test_support::{auth_url_of, save_expired, token_endpoint};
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
        let config = config(&save_expired(dir.path(), None), None);
        let names = ToolBuilder::new().google(&config).tool_names();
        assert_eq!(names, ["google_auth"]);

        save_expired(dir.path(), Some("refresh"));
        for readonly in [true, false] {
            let builder = match readonly {
                true => ToolBuilder::new().google_readonly(&config),
                false => ToolBuilder::new().google(&config),
            };
            let mut names = builder.tool_names();
            // A new sign-in must replace every tool, or the old ones keep
            // the token that failed.
            let auth_tool = GoogleAuthTool {
                config: config.clone(),
                scopes: vec![],
                readonly,
                pending_tools: PendingTools::default(),
            };
            let mut replaced: Vec<String> = auth_tool
                .build_service_tools()
                .unwrap()
                .iter()
                .map(|tool| tool.name().to_string())
                .collect();
            replaced.push("google_auth".into());
            names.sort();
            replaced.sort();
            assert_eq!(names, replaced);
        }
    }

    #[tokio::test]
    async fn an_expired_token_is_renewed_on_first_use() {
        let dir = tempfile::tempdir().unwrap();
        let path = save_expired(dir.path(), Some("refresh"));
        let (url, request) = token_endpoint("200 OK").await;
        let client = GoogleClient::new(config(&path, Some(url)), "http://unused", "scope").unwrap();
        assert_eq!(client.access_token().await.unwrap(), "new");
        assert!(request.await.unwrap().contains("refresh_token=refresh"));
        let saved = oauth::load_token(&path).unwrap().unwrap();
        assert_eq!(saved.access_token, "new");
        assert_eq!(saved.refresh_token.as_deref(), Some("refresh"));

        let path = save_expired(dir.path(), Some("refresh"));
        let (url, _request) = token_endpoint("400 Bad Request").await;
        let client = GoogleClient::new(config(&path, Some(url)), "http://unused", "scope").unwrap();
        let error = client.access_token().await.unwrap_err().to_string();
        assert!(error.contains("google_auth"), "{error}");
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
