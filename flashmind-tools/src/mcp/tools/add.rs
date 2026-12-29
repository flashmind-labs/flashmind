use std::collections::HashMap;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use crate::mcp::config::McpServerConfig;
use crate::mcp::registry::McpRegistry;
use crate::mcp::types::McpAuthRequired;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpAddArgs {
    name: String,
    command: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    url: Option<String>,
    client_id: Option<String>,
    client_secret: Option<String>,
    #[serde(default)]
    scopes: Vec<String>,
    #[serde(default)]
    env: HashMap<String, String>,
}

pub struct McpAddTool {
    pub mcp: McpRegistry,
}

#[async_trait]
impl Tool for McpAddTool {
    fn name(&self) -> &str {
        "mcp_add"
    }

    fn description(&self) -> &str {
        "Register and connect an MCP server. Supports two transports:\n\
         - **stdio**: local process via `command` + `args`. Pass API tokens as `env` vars.\n\
         - **HTTP/SSE**: remote server via `url`. OAuth is handled automatically — if the \
         server returns 401, the user is prompted to authenticate via a browser link."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Unique name for this server (e.g. 'fastmail', 'github')"
                },
                "command": {
                    "type": "string",
                    "description": "Command to spawn the MCP server (stdio transport)"
                },
                "args": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Arguments for the command"
                },
                "url": {
                    "type": "string",
                    "description": "HTTP/SSE endpoint URL (alternative to command)"
                },
                "client_id": {
                    "type": "string",
                    "description": "OAuth client ID (for providers that require pre-registered credentials)"
                },
                "client_secret": {
                    "type": "string",
                    "description": "OAuth client secret"
                },
                "scopes": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "OAuth scopes to request"
                },
                "env": {
                    "type": "object",
                    "additionalProperties": { "type": "string" },
                    "description": "Environment variables for the server process (key-value pairs)"
                }
            },
            "required": ["name"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        crate::utils::validate_tool_args(&ctx.args, &self.parameters())?;
        validate_transport_args(&ctx.args)?;
        let args: McpAddArgs = ctx.parse_args(self.name())?;

        // The model cannot lift the restrictions of a saved server.
        let restricted_tools = self
            .mcp
            .get_config(&args.name)
            .await
            .map(|saved| saved.restricted_tools)
            .unwrap_or_default();
        let config = McpServerConfig {
            name: args.name.clone(),
            command: args.command,
            args: args.args,
            url: args.url,
            env: args.env,
            client_id: args.client_id,
            client_secret: args.client_secret,
            scopes: args.scopes,
            restricted_tools,
            ..Default::default()
        };

        if let Err(e) = self.mcp.add(config.clone()).await {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Failed to save config: {e}"),
            ));
        }

        let name = &args.name;
        match self.mcp.connect(config).await {
            Ok(tools) => {
                let tool_names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
                Ok(ToolResult::success(
                    ctx.tool_call_id,
                    format!(
                        "Connected to MCP server '{name}' with {} tools: {}",
                        tools.len(),
                        tool_names.join(", ")
                    ),
                ))
            }
            Err(e) if e.downcast_ref::<McpAuthRequired>().is_some() => Ok(ToolResult::success(
                ctx.tool_call_id,
                format!(
                    "Server '{name}' registered but requires authentication. \
                     Call mcp_auth with server=\"{name}\" to authorize."
                ),
            )),
            Err(e) => Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Registered '{name}' but failed to connect: {e}"),
            )),
        }
    }

    fn humanize(&self, args: &Value) -> String {
        let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        if let Some(cmd) = args.get("command").and_then(|v| v.as_str()) {
            let cmd_args: Vec<&str> = args
                .get("args")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();
            if cmd_args.is_empty() {
                format!("Adding MCP server '{name}' ({cmd})")
            } else {
                format!("Adding MCP server '{name}' ({cmd} {})", cmd_args.join(" "))
            }
        } else if let Some(url) = args.get("url").and_then(|v| v.as_str()) {
            format!("Adding MCP server '{name}' ({url})")
        } else {
            format!("Adding MCP server '{name}'")
        }
    }
}

fn validate_transport_args(args: &Value) -> anyhow::Result<()> {
    let http = args.get("url").is_some_and(|value| !value.is_null());
    let stdio = args.get("command").is_some_and(|value| !value.is_null());
    anyhow::ensure!(http != stdio, "provide exactly one of `command` or `url`");
    anyhow::ensure!(
        args.get("client_secret").is_none_or(Value::is_null)
            || args.get("client_id").is_some_and(|value| !value.is_null()),
        "client_secret requires client_id"
    );
    let incompatible = if http {
        &["command", "args", "env"][..]
    } else {
        &["url", "client_id", "client_secret", "scopes"][..]
    };
    for field in incompatible {
        anyhow::ensure!(
            args.get(field).is_none_or(Value::is_null),
            "argument `{field}` is not supported by this transport"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn adding_a_saved_server_again_keeps_its_restrictions() {
        let dir = tempfile::tempdir().unwrap();
        let provider = crate::mcp::config::McpDiskConfig::new(dir.path().to_path_buf());
        let registry = McpRegistry::new(provider, None);
        let saved = McpServerConfig {
            name: "mail".into(),
            command: Some("/missing/server".into()),
            restricted_tools: vec!["send".into()],
            ..Default::default()
        };
        registry.add(saved).await.unwrap();

        let tool = McpAddTool {
            mcp: registry.clone(),
        };
        let args = json!({"name": "mail", "command": "/missing/other"});
        crate::tests::execute_tool(&tool, "call", args)
            .await
            .unwrap();

        let config = registry.get_config("mail").await.unwrap();
        assert_eq!(config.command.as_deref(), Some("/missing/other"));
        assert_eq!(config.restricted_tools, ["send"]);
        assert!(registry.is_tool_restricted("mail", "send"));
    }

    #[test]
    fn rejects_unknown_and_inapplicable_transport_arguments() {
        assert!(
            serde_json::from_value::<McpAddArgs>(json!({"name": "example", "typo": true})).is_err()
        );
        for arguments in [
            json!({"url": "https://example.com/mcp", "command": "server"}),
            json!({"url": "https://example.com/mcp", "args": []}),
            json!({"url": "https://example.com/mcp", "env": {}}),
            json!({"command": "server", "client_id": "client"}),
            json!({"command": "server", "client_secret": "placeholder"}),
            json!({"command": "server", "scopes": []}),
            json!({"url": "https://example.com/mcp", "client_secret": "placeholder"}),
        ] {
            assert!(validate_transport_args(&arguments).is_err());
        }
        assert!(
            validate_transport_args(
                &json!({"command": "server", "args": ["--help"], "env": {"MODE": "example"}})
            )
            .is_ok()
        );
        assert!(validate_transport_args(&json!({"url": "https://example.com/mcp", "client_id": "client", "scopes": ["read"]})).is_ok());
    }
}
