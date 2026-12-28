//! Firecrawl v2 live browser interaction tools: scrape-bound
//! (`/scrape/{jobId}/interact`), standalone sessions (`/interact`), and
//! saved browser profiles (`/browser/profiles`).

use std::time::Duration;

use async_trait::async_trait;
use reqwest::Method;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use super::client::{
    FirecrawlApi, REQUEST_MARGIN, REQUEST_TIMEOUT, Tags, insert_opt, pretty_capped,
};

/// Live browser interaction tool for Firecrawl v2 `/scrape/{jobId}/interact` and `/interact`.
pub struct FirecrawlInteractTool {
    api: FirecrawlApi,
}

impl FirecrawlInteractTool {
    pub fn new(api_key: String) -> Self {
        Self {
            api: FirecrawlApi::new(api_key),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InteractArgs {
    action: String,
    scrape_id: Option<String>,
    session_id: Option<String>,
    code: Option<String>,
    prompt: Option<String>,
    language: Option<String>,
    timeout: Option<u64>,
    url: Option<String>,
    ttl: Option<u64>,
    activity_ttl: Option<u64>,
    stream_web_view: Option<bool>,
    block_ads: Option<bool>,
    profile: Option<Value>,
    location: Option<Value>,
    status: Option<String>,
    zero_data_retention: Option<bool>,
}

#[async_trait]
impl Tool for FirecrawlInteractTool {
    fn name(&self) -> &str {
        "firecrawl_interact"
    }

    fn description(&self) -> &str {
        "Drive a live Firecrawl browser session to click, fill forms, paginate, or run Playwright/bash commands. Use action='scrape_exec' with a scrape_id from web_scrape (prompt or code), then 'scrape_stop' when done; or manage standalone sessions with create/execute/list/delete/profiles."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["scrape_exec", "scrape_stop", "create", "execute", "list", "delete", "profiles"],
                    "description": "Browser interaction action"
                },
                "scrape_id": { "type": "string", "description": "Scrape ID from web_scrape output (required for scrape_exec, scrape_stop)" },
                "session_id": { "type": "string", "description": "Standalone session ID (required for execute, delete)" },
                "code": { "type": "string", "description": "Code to run in the browser sandbox (scrape_exec or execute)" },
                "prompt": { "type": "string", "description": "Natural language task for scrape_exec (mutually exclusive with code)" },
                "language": { "type": "string", "enum": ["node", "python", "bash"], "description": "Code language (default: node)" },
                "timeout": { "type": "integer", "description": "Execution timeout in seconds (1-300, default: 30)" },
                "url": { "type": "string", "description": "Fallback URL to open for scrape_exec after a ZDR scrape" },
                "ttl": { "type": "integer", "description": "Standalone session TTL in seconds (default: 300)" },
                "activity_ttl": { "type": "integer", "description": "Inactivity TTL in seconds for create" },
                "stream_web_view": { "type": "boolean", "description": "Enable live view streaming for create (default: true)" },
                "block_ads": { "type": "boolean", "description": "Block ads in standalone session (default: true)" },
                "profile": { "type": "object", "description": "Persistent browser profile ({name, saveChanges}) for create" },
                "location": { "type": "object", "description": "Geo-location settings ({country, languages}) for create" },
                "status": { "type": "string", "description": "Filter status for list (e.g., 'active')" },
                "zero_data_retention": { "type": "boolean", "description": "Run scrape_exec with zero data retention" }
            },
            "required": ["action"]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(320)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: InteractArgs = ctx.parse_args(self.name())?;
        let tags = Tags::new("firecrawl_interact");

        let timeout_secs = args.timeout.unwrap_or(30).clamp(1, 300);
        let wait = (Duration::from_secs(timeout_secs) + REQUEST_MARGIN).max(REQUEST_TIMEOUT);

        let reply = match args.action.as_str() {
            "scrape_exec" => {
                let scrape_id = args.scrape_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_interact: 'scrape_id' is required for scrape_exec")
                })?;
                anyhow::ensure!(
                    args.code.is_some() ^ args.prompt.is_some(),
                    "firecrawl_interact: provide either 'code' or 'prompt' (not both) for scrape_exec"
                );

                let mut body = Map::new();
                insert_opt(&mut body, "code", args.code);
                insert_opt(&mut body, "prompt", args.prompt);
                insert_opt(&mut body, "language", args.language);
                body.insert("timeout".into(), json!(timeout_secs));
                insert_opt(&mut body, "url", args.url);
                insert_opt(&mut body, "zeroDataRetention", args.zero_data_retention);

                let path = format!("/scrape/{scrape_id}/interact");
                self.api
                    .send(
                        self.api.request(Method::POST, &path).json(&body),
                        wait,
                        tags,
                        format!("POST {path}"),
                    )
                    .await?
            }
            "scrape_stop" => {
                let scrape_id = args.scrape_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_interact: 'scrape_id' is required for scrape_stop")
                })?;
                let path = format!("/scrape/{scrape_id}/interact");
                self.api.delete(&path, tags).await?
            }
            "create" => {
                let mut body = Map::new();
                insert_opt(&mut body, "ttl", args.ttl);
                insert_opt(&mut body, "activityTtl", args.activity_ttl);
                insert_opt(&mut body, "streamWebView", args.stream_web_view);
                insert_opt(&mut body, "blockAds", args.block_ads);
                insert_opt(&mut body, "profile", args.profile);
                insert_opt(&mut body, "location", args.location);

                self.api
                    .post(
                        "/interact",
                        &Value::Object(body),
                        tags,
                        "POST /interact".into(),
                    )
                    .await?
            }
            "execute" => {
                let session_id = args.session_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_interact: 'session_id' is required for execute")
                })?;
                let code = args.code.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_interact: 'code' is required for execute")
                })?;

                let mut body = Map::new();
                body.insert("code".into(), json!(code));
                insert_opt(&mut body, "language", args.language);
                body.insert("timeout".into(), json!(timeout_secs));

                let path = format!("/interact/{session_id}/execute");
                self.api
                    .send(
                        self.api.request(Method::POST, &path).json(&body),
                        wait,
                        tags,
                        format!("POST {path}"),
                    )
                    .await?
            }
            "list" => {
                let mut query = Vec::new();
                if let Some(status) = args.status {
                    query.push(("status", status));
                }
                self.api.get("/interact", &query, tags).await?
            }
            "delete" => {
                let session_id = args.session_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_interact: 'session_id' is required for delete")
                })?;
                let path = format!("/interact/{session_id}");
                self.api.delete(&path, tags).await?
            }
            "profiles" => self.api.get("/browser/profiles", &[], tags).await?,
            other => anyhow::bail!("firecrawl_interact: unsupported action '{other}'"),
        };
        let body_text = match reply {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let val: Value = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("firecrawl_interact: {e}"))?;
        let ok = val.get("success").and_then(Value::as_bool).unwrap_or(true);
        let output = pretty_capped(&val);
        Ok(if ok {
            ToolResult::success(ctx.tool_call_id, output)
        } else {
            ToolResult::failure(ctx.tool_call_id, output)
        })
    }

    fn humanize(&self, args: &Value) -> String {
        let action = args
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("interact");
        format!("Interacting with browser ({action})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firecrawl::client::test_support::MockServer;

    #[test]
    fn interact_args_rejects_unknown_fields() {
        let err = serde_json::from_value::<InteractArgs>(json!({"action": "list", "extra": 1}))
            .err()
            .unwrap();
        assert!(err.to_string().contains("unknown field `extra`"));
    }

    #[tokio::test]
    async fn scrape_exec_requires_exactly_one_of_code_or_prompt() {
        let tool = FirecrawlInteractTool::new("key".into());
        for args in [
            json!({"action": "scrape_exec", "scrape_id": "s1"}),
            json!({"action": "scrape_exec", "scrape_id": "s1", "code": "x", "prompt": "y"}),
        ] {
            assert!(crate::tests::execute_tool(&tool, "c1", args).await.is_err());
        }
    }

    #[tokio::test]
    async fn interact_routes_scrape_and_session_actions() {
        let server = MockServer::start(vec![
            (
                200,
                json!({"success": true, "output": "Clicked pricing"}).to_string(),
            ),
            (200, json!({"success": true}).to_string()),
            (200, json!({"success": true, "id": "sess-1"}).to_string()),
            (
                200,
                json!({"success": true, "stdout": "done", "exitCode": 0}).to_string(),
            ),
            (200, json!({"success": true, "profiles": []}).to_string()),
        ])
        .await;

        let tool = FirecrawlInteractTool {
            api: FirecrawlApi::with_base_url("key".into(), server.base_url),
        };

        let r1 = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({"action": "scrape_exec", "scrape_id": "sid-1", "prompt": "Click pricing"}),
        )
        .await
        .unwrap();
        assert!(r1.is_success());
        assert!(r1.output().contains("Clicked pricing"));

        let r2 = crate::tests::execute_tool(
            &tool,
            "c2",
            json!({"action": "scrape_stop", "scrape_id": "sid-1"}),
        )
        .await
        .unwrap();
        assert!(r2.is_success());

        let r3 = crate::tests::execute_tool(&tool, "c3", json!({"action": "create", "ttl": 120}))
            .await
            .unwrap();
        assert!(r3.is_success());

        let r4 = crate::tests::execute_tool(
            &tool,
            "c4",
            json!({"action": "execute", "session_id": "sess-1", "code": "console.log('done')", "language": "node"}),
        )
        .await
        .unwrap();
        assert!(r4.is_success());

        let r5 = crate::tests::execute_tool(&tool, "c5", json!({"action": "profiles"}))
            .await
            .unwrap();
        assert!(r5.is_success());

        let reqs = server.requests.lock().unwrap();
        assert_eq!(
            (reqs[0].method.as_str(), reqs[0].path.as_str()),
            ("POST", "/scrape/sid-1/interact")
        );
        assert_eq!(
            (reqs[1].method.as_str(), reqs[1].path.as_str()),
            ("DELETE", "/scrape/sid-1/interact")
        );
        assert_eq!(
            (reqs[2].method.as_str(), reqs[2].path.as_str()),
            ("POST", "/interact")
        );
        assert_eq!(
            (reqs[3].method.as_str(), reqs[3].path.as_str()),
            ("POST", "/interact/sess-1/execute")
        );
        assert_eq!(
            (reqs[4].method.as_str(), reqs[4].path.as_str()),
            ("GET", "/browser/profiles")
        );
    }
}
