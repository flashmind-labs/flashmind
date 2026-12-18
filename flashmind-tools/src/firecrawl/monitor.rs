//! Firecrawl v2 scheduled web change monitoring tools (`/monitor`).

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use super::client::{FirecrawlApi, Tags, insert_opt, pretty_capped};

/// Manages Firecrawl v2 scheduled monitors and change-detection checks.
pub struct FirecrawlMonitorTool {
    api: FirecrawlApi,
}

impl FirecrawlMonitorTool {
    pub fn new(api_key: String) -> Self {
        Self {
            api: FirecrawlApi::new(api_key),
        }
    }

    #[cfg(test)]
    pub(super) fn with_base_url(api_key: String, base_url: String) -> Self {
        Self {
            api: FirecrawlApi::with_base_url(api_key, base_url),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MonitorArgs {
    action: String,
    #[serde(default)]
    monitor_id: Option<String>,
    #[serde(default)]
    check_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    schedule: Option<Value>,
    #[serde(default)]
    targets: Option<Vec<Value>>,
    #[serde(default)]
    webhook: Option<Value>,
    #[serde(default)]
    notification: Option<Value>,
    #[serde(default)]
    retention_days: Option<u64>,
    #[serde(default)]
    goal: Option<String>,
    #[serde(default)]
    judge_enabled: Option<bool>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    limit: Option<u64>,
    #[serde(default)]
    offset: Option<u64>,
    #[serde(default)]
    skip: Option<u64>,
}

#[async_trait]
impl Tool for FirecrawlMonitorTool {
    fn name(&self) -> &str {
        "firecrawl_monitor"
    }

    fn description(&self) -> &str {
        "Create, list, inspect, update, delete, and run Firecrawl v2 monitors for recurring website change detection and webhook/email alerts, and read check results."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create", "list", "get", "update", "delete", "run", "list_checks", "get_check"],
                    "description": "Monitor operation"
                },
                "monitor_id": { "type": "string", "description": "Monitor ID (required for get, update, delete, run, list_checks, get_check)" },
                "check_id": { "type": "string", "description": "Check ID (required for get_check)" },
                "name": { "type": "string", "description": "Monitor name (required for create)" },
                "schedule": { "type": "object", "description": "Schedule object ({cron or text, timezone}; required for create)" },
                "targets": { "type": "array", "items": { "type": "object" }, "description": "Monitor targets (scrape, crawl, or search targets; required for create)" },
                "webhook": { "type": "object", "description": "Webhook delivery configuration" },
                "notification": { "type": "object", "description": "Email/notification configuration" },
                "retention_days": { "type": "integer", "description": "Snapshot retention days" },
                "goal": { "type": "string", "description": "Natural language description of what changes matter" },
                "judge_enabled": { "type": "boolean", "description": "Enable AI judge evaluation against goal" },
                "status": { "type": "string", "description": "Status for update (e.g., active/paused) or filter for list_checks/get_check" },
                "limit": { "type": "integer", "description": "Page size for list, list_checks, get_check" },
                "offset": { "type": "integer", "description": "Offset for list, list_checks" },
                "skip": { "type": "integer", "description": "Skip count for get_check" }
            },
            "required": ["action"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: MonitorArgs = ctx.parse_args(self.name())?;
        let tags = Tags {
            error: "firecrawl_monitor",
            log: "firecrawl_monitor",
        };

        let body_text = match args.action.as_str() {
            "create" => {
                let name = args.name.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_monitor: 'name' is required for create")
                })?;
                let schedule = args.schedule.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_monitor: 'schedule' is required for create")
                })?;
                let targets = args.targets.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_monitor: 'targets' is required for create")
                })?;
                let mut body = Map::new();
                body.insert("name".into(), json!(name));
                body.insert("schedule".into(), schedule);
                body.insert("targets".into(), Value::Array(targets));
                insert_opt(&mut body, "webhook", args.webhook);
                insert_opt(&mut body, "notification", args.notification);
                insert_opt(&mut body, "retentionDays", args.retention_days);
                insert_opt(&mut body, "goal", args.goal);
                insert_opt(&mut body, "judgeEnabled", args.judge_enabled);

                match self
                    .api
                    .post(
                        "/monitor",
                        &Value::Object(body),
                        tags,
                        "POST /monitor".into(),
                    )
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "list" => {
                let mut query = Vec::new();
                if let Some(limit) = args.limit {
                    query.push(("limit", limit.to_string()));
                }
                if let Some(offset) = args.offset {
                    query.push(("offset", offset.to_string()));
                }
                match self
                    .api
                    .get("/monitor", &query, tags, "GET /monitor".into())
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "get" => {
                let id = require_monitor_id(args.monitor_id, "get")?;
                let path = format!("/monitor/{id}");
                match self
                    .api
                    .get(&path, &[], tags, format!("GET {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "update" => {
                let id = require_monitor_id(args.monitor_id, "update")?;
                let mut body = Map::new();
                insert_opt(&mut body, "name", args.name);
                insert_opt(&mut body, "schedule", args.schedule);
                insert_opt(&mut body, "targets", args.targets);
                insert_opt(&mut body, "webhook", args.webhook);
                insert_opt(&mut body, "notification", args.notification);
                insert_opt(&mut body, "retentionDays", args.retention_days);
                insert_opt(&mut body, "goal", args.goal);
                insert_opt(&mut body, "judgeEnabled", args.judge_enabled);
                insert_opt(&mut body, "status", args.status);

                let path = format!("/monitor/{id}");
                match self
                    .api
                    .patch(&path, &Value::Object(body), tags, format!("PATCH {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "delete" => {
                let id = require_monitor_id(args.monitor_id, "delete")?;
                let path = format!("/monitor/{id}");
                match self
                    .api
                    .delete(&path, tags, format!("DELETE {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "run" => {
                let id = require_monitor_id(args.monitor_id, "run")?;
                let path = format!("/monitor/{id}/run");
                match self
                    .api
                    .post(&path, &json!({}), tags, format!("POST {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "list_checks" => {
                let id = require_monitor_id(args.monitor_id, "list_checks")?;
                let mut query = Vec::new();
                if let Some(limit) = args.limit {
                    query.push(("limit", limit.to_string()));
                }
                if let Some(offset) = args.offset {
                    query.push(("offset", offset.to_string()));
                }
                if let Some(status) = args.status {
                    query.push(("status", status));
                }
                let path = format!("/monitor/{id}/checks");
                match self
                    .api
                    .get(&path, &query, tags, format!("GET {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "get_check" => {
                let id = require_monitor_id(args.monitor_id, "get_check")?;
                let check_id = args.check_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_monitor: 'check_id' is required for get_check")
                })?;
                let mut query = Vec::new();
                if let Some(limit) = args.limit {
                    query.push(("limit", limit.to_string()));
                }
                if let Some(skip) = args.skip {
                    query.push(("skip", skip.to_string()));
                }
                if let Some(status) = args.status {
                    query.push(("status", status));
                }
                let path = format!("/monitor/{id}/checks/{check_id}");
                match self
                    .api
                    .get(&path, &query, tags, format!("GET {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            other => anyhow::bail!("firecrawl_monitor: unsupported action '{other}'"),
        };

        let val: Value = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("firecrawl_monitor: {e}"))?;
        Ok(ToolResult::success(ctx.tool_call_id, pretty_capped(&val)))
    }

    fn humanize(&self, args: &Value) -> String {
        let action = args
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("monitor");
        format!("Firecrawl monitor ({action})")
    }
}

fn require_monitor_id(id: Option<String>, action: &str) -> anyhow::Result<String> {
    id.ok_or_else(|| anyhow::anyhow!("firecrawl_monitor: 'monitor_id' is required for {action}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firecrawl::client::test_support::MockServer;

    #[test]
    fn monitor_args_rejects_unknown_fields() {
        let err = serde_json::from_value::<MonitorArgs>(json!({"action": "list", "bad": 1}))
            .err()
            .unwrap();
        assert!(err.to_string().contains("unknown field `bad`"));
    }

    #[tokio::test]
    async fn monitor_routes_crud_and_checks() {
        let server = MockServer::start(vec![
            (
                200,
                json!({"success": true, "data": {"id": "mon-1"}}).to_string(),
            ),
            (
                200,
                json!({"success": true, "data": {"status": "paused"}}).to_string(),
            ),
            (200, json!({"success": true, "id": "chk-1"}).to_string()),
            (200, json!({"success": true, "data": []}).to_string()),
        ])
        .await;

        let tool = FirecrawlMonitorTool::with_base_url("key".into(), server.base_url);

        let r1 = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({
                "action": "create",
                "name": "Pricing watch",
                "schedule": {"text": "daily"},
                "targets": [{"type": "scrape", "urls": ["https://example.com/pricing"]}]
            }),
        )
        .await
        .unwrap();
        assert!(r1.is_success());

        let r2 = crate::tests::execute_tool(
            &tool,
            "c2",
            json!({"action": "update", "monitor_id": "mon-1", "status": "paused"}),
        )
        .await
        .unwrap();
        assert!(r2.is_success());

        let r3 = crate::tests::execute_tool(
            &tool,
            "c3",
            json!({"action": "run", "monitor_id": "mon-1"}),
        )
        .await
        .unwrap();
        assert!(r3.is_success());

        let r4 = crate::tests::execute_tool(
            &tool,
            "c4",
            json!({"action": "get_check", "monitor_id": "mon-1", "check_id": "chk-1"}),
        )
        .await
        .unwrap();
        assert!(r4.is_success());

        let reqs = server.requests.lock().unwrap();
        assert_eq!(
            (reqs[0].method.as_str(), reqs[0].path.as_str()),
            ("POST", "/monitor")
        );
        assert_eq!(
            (reqs[1].method.as_str(), reqs[1].path.as_str()),
            ("PATCH", "/monitor/mon-1")
        );
        assert_eq!(
            (reqs[2].method.as_str(), reqs[2].path.as_str()),
            ("POST", "/monitor/mon-1/run")
        );
        assert_eq!(
            (reqs[3].method.as_str(), reqs[3].path.as_str()),
            ("GET", "/monitor/mon-1/checks/chk-1")
        );
    }
}
